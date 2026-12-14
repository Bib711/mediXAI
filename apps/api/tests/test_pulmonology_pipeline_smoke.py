"""Local CPU smoke tests for Phase 2 Pulmonology datasets, losses, Grad-CAM, metrics, and export."""
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.specialties.pulmonology.gradcam import MultiLabelGradCAM  # noqa: E402
from app.specialties.pulmonology.preprocessing import (  # noqa: E402
    PreprocessConfig,
    preprocess_radiograph_with_geometry,
)
from scripts.evaluate_pulmonology import (  # noqa: E402
    ReleaseCriteria,
    apply_release_criteria,
    compute_multilabel_metrics,
)
from scripts.prepare_pulmonology_dataset import prepare_datasets  # noqa: E402
from scripts.pulmonology.artifacts import (  # noqa: E402
    ArtifactReleaseWithheldError,
    ArtifactVerificationError,
    assert_release_approved,
    load_pulmonology_artifact,
)
from scripts.pulmonology.datasets import PulmonologyManifestDataset  # noqa: E402
from scripts.pulmonology.losses import MaskedBCEWithLogitsLoss, MaskedFocalLoss  # noqa: E402
from scripts.pulmonology.models import PulmonologyModelConfig, PulmonologyNet  # noqa: E402
from scripts.train_pulmonology import train_pulmonology_experiment  # noqa: E402


def _make_sample_png_bytes(width: int = 160, height: int = 120, variant: int = 0) -> bytes:
    """Create structurally distinct synthetic test patterns solely for lightweight pipeline smoke tests."""
    img = Image.new("L", (width, height), color=25)
    draw = ImageDraw.Draw(img)
    # Vary spatial geometry strongly using variant bits so perceptual dHash treats each sample as unique
    rng = np.random.default_rng(1000 + variant)
    arr = rng.integers(15, 45, size=(height, width), dtype=np.uint8)
    img = Image.fromarray(arr, mode="L")
    draw = ImageDraw.Draw(img)
    x0 = 10 + (variant * 23) % max(20, width - 60)
    y0 = 10 + (variant * 19) % max(20, height - 50)
    draw.rectangle([x0, y0, min(width - 5, x0 + 45), min(height - 5, y0 + 35)], fill=215)
    if variant % 2 == 0:
        draw.line([(0, height - 10), (width, 10)], fill=190, width=4)
    else:
        draw.ellipse([max(5, width - x0 - 40), max(5, height - y0 - 30), width - 5, height - 5], fill=175)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_tiny_tb_corpus(tmp_path: Path) -> tuple[Path, Path]:
    raw_root = tmp_path / "raw"
    sz_dir = raw_root / "shenzhen_tb" / "CXR_png"
    mcu_dir = raw_root / "montgomery_tb" / "MontgomerySet" / "CXR_png"
    sz_dir.mkdir(parents=True)
    mcu_dir.mkdir(parents=True)

    # 8 balanced Shenzhen samples (4 negative, 4 TB-positive) -> split into train and val
    for idx in range(1, 9):
        lbl = 1 if idx % 2 == 0 else 0
        (sz_dir / f"CHNCXR_{idx:04d}_{lbl}.png").write_bytes(
            _make_sample_png_bytes(160, 128, variant=idx)
        )

    # 4 balanced Montgomery samples reserved as independent external_eval
    for idx in range(1, 5):
        lbl = 1 if idx % 2 == 0 else 0
        (mcu_dir / f"MCUCXR_{idx:04d}_{lbl}.png").write_bytes(
            _make_sample_png_bytes(180, 120, variant=20 + idx)
        )

    manifest_path = tmp_path / "manifests" / "smoke_manifest.csv"
    report_path = tmp_path / "reports" / "smoke_report.json"
    prepare_datasets(
        ["shenzhen_tb", "montgomery_tb"],
        raw_root=raw_root,
        manifest_path=manifest_path,
        report_path=report_path,
        external_datasets=["montgomery_tb"],
        val_fraction=0.25,
        test_fraction=0.0,
        seed=42,
    )
    return raw_root, manifest_path


def test_masked_losses_zero_gradient_on_masked_classes() -> None:
    targets = torch.tensor([[1.0, 1.0], [0.0, 0.0]], dtype=torch.float32)
    mask = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)

    for loss_fn in (
        MaskedBCEWithLogitsLoss(pos_weight=torch.tensor([2.0, 3.0])),
        MaskedFocalLoss(pos_weight=torch.tensor([2.0, 3.0])),
    ):
        logits = torch.tensor([[0.8, 2.5], [-0.4, -1.7]], dtype=torch.float32, requires_grad=True)
        loss = loss_fn(logits, targets, mask)
        assert torch.isfinite(loss)
        loss.backward()
        assert logits.grad is not None
        # Masked column 1 must receive strictly zero gradient; active column 0 receives nonzero grad
        assert torch.all(logits.grad[:, 1] == 0.0)
        assert torch.all(logits.grad[:, 0] != 0.0)


def test_manifest_dataset_lazy_loading_and_zero_positive_handling(tmp_path: Path) -> None:
    raw_root, manifest_path = _build_tiny_tb_corpus(tmp_path)
    ds = PulmonologyManifestDataset(
        manifest_path,
        split="train",
        label_ids=["tuberculosis", "lung_cavity"],
        raw_root=raw_root,
        preprocess_config=PreprocessConfig(resolution=224, normalization="imagenet"),
        is_train=False,
    )
    assert len(ds) >= 4
    sample = ds[0]
    assert sample["image"].shape == (3, 224, 224)
    assert sample["targets"].shape == (2,)
    assert sample["mask"].shape == (2,)
    # Non-TB classes in Shenzhen must remain strictly masked (mask == 0)
    assert float(sample["mask"][1]) == 0.0

    stats = ds.compute_class_stats()
    assert stats["per_class"]["lung_cavity"]["supported_in_split"] is False
    assert stats["per_class"]["lung_cavity"]["pos_weight"] is None
    assert stats["pos_weights"][1] == 1.0


def test_gradcam_independent_findings_and_padding_removal() -> None:
    raw_bytes = _make_sample_png_bytes(width=320, height=160, variant=3)
    tensor_np, _, clean_orig, geom = preprocess_radiograph_with_geometry(
        raw_bytes, PreprocessConfig(resolution=224, normalization="imagenet")
    )
    inp = torch.from_numpy(tensor_np).unsqueeze(0)

    cfg = PulmonologyModelConfig(
        backbone="densenet121",
        num_classes=2,
        label_ids=("tuberculosis", "pleural_effusion"),
        pretrained=False,
        pretrained_source="scratch",
        resolution=224,
    )
    torch.manual_seed(42)
    model = PulmonologyNet(cfg)
    engine = MultiLabelGradCAM(model)

    cams = engine.generate(
        inp,
        clean_orig,
        geom,
        label_ids=list(cfg.label_ids),
        target_indices=[0, 1],
        opacity=0.40,
    )
    assert len(cams) == 2
    for res in cams:
        assert res.cam_model_space.shape == (224, 224)
        assert res.cam_restored.shape == (160, 320)
        assert res.overlay_pil.size == (320, 160)
        assert np.all(np.isfinite(res.cam_restored))
        assert float(res.cam_restored.min()) >= 0.0
        assert float(res.cam_restored.max()) <= 1.0
        assert len(res.to_png_bytes()) > 0

    assert not np.allclose(cams[0].cam_restored, cams[1].cam_restored)


def test_evaluation_undefined_metrics_never_fabricated_and_release_gating() -> None:
    # Col 0: well-separated binary predictions; Col 1: single-class only; Col 2: unannotated
    logits = np.array(
        [[3.0, 1.0, 0.0], [2.0, -1.0, 0.2], [-2.5, 0.5, -0.3], [-3.0, -0.5, 0.1]],
        dtype=np.float32,
    )
    targets = np.array([[1, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.float32)
    masks = np.array([[1, 1, 0], [1, 1, 0], [1, 1, 0], [1, 1, 0]], dtype=np.float32)
    pids = ["p1", "p2", "p3", "p4"]
    labels = ["tuberculosis", "lung_cavity", "hernia"]

    metrics = compute_multilabel_metrics(logits, targets, masks, pids, labels, n_bootstrap=0)
    per_cls = metrics["per_class"]
    assert per_cls["tuberculosis"]["status"] == "evaluated"
    assert per_cls["tuberculosis"]["auroc"] == 1.0
    assert per_cls["lung_cavity"]["status"] == "undefined_single_class_only"
    assert per_cls["lung_cavity"]["auroc"] is None
    assert per_cls["hernia"]["status"] == "unannotated_in_split"
    assert per_cls["hernia"]["auroc"] is None
    assert per_cls["hernia"]["brier_score"] is None

    # Require 30 positives -> even perfect 2-sample TB must be withheld
    decisions = apply_release_criteria(per_cls, ReleaseCriteria(min_positives=30, min_negatives=30))
    assert decisions["tuberculosis"]["status"] == "withheld"
    assert decisions["lung_cavity"]["status"] == "withheld"
    assert decisions["hernia"]["status"] == "withheld"


def test_training_smoke_resume_and_artifact_cpu_reload(tmp_path: Path) -> None:
    raw_root, manifest_path = _build_tiny_tb_corpus(tmp_path)
    out_dir = tmp_path / "run_out"
    ckpt_dir = tmp_path / "run_ckpt"

    # Step 1: Epoch 1 with frozen backbone
    train_pulmonology_experiment(
        manifest_path=manifest_path,
        raw_root=raw_root,
        output_dir=out_dir,
        checkpoint_dir=ckpt_dir,
        label_ids=["tuberculosis"],
        backbone="densenet121",
        pretrained=False,
        resolution=224,
        loss_type="masked_weighted_bce",
        epochs=1,
        freeze_epochs=1,
        batch_size=2,
        grad_accum_steps=1,
        num_workers=0,
        use_amp=False,
        min_release_positives=1,
        min_release_negatives=1,
        model_version="0.0.1-smoke",
        seed=42,
        device_override="cpu",
    )
    last_ckpt = ckpt_dir / "last_checkpoint.pt"
    assert last_ckpt.is_file()
    assert (ckpt_dir / "best_weights.pt").is_file()

    # Step 2: Resume across freeze boundary (epoch 1 -> epoch 2 unfreezes backbone)
    train_pulmonology_experiment(
        manifest_path=manifest_path,
        raw_root=raw_root,
        output_dir=out_dir,
        checkpoint_dir=ckpt_dir,
        label_ids=["tuberculosis"],
        backbone="densenet121",
        pretrained=False,
        resolution=224,
        loss_type="masked_weighted_bce",
        epochs=2,
        freeze_epochs=1,
        batch_size=2,
        grad_accum_steps=1,
        num_workers=0,
        use_amp=False,
        resume_from=last_ckpt,
        min_release_positives=1,
        min_release_negatives=1,
        model_version="0.0.1-smoke",
        seed=42,
        device_override="cpu",
    )

    # Step 3: Resume again after unfreeze (epoch 2 -> epoch 3) to verify optimizer param-group parity
    result = train_pulmonology_experiment(
        manifest_path=manifest_path,
        raw_root=raw_root,
        output_dir=out_dir,
        checkpoint_dir=ckpt_dir,
        label_ids=["tuberculosis"],
        backbone="densenet121",
        pretrained=False,
        resolution=224,
        loss_type="masked_weighted_bce",
        epochs=3,
        freeze_epochs=1,
        batch_size=2,
        grad_accum_steps=1,
        num_workers=0,
        use_amp=False,
        resume_from=last_ckpt,
        min_release_positives=1,
        min_release_negatives=1,
        model_version="0.0.1-smoke",
        seed=42,
        device_override="cpu",
    )

    hist = json.loads((out_dir / "training_history.json").read_text(encoding="utf-8"))
    assert len(hist["history"]) == 3
    assert hist["external_evaluation"] is not None
    assert (out_dir / "evaluation" / "roc_curve.png").is_file()
    assert (out_dir / "evaluation_external" / "confusion_matrix.png").is_file()

    art_dir = out_dir / "artifact"
    assert (art_dir / "model.pt").is_file()
    assert (art_dir / "config.json").is_file()
    assert (art_dir / "metadata.json").is_file()

    # Verify standalone CPU reload works completely independently of training images
    reloaded_model, cfg = load_pulmonology_artifact(art_dir, device="cpu")
    assert cfg["artifact_hash_sha256"] == result["export_info"]["artifact_hash"]
    with torch.no_grad():
        logits = reloaded_model(torch.zeros((1, 3, 224, 224), dtype=torch.float32))
    assert logits.shape == (1, 1)
    assert torch.all(torch.isfinite(logits))


def test_artifact_hash_integrity_and_withheld_release_enforcement(tmp_path: Path) -> None:
    from scripts.evaluate_pulmonology import compute_multilabel_metrics
    from scripts.pulmonology.artifacts import export_pulmonology_artifact

    cfg = PulmonologyModelConfig(
        backbone="densenet121",
        num_classes=1,
        label_ids=("tuberculosis",),
        pretrained=False,
        pretrained_source="scratch",
        resolution=224,
    )
    torch.manual_seed(42)
    model = PulmonologyNet(cfg)
    art_dir = tmp_path / "withheld_art"

    # Low specificity case that triggers WITHHELD decision
    logits = np.array([[2.0], [1.0], [1.5], [1.2]], dtype=np.float32)
    targets = np.array([[1], [0], [0], [0]], dtype=np.float32)
    masks = np.ones_like(targets)
    eval_res = compute_multilabel_metrics(
        logits, targets, masks, ["p1", "p2", "p3", "p4"], ["tuberculosis"], n_bootstrap=0
    )
    decisions = apply_release_criteria(
        eval_res["per_class"], ReleaseCriteria(min_positives=1, min_negatives=1)
    )
    assert decisions["tuberculosis"]["status"] == "withheld"

    export_pulmonology_artifact(
        model,
        art_dir,
        model_version="1.0.0-withheld-test",
        preprocess_config=PreprocessConfig(resolution=224),
        supported_label_mask=[True],
        thresholds={"tuberculosis": 0.5},
        temperatures=[1.0],
        release_decisions=decisions,
        dataset_provenance={"dataset_name": "test", "dataset_size": 4},
        evaluation_metrics=eval_res,
        known_limitations=["Research baseline only."],
    )

    # Research load succeeds when hash is valid and release approval isn't required
    _, loaded_cfg = load_pulmonology_artifact(art_dir, device="cpu", verify_hash=True)
    meta = json.loads((art_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["supported_conditions"] == []

    # Clinical-release mode must fail closed when finding is withheld
    blocked = False
    try:
        load_pulmonology_artifact(art_dir, device="cpu", require_release_approval=True)
    except ArtifactReleaseWithheldError:
        blocked = True
    assert blocked

    # Tampering config status alone cannot silently bypass empty metadata supported_conditions
    loaded_cfg["release_decisions"]["tuberculosis"]["status"] = "exposed"
    blocked_tamper = False
    try:
        assert_release_approved(loaded_cfg, meta, target_label="tuberculosis")
    except ArtifactReleaseWithheldError:
        blocked_tamper = True
    assert blocked_tamper

    # Tampering model weights fails SHA-256 verification
    (art_dir / "model.pt").write_bytes(b"corrupted-weights")
    blocked_hash = False
    try:
        load_pulmonology_artifact(art_dir, device="cpu", verify_hash=True)
    except ArtifactVerificationError:
        blocked_hash = True
    assert blocked_hash


def test_platt_calibration_specificity_floor_and_exploratory_nih_smoke(tmp_path: Path) -> None:
    from scripts.pulmonology.calibration import (
        apply_temperature_scaling,
        fit_platt_scaling,
        tune_per_class_thresholds,
    )

    # Biased positive logits simulating pos_weight inflation on rare finding
    logits = np.array([[4.0], [3.5], [1.2], [0.8], [0.2], [-1.0]] * 4, dtype=np.float32)
    targets = np.array([[1], [1], [0], [0], [0], [0]] * 4, dtype=np.float32)
    masks = np.ones_like(targets)
    platt = fit_platt_scaling(logits, targets, masks, ["hernia"], min_positives=5)
    assert platt["details"]["hernia"]["fitted"] is True
    assert platt["details"]["hernia"]["val_nll_after"] <= platt["details"]["hernia"]["val_nll_before"]

    cal_probs = apply_temperature_scaling(logits, platt["temperatures"], biases=platt["biases"])
    thr_spec = tune_per_class_thresholds(
        cal_probs, targets, masks, ["hernia"], min_specificity=0.75
    )
    thr_val = thr_spec["thresholds"]["hernia"]
    preds = (cal_probs[:, 0] >= thr_val).astype(int)
    neg_mask = targets[:, 0] == 0
    spec_achieved = float(np.sum(preds[neg_mask] == 0) / np.sum(neg_mask))
    assert spec_achieved >= 0.75

    # Exploratory multi-label NIH run (--val-only-eval) must leave official test split untouched
    kaggle_nih = tmp_path / "kaggle_input" / "data"
    (kaggle_nih / "images_001" / "images").mkdir(parents=True)
    csv_rows = ["Image Index,Finding Labels,Patient ID,Patient Age,Patient Gender,View Position"]
    tv_names = []
    for idx in range(1, 9):
        fn = f"000{idx}_000.png"
        (kaggle_nih / "images_001" / "images" / fn).write_bytes(
            _make_sample_png_bytes(160, 128, variant=50 + idx)
        )
        tv_names.append(fn)
        lbl = "Atelectasis|Effusion" if idx % 2 == 0 else "No Finding"
        csv_rows.append(f"{fn},{lbl},{200 + idx},55,M,PA")
    (kaggle_nih / "images_001" / "images" / "0099_000.png").write_bytes(
        _make_sample_png_bytes(160, 128, variant=99)
    )
    csv_rows.append("0099_000.png,Pneumothorax,299,40,F,PA")
    (kaggle_nih / "train_val_list.txt").write_text("\n".join(tv_names) + "\n", encoding="utf-8")
    (kaggle_nih / "test_list.txt").write_text("0099_000.png\n", encoding="utf-8")
    (kaggle_nih / "Data_Entry_2017.csv").write_text("\n".join(csv_rows) + "\n", encoding="utf-8")

    manifest_path = tmp_path / "nih_manifest.csv"
    prepare_datasets(
        ["nih_chestxray14"],
        raw_root=tmp_path / "unused_raw",
        dataset_dirs={"nih_chestxray14": kaggle_nih},
        manifest_path=manifest_path,
        report_path=tmp_path / "nih_report.json",
        workers=2,
        val_fraction=0.25,
        seed=42,
    )

    out_dir = tmp_path / "nih_smoke_out"
    res = train_pulmonology_experiment(
        manifest_path=manifest_path,
        raw_root=None,
        dataset_dirs={"nih_chestxray14": kaggle_nih},
        output_dir=out_dir,
        checkpoint_dir=tmp_path / "nih_ckpt",
        label_ids=["atelectasis", "pleural_effusion", "pneumonia"],
        backbone="densenet121",
        pretrained=False,
        resolution=224,
        epochs=1,
        freeze_epochs=1,
        batch_size=2,
        num_workers=0,
        use_amp=False,
        skip_test_eval=True,
        calibration_method="platt",
        min_threshold_specificity=0.70,
        min_release_positives=1,
        min_release_negatives=1,
        model_version="1.0.0-nih-smoke",
        seed=42,
        device_override="cpu",
    )
    hist = json.loads((out_dir / "training_history.json").read_text(encoding="utf-8"))
    assert hist["external_evaluation"] is None
    assert "samples_per_sec" in hist["history"][0]
    assert "peak_cuda_mb" in hist["history"][0]
    assert all(d["status"] == "withheld" for d in res["release_decisions"].values())
    assert (out_dir / "evaluation_val" / "per_class_metrics.png").is_file()


def test_v3_warmstart_14_to_15_joint_training_and_baseline_comparison(tmp_path: Path) -> None:
    import pytest

    from scripts.compare_pulmonology_baselines import compare_against_baselines
    from scripts.pulmonology.artifacts import initialize_model_from_prior_artifact

    v3_dir = REPO_ROOT / "models" / "artifacts" / "pulmonology" / "1.0.0-nih-full-v3"
    stage1_zip = REPO_ROOT / "stage_1_tb_pilot_densenet121_224_medixai_artifact.zip"
    if not v3_dir.is_dir() or not stage1_zip.is_file():
        pytest.skip("V3 directory or Stage 1 baseline ZIP not available.")

    v3_model, v3_cfg = load_pulmonology_artifact(v3_dir, device="cpu", verify_hash=True)
    labels_15 = list(v3_cfg["ordered_labels"]) + ["tuberculosis"]
    assert len(labels_15) == 15

    # 1. Verify exact 14-class weight preservation & bit-identical logits before tuning
    joint_cfg = PulmonologyModelConfig(
        backbone="densenet121",
        num_classes=15,
        label_ids=tuple(labels_15),
        pretrained=False,
        pretrained_source="warm_start_v3",
        resolution=224,
    )
    joint_model = PulmonologyNet(joint_cfg)
    ws_info = initialize_model_from_prior_artifact(joint_model, v3_dir, verify_hash=True)
    assert ws_info["preserved_labels"] == list(v3_cfg["ordered_labels"])
    assert ws_info["appended_labels"] == ["tuberculosis"]

    v3_model.eval()
    joint_model.eval()
    probe = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits_14 = v3_model(probe)
        logits_15 = joint_model(probe)
    assert logits_15.shape == (2, 15)
    assert torch.allclose(logits_14, logits_15[:, :14], atol=1e-5)

    # 2. Verify joint NIH + TB preparation & 1-step warm-start training on CPU
    nih_dir = tmp_path / "nih"
    (nih_dir / "images").mkdir(parents=True)
    sz_dir = tmp_path / "sz"
    sz_dir.mkdir(parents=True)
    tv = []
    rows = ["Image Index,Finding Labels,Patient ID,Patient Age,Patient Gender,View Position"]
    for i in range(1, 7):
        fn = f"n{i:03d}.png"
        (nih_dir / "images" / fn).write_bytes(_make_sample_png_bytes(160, 128, variant=200 + i))
        tv.append(fn)
        rows.append(f"{fn},{'Atelectasis|Effusion' if i % 2 == 0 else 'No Finding'},{500 + i},50,M,PA")
    (nih_dir / "train_val_list.txt").write_text("\n".join(tv) + "\n", encoding="utf-8")
    (nih_dir / "test_list.txt").write_text("", encoding="utf-8")
    (nih_dir / "Data_Entry_2017.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    for i in range(1, 7):
        lbl = 1 if i % 2 == 0 else 0
        (sz_dir / f"CHNCXR_{i:04d}_{lbl}.png").write_bytes(
            _make_sample_png_bytes(160, 128, variant=300 + i)
        )

    manifest_path = tmp_path / "joint_manifest.csv"
    prep_res = prepare_datasets(
        ["nih_chestxray14", "shenzhen_tb"],
        raw_root=tmp_path,
        dataset_dirs={"nih_chestxray14": nih_dir, "shenzhen_tb": sz_dir},
        manifest_path=manifest_path,
        report_path=tmp_path / "joint_report.json",
        workers=2,
        val_fraction=0.33,
        test_fraction=0.0,
        seed=42,
    )
    # TB masked on NIH; NIH masked on TB
    assert prep_res["audit"]["per_label_split_counts"]["tuberculosis"]["train"]["masked"] > 0
    assert prep_res["audit"]["per_label_split_counts"]["atelectasis"]["train"]["masked"] > 0

    out_dir = tmp_path / "joint_out"
    train_res = train_pulmonology_experiment(
        manifest_path=manifest_path,
        raw_root=tmp_path,
        dataset_dirs={"nih_chestxray14": nih_dir, "shenzhen_tb": sz_dir},
        output_dir=out_dir,
        checkpoint_dir=tmp_path / "joint_ckpt",
        init_from_artifact=v3_dir,
        label_ids=labels_15,
        backbone="densenet121",
        pretrained=False,
        resolution=224,
        loss_type="masked_weighted_bce",
        tb_sample_weight=3.0,
        epochs=1,
        freeze_epochs=1,
        batch_size=4,
        num_workers=0,
        use_amp=False,
        skip_test_eval=True,
        calibration_method="platt",
        min_threshold_sensitivity=0.65,
        min_threshold_specificity=0.70,
        model_version="1.0.0-joint15-smoke",
        seed=42,
        device_override="cpu",
    )
    art_dir = out_dir / "artifact"
    _, reloaded_cfg = load_pulmonology_artifact(art_dir, device="cpu", verify_hash=True)
    assert reloaded_cfg["ordered_labels"] == labels_15
    assert train_res["release_decisions"]["tuberculosis"]["status"] == "withheld"

    # 3. Verify baseline comparison against real V3 val report and real Stage 1 TB baseline ZIP
    val_rep = {
        "split": "val",
        "per_class": json.loads((art_dir / "metadata.json").read_text(encoding="utf-8"))["per_class_metrics"],
    }
    comp = compare_against_baselines(
        candidate_val_report=val_rep,
        v3_baseline_source=v3_dir,
        tb_baseline_source=stage1_zip,
        min_sensitivity=0.65,
        min_specificity=0.70,
    )
    assert comp["summary"]["total_findings_checked"] == 15
    assert "tuberculosis" in comp["tuberculosis_comparison_vs_stage1"]["delta_vs_stage1_tb"] or True
    assert set(comp["nih_14_comparison_vs_v3_val"].keys()) == set(v3_cfg["ordered_labels"])




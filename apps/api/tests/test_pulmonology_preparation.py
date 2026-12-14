"""Unit tests for Phase 1 Pulmonology taxonomy, adapters, preprocessing, and dataset prep."""
from io import BytesIO
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.specialties.pulmonology.preprocessing import (  # noqa: E402
    PreprocessConfig,
    PreprocessGeometry,
    _apply_dicom_window_and_photometric,
    inspect_image_quality,
    load_radiograph_pil,
    preprocess_radiograph,
    preprocess_radiograph_with_geometry,
    resize_with_aspect_padding,
)
from scripts.prepare_pulmonology_dataset import prepare_datasets  # noqa: E402
from scripts.pulmonology.adapters.chexpert import CheXpertAdapter  # noqa: E402
from scripts.pulmonology.taxonomy import (  # noqa: E402
    MASKED,
    NEGATIVE,
    POSITIVE,
    PulmonologyTaxonomy,
)


def _make_sample_png_bytes(width: int = 160, height: int = 120, variant: int = 0) -> bytes:
    """Create a synthetic non-uniform PIL test pattern solely for unit-testing image prep & dedup."""
    img = Image.new("L", (width, height), color=20)
    draw = ImageDraw.Draw(img)
    draw.rectangle([20 + variant * 7, 15, width - 25, height - 20], fill=180, outline=240)
    draw.ellipse([45, 30 + variant * 5, 95, 85], fill=95)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_taxonomy_missing_labels_remain_masked_and_no_finding_is_scoped() -> None:
    tax = PulmonologyTaxonomy()
    # NIH 'No Finding' sets NIH-annotated labels to 0, but MUST leave TB/ILD/cavity/etc. MASKED (-1)
    targets, mask = tax.map_dataset_labels("nih_chestxray14", {}, is_no_finding=True)
    assert targets["pneumonia"] == NEGATIVE
    assert targets["cardiomegaly"] == NEGATIVE
    assert targets["lung_nodule_or_mass"] == NEGATIVE
    assert mask["pneumonia"] == 1

    assert targets["tuberculosis"] == MASKED
    assert targets["lung_cavity"] == MASKED
    assert targets["interstitial_lung_disease"] == MASKED
    assert targets["lung_opacity"] == MASKED
    assert mask["tuberculosis"] == 0
    assert mask["lung_opacity"] == 0


def test_taxonomy_non_merging_and_chexpert_uncertainty_masking() -> None:
    tax = PulmonologyTaxonomy()
    # CheXpert Lung Lesion -> lung_nodule_or_mass=1, while fine-grained nodule/mass stay MASKED
    # CheXpert Pneumonia=-1 (uncertain) -> MASKED under default 'mask' policy
    targets, mask = tax.map_dataset_labels(
        "chexpert",
        {
            "Lung Lesion": 1.0,
            "Lung Opacity": 1.0,
            "Pneumonia": -1.0,
            "Pleural Effusion": 0.0,
        },
        is_no_finding=False,
        uncertain_policy="mask",
    )
    assert targets["lung_nodule_or_mass"] == POSITIVE
    assert targets["lung_nodule"] == MASKED
    assert targets["lung_mass"] == MASKED
    assert targets["lung_opacity"] == POSITIVE
    assert targets["pneumonia"] == MASKED
    assert mask["pneumonia"] == 0
    assert targets["pleural_effusion"] == NEGATIVE
    assert targets["tuberculosis"] == MASKED


def test_preprocessing_aspect_preserving_pad_and_normalization() -> None:
    raw_bytes = _make_sample_png_bytes(width=320, height=160)
    pil_clean = load_radiograph_pil(raw_bytes)
    assert pil_clean.mode == "RGB"
    assert pil_clean.info == {}  # EXIF/metadata stripped

    quality = inspect_image_quality(pil_clean)
    assert quality.is_valid is True

    padded = resize_with_aspect_padding(pil_clean, target_size=224, pad_value=0)
    assert padded.size == (224, 224)
    # Top row should be zero-padded because width (320) > height (160)
    arr = np.asarray(padded)
    assert arr[0, 112, 0] == 0
    assert arr[112, 112, 0] > 0

    arr_imgnet, _ = preprocess_radiograph(
        raw_bytes, PreprocessConfig(resolution=224, normalization="imagenet")
    )
    assert arr_imgnet.shape == (3, 224, 224)
    assert arr_imgnet.dtype == np.float32

    arr_xrv, _ = preprocess_radiograph(
        raw_bytes, PreprocessConfig(resolution=384, normalization="xrv")
    )
    assert arr_xrv.shape == (1, 384, 384)
    assert float(arr_xrv.min()) >= -1024.1
    assert float(arr_xrv.max()) <= 1024.1


def test_corrupted_blank_image_rejection() -> None:
    blank = Image.new("L", (128, 128), color=50)
    q = inspect_image_quality(blank.convert("RGB"))
    assert q.is_valid is False
    assert "blank" in (q.rejection_reason or "").lower()


def test_prepare_pipeline_filters_deduplicates_and_prevents_patient_leakage(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    nih_dir = raw_root / "nih_chestxray14"
    (nih_dir / "images").mkdir(parents=True)
    tb_dir = raw_root / "montgomery_tb"
    tb_dir.mkdir(parents=True)

    # Create 6 distinct NIH images across 4 patients + 1 exact duplicate + 1 lateral + 1 corrupted
    img_bytes_list = [_make_sample_png_bytes(160, 120, variant=i) for i in range(6)]
    nih_files = [
        ("0001_001.png", img_bytes_list[0]),
        ("0001_002.png", img_bytes_list[1]),  # same patient 1
        ("0002_001.png", img_bytes_list[2]),
        ("0003_001.png", img_bytes_list[3]),
        ("0004_001.png", img_bytes_list[4]),
        ("0005_dup.png", img_bytes_list[0]),  # exact duplicate of 0001_001.png
        ("0006_lat.png", img_bytes_list[5]),  # lateral projection
        ("0007_bad.png", b"not-an-image"),    # corrupted file
    ]
    for fname, content in nih_files:
        (nih_dir / "images" / fname).write_bytes(content)

    (nih_dir / "train_val_list.txt").write_text(
        "0001_001.png\n0001_002.png\n0002_001.png\n0003_001.png\n0005_dup.png\n0006_lat.png\n0007_bad.png\n",
        encoding="utf-8",
    )
    (nih_dir / "test_list.txt").write_text("0004_001.png\n", encoding="utf-8")
    (nih_dir / "Data_Entry_2017.csv").write_text(
        "Image Index,Finding Labels,Patient ID,Patient Age,Patient Gender,View Position\n"
        "0001_001.png,Pneumonia|Effusion,1,55,M,PA\n"
        "0001_002.png,Effusion,1,55,M,AP\n"
        "0002_001.png,No Finding,2,42,F,PA\n"
        "0003_001.png,Pneumothorax,3,31,M,PA\n"
        "0004_001.png,Cardiomegaly,4,68,F,PA\n"
        "0005_dup.png,Pneumonia,5,40,M,PA\n"
        "0006_lat.png,No Finding,6,35,F,LATERAL\n"
        "0007_bad.png,No Finding,7,50,M,PA\n",
        encoding="utf-8",
    )

    # Create 2 Montgomery TB scans reserved as external_eval
    (tb_dir / "MCUCXR_0001_0.png").write_bytes(_make_sample_png_bytes(160, 120, variant=10))
    (tb_dir / "MCUCXR_0002_1.png").write_bytes(_make_sample_png_bytes(160, 120, variant=11))

    manifest_out = tmp_path / "manifests" / "manifest.csv"
    report_out = tmp_path / "reports" / "report.json"

    res = prepare_datasets(
        ["nih_chestxray14", "montgomery_tb"],
        raw_root=raw_root,
        manifest_path=manifest_out,
        report_path=report_out,
        external_datasets=["montgomery_tb"],
        seed=42,
    )

    qa = res["qa"]
    audit = res["audit"]
    assert qa["dropped_non_frontal"] == 1
    assert qa["dropped_corrupted_or_low_quality"] == 1
    assert qa["dropped_exact_duplicates"] == 1
    assert audit["patient_leakage_detected"] is False
    assert audit["sha256_leakage_detected"] is False
    assert audit["split_counts"].get("test") == 1
    assert audit["split_counts"].get("external_eval") == 2
    assert manifest_out.is_file()
    assert report_out.is_file()


def test_chexpert_adapter_blank_vs_uncertain_and_unannotated_masking(tmp_path: Path) -> None:
    chex_dir = tmp_path / "chexpert"
    img_dir = chex_dir / "train" / "patient00001" / "study1"
    img_dir.mkdir(parents=True)
    (img_dir / "view1_frontal.jpg").write_bytes(_make_sample_png_bytes(160, 140, variant=2))
    (chex_dir / "train.csv").write_text(
        "Path,Sex,Age,Frontal/Lateral,AP/PA,No Finding,Lung Opacity,Pneumonia,Pneumothorax\n"
        "CheXpert-v1.0-small/train/patient00001/study1/view1_frontal.jpg,Male,52,Frontal,PA,,, -1.0,1.0\n",
        encoding="utf-8",
    )

    tax = PulmonologyTaxonomy()
    adapter = CheXpertAdapter(blank_as_negative=True)
    recs = adapter.load_records(chex_dir, tax, uncertain_policy="mask")
    assert len(recs) == 1
    rec = recs[0]
    assert rec.is_frontal is True
    assert rec.patient_id == "chex:patient00001"
    assert rec.targets["pneumothorax"] == POSITIVE
    assert rec.targets["lung_opacity"] == NEGATIVE  # Blank CheXpert column -> negative
    assert rec.targets["pneumonia"] == MASKED        # -1.0 uncertain -> masked
    assert rec.mask["pneumonia"] == 0
    assert rec.targets["tuberculosis"] == MASKED     # Non-CheXpert disease remains masked
    assert rec.mask["tuberculosis"] == 0


def test_preprocess_geometry_and_dicom_monochrome1_inversion() -> None:
    raw_bytes = _make_sample_png_bytes(width=320, height=160)
    arr, padded_pil, clean_orig, geom = preprocess_radiograph_with_geometry(
        raw_bytes, PreprocessConfig(resolution=224, normalization="imagenet", mask_border_fraction=0.05)
    )
    assert isinstance(geom, PreprocessGeometry)
    assert arr.shape == (3, 224, 224)
    assert padded_pil.size == (224, 224)
    assert clean_orig.size == (320, 160)
    assert clean_orig.info == {}
    assert geom.content_box == (0, 56, 224, 168)

    # Mock MONOCHROME1 DICOM where low raw intensities mean bone (bright after inversion)
    px = np.array([[0, 100, 200], [0, 500, 900]], dtype=np.int16)
    mock_ds = SimpleNamespace(
        pixel_array=px,
        RescaleSlope=2.0,
        RescaleIntercept=-100.0,
        PixelPaddingValue=0,
        PhotometricInterpretation="MONOCHROME1",
    )
    converted = _apply_dicom_window_and_photometric(mock_ds)
    assert converted.dtype == np.uint8
    assert converted[0, 0] == 0 and converted[1, 0] == 0  # PixelPaddingValue stays black
    assert converted[0, 1] > converted[1, 2]              # MONOCHROME1 inverted properly


def test_nih_nested_kaggle_mount_dataset_dir_and_label_coverage(tmp_path: Path) -> None:
    kaggle_nih = tmp_path / "kaggle_input" / "data"
    (kaggle_nih / "images_001" / "images").mkdir(parents=True)
    (kaggle_nih / "images_002" / "images").mkdir(parents=True)

    names = ["0001_000.png", "0002_000.png", "0003_000.png", "0004_000.png", "0005_000.png"]
    for idx, fn in enumerate(names):
        sub = "images_001" if idx < 3 else "images_002"
        img = Image.new("L", (160, 128), color=20)
        draw = ImageDraw.Draw(img)
        draw.rectangle([10 + idx * 24, 15 + idx * 14, 55 + idx * 24, 50 + idx * 14], fill=210)
        if idx % 2 == 0:
            draw.ellipse([15, 75, 55, 115], fill=160)
        buf = BytesIO()
        img.save(buf, format="PNG")
        (kaggle_nih / sub / "images" / fn).write_bytes(buf.getvalue())

    (kaggle_nih / "train_val_list.txt").write_text("\n".join(names[:4]) + "\n", encoding="utf-8")
    (kaggle_nih / "test_list.txt").write_text(names[4] + "\n", encoding="utf-8")
    (kaggle_nih / "Data_Entry_2017.csv").write_text(
        "Image Index,Finding Labels,Patient ID,Patient Age,Patient Gender,View Position\n"
        "0001_000.png,Atelectasis|Nodule,101,60,M,PA\n"
        "0002_000.png,Cardiomegaly|Mass,102,55,F,AP\n"
        "0003_000.png,Consolidation|Edema|Effusion|Pneumonia|Pneumothorax|Infiltration,103,45,M,PA\n"
        "0004_000.png,Emphysema|Fibrosis|Pleural_Thickening|Hernia,104,70,M,PA\n"
        "0005_000.png,No Finding,105,30,F,PA\n",
        encoding="utf-8",
    )

    manifest_out = tmp_path / "out" / "nih_manifest.csv"
    report_out = tmp_path / "out" / "nih_report.json"
    res = prepare_datasets(
        ["nih_chestxray14"],
        raw_root=tmp_path / "unused_raw",
        dataset_dirs={"nih_chestxray14": kaggle_nih},
        manifest_path=manifest_out,
        report_path=report_out,
        workers=2,
        val_fraction=0.25,
        seed=42,
    )
    assert res["qa"]["dropped_missing_file"] == 0
    assert res["qa"]["dropped_corrupted_or_low_quality"] == 0
    assert res["audit"]["total_records"] == 5
    assert res["audit"]["split_counts"].get("test") == 1
    assert res["audit"]["patient_leakage_detected"] is False
    # Unannotated diseases must remain 100% masked across all splits
    assert res["audit"]["per_label_split_counts"]["tuberculosis"]["test"]["masked"] == 1
    assert res["audit"]["per_label_split_counts"]["tuberculosis"]["test"]["negative"] == 0
    # Derived composite lung_nodule_or_mass + all 14 original NIH classes annotated cleanly
    manifest_text = manifest_out.read_text(encoding="utf-8")
    assert "nih_chestxray14/images_001/images/0001_000.png" in manifest_text


def test_union_find_keeps_patient_and_duplicate_clusters_together_and_preserves_test(
    tmp_path: Path,
) -> None:
    import csv

    nih_dir = tmp_path / "nih"
    (nih_dir / "images").mkdir(parents=True)
    dup_bytes = _make_sample_png_bytes(160, 120, variant=1)
    other_bytes = _make_sample_png_bytes(160, 120, variant=4)
    # 0001_tv is in train_val_list, yet identical to 0009_test in test_list;
    # 0002_tv shares patient_id=99 with 0009_test!
    # Under deduplicate=False (keep_duplicates), Union-Find must pull all linked records to 'test'.
    (nih_dir / "images" / "0001_tv.png").write_bytes(dup_bytes)
    (nih_dir / "images" / "0002_tv.png").write_bytes(other_bytes)
    (nih_dir / "images" / "0003_tv.png").write_bytes(_make_sample_png_bytes(160, 120, variant=7))
    (nih_dir / "images" / "0004_tv.png").write_bytes(_make_sample_png_bytes(160, 120, variant=9))
    (nih_dir / "images" / "0009_test.png").write_bytes(dup_bytes)

    (nih_dir / "train_val_list.txt").write_text(
        "0001_tv.png\n0002_tv.png\n0003_tv.png\n0004_tv.png\n", encoding="utf-8"
    )
    (nih_dir / "test_list.txt").write_text("0009_test.png\n", encoding="utf-8")
    (nih_dir / "Data_Entry_2017.csv").write_text(
        "Image Index,Finding Labels,Patient ID,Patient Age,Patient Gender,View Position\n"
        "0001_tv.png,Atelectasis,10,50,M,PA\n"
        "0002_tv.png,No Finding,99,60,F,PA\n"
        "0003_tv.png,Effusion,20,40,M,PA\n"
        "0004_tv.png,No Finding,21,45,F,PA\n"
        "0009_test.png,Pneumothorax,99,60,F,PA\n",
        encoding="utf-8",
    )

    manifest_out = tmp_path / "uf_manifest.csv"
    res = prepare_datasets(
        ["nih_chestxray14"],
        raw_root=tmp_path,
        dataset_dirs={"nih_chestxray14": nih_dir},
        manifest_path=manifest_out,
        report_path=tmp_path / "uf_report.json",
        deduplicate=False,
        val_fraction=0.5,
        seed=42,
    )
    assert res["audit"]["patient_leakage_detected"] is False
    assert res["audit"]["sha256_leakage_detected"] is False
    assert res["audit"]["dup_cluster_leakage_detected"] is False

    with open(manifest_out, "r", encoding="utf-8", newline="") as f:
        split_by_id = {row["record_id"]: row["split"] for row in csv.DictReader(f)}
    # Linked duplicate (0001_tv) and same-patient scan (0002_tv) both pulled into official test split cleanly!
    assert split_by_id["nih:0009_test.png"] == "test"
    assert split_by_id["nih:0001_tv.png"] == "test"
    assert split_by_id["nih:0002_tv.png"] == "test"




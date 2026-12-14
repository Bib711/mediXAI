"""Compare a 15-class NIH+TB run against V3 (14 NIH findings) & Stage 1 TB pilot baselines.

Also verifies each finding's development calibration & thresholds against sensitivity >= 65%
and specificity >= 70% targets without touching sealed official test sets.
"""
import argparse
import json
from pathlib import Path
from typing import Any
import zipfile

TARGET_SENSITIVITY = 0.65
TARGET_SPECIFICITY = 0.70

METRIC_KEYS = ("auroc", "pr_auc", "sensitivity", "specificity", "precision", "f1", "brier_score")


def _load_json_from_path_or_zip(source: Path, member_suffix: str) -> dict[str, Any]:
    if source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source, "r") as zf:
            matches = [n for n in zf.namelist() if n.endswith(member_suffix)]
            if not matches:
                raise FileNotFoundError(f"Could not find '*{member_suffix}' inside {source}")
            matches.sort(key=len)
            return json.loads(zf.read(matches[0]).decode("utf-8"))
    if source.is_dir():
        cand = source / member_suffix.lstrip("/")
        if cand.is_file():
            return json.loads(cand.read_text(encoding="utf-8"))
    if source.is_file():
        return json.loads(source.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Baseline source not found: {source}")


def _delta_dict(cand: dict[str, Any], base: dict[str, Any]) -> dict[str, float | None]:
    deltas: dict[str, float | None] = {}
    for k in METRIC_KEYS:
        cv = cand.get(k)
        bv = base.get(k)
        if isinstance(cv, (int, float)) and isinstance(bv, (int, float)):
            deltas[k] = round(float(cv) - float(bv), 4)
        else:
            deltas[k] = None
    return deltas


def compare_against_baselines(
    *,
    candidate_val_report: dict[str, Any],
    v3_baseline_source: Path,
    tb_baseline_source: Path,
    candidate_tb_ext_report: dict[str, Any] | None = None,
    min_sensitivity: float = TARGET_SENSITIVITY,
    min_specificity: float = TARGET_SPECIFICITY,
) -> dict[str, Any]:
    """Produce per-finding comparison tables against V3 (NIH 14) & Stage 1 (TB) + target audits."""
    v3_report = _load_json_from_path_or_zip(v3_baseline_source, "val_evaluation_report.json")
    tb_meta = _load_json_from_path_or_zip(tb_baseline_source, "metadata.json")

    v3_per_class = v3_report.get("per_class", {})
    tb_base_metrics = tb_meta.get("per_class_metrics", {}).get("tuberculosis", {})
    cand_val_per_class = candidate_val_report.get("per_class", {})
    cand_ext_per_class = (
        candidate_tb_ext_report.get("per_class", {}) if candidate_tb_ext_report else {}
    )

    nih_comparison: dict[str, dict[str, Any]] = {}
    findings_meeting_targets: list[str] = []
    findings_failing_targets: dict[str, list[str]] = {}

    for lbl, v3_m in v3_per_class.items():
        cm = cand_val_per_class.get(lbl, {})
        sens = cm.get("sensitivity")
        spec = cm.get("specificity")
        meets_sens = isinstance(sens, (int, float)) and sens >= min_sensitivity
        meets_spec = isinstance(spec, (int, float)) and spec >= min_specificity
        meets_both = bool(meets_sens and meets_spec)

        if meets_both:
            findings_meeting_targets.append(lbl)
        else:
            reasons: list[str] = []
            if not meets_sens:
                reasons.append(f"sensitivity {sens} < {min_sensitivity:.2f}")
            if not meets_spec:
                reasons.append(f"specificity {spec} < {min_specificity:.2f}")
            findings_failing_targets[lbl] = reasons

        nih_comparison[lbl] = {
            "candidate_val": cm,
            "v3_val": v3_m,
            "delta_vs_v3": _delta_dict(cm, v3_m),
            "meets_sensitivity_target": meets_sens,
            "meets_specificity_target": meets_spec,
            "meets_both_targets": meets_both,
        }

    # Tuberculosis target verification on development val + comparison against Stage 1 TB baseline
    tb_val = cand_val_per_class.get("tuberculosis", {})
    tb_val_sens = tb_val.get("sensitivity")
    tb_val_spec = tb_val.get("specificity")
    tb_meets_sens = isinstance(tb_val_sens, (int, float)) and tb_val_sens >= min_sensitivity
    tb_meets_spec = isinstance(tb_val_spec, (int, float)) and tb_val_spec >= min_specificity
    tb_meets_both = bool(tb_meets_sens and tb_meets_spec)
    if tb_meets_both:
        findings_meeting_targets.append("tuberculosis")
    else:
        tb_reasons: list[str] = []
        if not tb_meets_sens:
            tb_reasons.append(f"sensitivity {tb_val_sens} < {min_sensitivity:.2f}")
        if not tb_meets_spec:
            tb_reasons.append(f"specificity {tb_val_spec} < {min_specificity:.2f}")
        findings_failing_targets["tuberculosis"] = tb_reasons

    tb_compare_target = cand_ext_per_class.get("tuberculosis") or tb_val
    tb_comparison = {
        "candidate_val": tb_val,
        "candidate_external_eval": cand_ext_per_class.get("tuberculosis"),
        "stage1_tb_baseline_external_eval": tb_base_metrics,
        "comparison_split_used": "external_eval" if cand_ext_per_class.get("tuberculosis") else "val",
        "delta_vs_stage1_tb": _delta_dict(tb_compare_target, tb_base_metrics),
        "val_meets_sensitivity_target": tb_meets_sens,
        "val_meets_specificity_target": tb_meets_spec,
        "val_meets_both_targets": tb_meets_both,
    }

    return {
        "targets": {
            "min_sensitivity": min_sensitivity,
            "min_specificity": min_specificity,
        },
        "nih_14_comparison_vs_v3_val": nih_comparison,
        "tuberculosis_comparison_vs_stage1": tb_comparison,
        "summary": {
            "total_findings_checked": len(nih_comparison) + 1,
            "findings_meeting_both_targets_on_val": findings_meeting_targets,
            "findings_failing_targets_on_val": findings_failing_targets,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare 15-class candidate report against V3 NIH and Stage 1 TB baselines."
    )
    parser.add_argument("--candidate-val-report", type=Path, required=True)
    parser.add_argument("--candidate-ext-report", type=Path, default=None)
    parser.add_argument("--v3-baseline", type=Path, required=True)
    parser.add_argument("--tb-baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--min-sensitivity", type=float, default=TARGET_SENSITIVITY)
    parser.add_argument("--min-specificity", type=float, default=TARGET_SPECIFICITY)
    args = parser.parse_args()

    val_rep = json.loads(args.candidate_val_report.read_text(encoding="utf-8"))
    ext_rep = (
        json.loads(args.candidate_ext_report.read_text(encoding="utf-8"))
        if args.candidate_ext_report and args.candidate_ext_report.is_file()
        else None
    )

    result = compare_against_baselines(
        candidate_val_report=val_rep,
        candidate_tb_ext_report=ext_rep,
        v3_baseline_source=args.v3_baseline,
        tb_baseline_source=args.tb_baseline,
        min_sensitivity=args.min_sensitivity,
        min_specificity=args.min_specificity,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()

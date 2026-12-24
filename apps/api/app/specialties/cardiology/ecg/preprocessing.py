"""Shared 12-lead ECG validation and deterministic signal preprocessing.

SINGLE SOURCE OF TRUTH: Both Kaggle training (scripts/cardiology_ecg/) and local
FastAPI CPU inference call these exact functions. Uses pure NumPy + SciPy with
zero PyTorch dependency so validation remains lightweight.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
from typing import Literal, Sequence

import numpy as np
from scipy.signal import butter, iirnotch, medfilt, resample_poly, sosfiltfilt, filtfilt

# Standard PTB-XL / WFDB 12-lead canonical order
CANONICAL_LEADS: tuple[str, ...] = (
    "I", "II", "III", "AVR", "AVL", "AVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)

# Physical and memory-safety limits (tuned for 8 GB RAM CPU-only local hosts)
MIN_SAMPLING_RATE_HZ: float = 100.0
MAX_SAMPLING_RATE_HZ: float = 2000.0
MIN_DURATION_SECONDS: float = 10.0
MAX_DURATION_SECONDS: float = 600.0
MIN_LEAD_STD_MV: float = 1e-4
MAX_ABS_AMPLITUDE_MV: float = 20.0

_UNIT_SCALE_TO_MV: dict[str, float] = {
    "mv": 1.0,
    "uv": 1e-3,
    "µv": 1e-3,
    "v": 1e3,
}


@dataclass(frozen=True)
class EcgPreprocessConfig:
    """Serializable preprocessing specification embedded in every ECG artifact."""

    target_sample_rate_hz: int = 100
    target_duration_s: float = 10.0
    preset: Literal["resnet1d_standard", "ecgfounder_v1"] = "resnet1d_standard"
    bandpass_low_hz: float = 0.5
    bandpass_high_hz: float = 40.0
    bandpass_order: int = 4
    apply_notch_hz: float | None = None
    notch_q: float = 30.0
    baseline_median_s: float | None = None
    window_strategy: Literal["center", "start"] = "center"
    normalization: Literal["per_lead_zscore", "global_zscore"] = "per_lead_zscore"
    eps: float = 1e-6

    @property
    def target_num_samples(self) -> int:
        return int(round(self.target_sample_rate_hz * self.target_duration_s))

    def to_dict(self) -> dict:
        return {
            "target_sample_rate_hz": self.target_sample_rate_hz,
            "target_duration_s": self.target_duration_s,
            "target_num_samples": self.target_num_samples,
            "preset": self.preset,
            "bandpass_low_hz": self.bandpass_low_hz,
            "bandpass_high_hz": self.bandpass_high_hz,
            "bandpass_order": self.bandpass_order,
            "apply_notch_hz": self.apply_notch_hz,
            "notch_q": self.notch_q,
            "baseline_median_s": self.baseline_median_s,
            "window_strategy": self.window_strategy,
            "normalization": self.normalization,
            "eps": self.eps,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "EcgPreprocessConfig":
        return cls(
            target_sample_rate_hz=int(raw.get("target_sample_rate_hz", 100)),
            target_duration_s=float(raw.get("target_duration_s", 10.0)),
            preset=raw.get("preset", "resnet1d_standard"),
            bandpass_low_hz=float(raw.get("bandpass_low_hz", 0.5)),
            bandpass_high_hz=float(raw.get("bandpass_high_hz", 40.0)),
            bandpass_order=int(raw.get("bandpass_order", 4)),
            apply_notch_hz=raw.get("apply_notch_hz"),
            notch_q=float(raw.get("notch_q", 30.0)),
            baseline_median_s=raw.get("baseline_median_s"),
            window_strategy=raw.get("window_strategy", "center"),
            normalization=raw.get("normalization", "per_lead_zscore"),
            eps=float(raw.get("eps", 1e-6)),
        )


def ecgfounder_preprocess_config() -> EcgPreprocessConfig:
    """Preset matching PKUDigitalHealth/ECGFounder 500 Hz Net1D preprocessing."""
    return EcgPreprocessConfig(
        target_sample_rate_hz=500,
        target_duration_s=10.0,
        preset="ecgfounder_v1",
        bandpass_low_hz=0.67,
        bandpass_high_hz=40.0,
        bandpass_order=4,
        apply_notch_hz=50.0,
        notch_q=30.0,
        baseline_median_s=0.4,
        window_strategy="center",
        normalization="per_lead_zscore",
        eps=1e-8,
    )


@dataclass(frozen=True)
class EcgQualityReport:
    """Structured signal quality gate output — rejects bad signals loudly."""

    is_valid: bool
    rejection_reason: str | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)
    source_sample_rate_hz: float = 0.0
    num_samples: int = 0
    duration_s: float = 0.0
    lead_stds_mv: dict[str, float] = field(default_factory=dict)
    max_abs_mv: float = 0.0


def normalize_lead_name(name: str) -> str:
    """Normalize lead label (strip whitespace, uppercase) without guessing aliases."""
    return name.strip().upper().replace("LEAD_", "").replace("LEAD ", "")


def scale_to_millivolts(signal: np.ndarray, amplitude_unit: str) -> np.ndarray:
    """Convert raw signal amplitudes explicitly into millivolts (mV)."""
    unit_key = amplitude_unit.strip().lower()
    if unit_key not in _UNIT_SCALE_TO_MV:
        raise ValueError(
            f"Unsupported amplitude unit '{amplitude_unit}'. Expected one of: 'mv', 'uv', 'v'."
        )
    return np.asarray(signal, dtype=np.float32) * np.float32(_UNIT_SCALE_TO_MV[unit_key])


def reorder_leads(signal: np.ndarray, lead_names: Sequence[str]) -> np.ndarray:
    """Reorder a (C, N) waveform strictly into CANONICAL_LEADS order.

    Rejects missing, duplicated, or unrecognized lead names instead of guessing.
    """
    arr = np.asarray(signal, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D ECG array (leads, samples), got shape {arr.shape}.")
    if arr.shape[0] != len(lead_names):
        raise ValueError(
            f"Lead name count ({len(lead_names)}) does not match signal rows ({arr.shape[0]})."
        )

    normalized = [normalize_lead_name(n) for n in lead_names]
    seen: set[str] = set()
    duplicates: list[str] = []
    for lead in normalized:
        if lead in seen:
            duplicates.append(lead)
        seen.add(lead)
    if duplicates:
        raise ValueError(f"Duplicate ECG lead(s) detected: {sorted(set(duplicates))}.")

    expected = set(CANONICAL_LEADS)
    unknown = sorted(seen - expected)
    missing = sorted(expected - seen)
    if unknown:
        raise ValueError(f"Unrecognized ECG lead name(s): {unknown}. Expected {list(CANONICAL_LEADS)}.")
    if missing:
        raise ValueError(f"Missing required ECG lead(s): {missing}. All 12 standard leads are required.")

    idx_lookup = {lead: i for i, lead in enumerate(normalized)}
    order = [idx_lookup[lead] for lead in CANONICAL_LEADS]
    return np.ascontiguousarray(arr[order, :], dtype=np.float32)


def validate_ecg_signal(
    signal_mv: np.ndarray,
    sampling_rate_hz: float,
    *,
    min_duration_s: float = MIN_DURATION_SECONDS,
    max_duration_s: float = MAX_DURATION_SECONDS,
) -> EcgQualityReport:
    """Run fail-closed quality checks on a canonical (12, N) mV ECG waveform."""
    if not isinstance(sampling_rate_hz, (int, float)) or not math.isfinite(sampling_rate_hz):
        return EcgQualityReport(False, "Sampling rate must be a finite numeric value.")
    fs = float(sampling_rate_hz)
    if fs < MIN_SAMPLING_RATE_HZ or fs > MAX_SAMPLING_RATE_HZ:
        return EcgQualityReport(
            False,
            f"Sampling rate {fs:.1f} Hz is outside supported range "
            f"[{MIN_SAMPLING_RATE_HZ:.0f}, {MAX_SAMPLING_RATE_HZ:.0f}] Hz.",
            source_sample_rate_hz=fs,
        )

    arr = np.asarray(signal_mv, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != len(CANONICAL_LEADS):
        return EcgQualityReport(
            False,
            f"ECG must have shape (12, N) in canonical lead order; got {tuple(arr.shape)}.",
            source_sample_rate_hz=fs,
        )

    n_samples = int(arr.shape[1])
    duration_s = n_samples / fs
    if duration_s < min_duration_s - 1e-6:
        return EcgQualityReport(
            False,
            f"ECG duration ({duration_s:.2f}s) is shorter than minimum required {min_duration_s:.1f}s.",
            source_sample_rate_hz=fs,
            num_samples=n_samples,
            duration_s=round(duration_s, 3),
        )
    if duration_s > max_duration_s:
        return EcgQualityReport(
            False,
            f"ECG duration ({duration_s:.1f}s) exceeds maximum allowed {max_duration_s:.0f}s.",
            source_sample_rate_hz=fs,
            num_samples=n_samples,
            duration_s=round(duration_s, 3),
        )

    if not np.all(np.isfinite(arr)):
        return EcgQualityReport(
            False,
            "ECG contains NaN or infinite values. Signal rejected.",
            source_sample_rate_hz=fs,
            num_samples=n_samples,
            duration_s=round(duration_s, 3),
        )

    stds = np.std(arr, axis=1)
    lead_stds = {CANONICAL_LEADS[i]: round(float(stds[i]), 5) for i in range(len(CANONICAL_LEADS))}
    flat_leads = [CANONICAL_LEADS[i] for i in range(len(CANONICAL_LEADS)) if stds[i] < MIN_LEAD_STD_MV]
    if flat_leads:
        return EcgQualityReport(
            False,
            f"Flat-line / disconnected lead(s) detected: {flat_leads} (std < {MIN_LEAD_STD_MV} mV).",
            source_sample_rate_hz=fs,
            num_samples=n_samples,
            duration_s=round(duration_s, 3),
            lead_stds_mv=lead_stds,
        )

    max_abs = float(np.max(np.abs(arr)))
    if max_abs > MAX_ABS_AMPLITUDE_MV:
        return EcgQualityReport(
            False,
            f"Amplitude magnitude {max_abs:.2f} mV exceeds sanity bound ±{MAX_ABS_AMPLITUDE_MV:.0f} mV "
            "(check unit selection: mV vs µV).",
            source_sample_rate_hz=fs,
            num_samples=n_samples,
            duration_s=round(duration_s, 3),
            lead_stds_mv=lead_stds,
            max_abs_mv=round(max_abs, 4),
        )

    warnings: list[str] = []
    if max_abs > 10.0:
        warnings.append(
            f"High peak amplitude ({max_abs:.2f} mV) observed; verify electrodes/pacing/units."
        )
    if duration_s > min_duration_s + 0.5:
        warnings.append(
            f"Recording is {duration_s:.1f}s long; deterministic 10.0s window will be selected."
        )

    return EcgQualityReport(
        is_valid=True,
        warnings=tuple(warnings),
        source_sample_rate_hz=fs,
        num_samples=n_samples,
        duration_s=round(duration_s, 3),
        lead_stds_mv=lead_stds,
        max_abs_mv=round(max_abs, 4),
    )


def resample_ecg(signal_mv: np.ndarray, source_fs: float, target_fs: int) -> np.ndarray:
    """Resample (12, N) ECG deterministically via polyphase anti-aliased filtering."""
    src_round = int(round(source_fs))
    if abs(source_fs - target_fs) < 1e-6:
        return np.asarray(signal_mv, dtype=np.float32)

    if abs(source_fs - src_round) < 1e-3:
        frac = Fraction(int(target_fs), src_round).limit_denominator(1000)
    else:
        frac = Fraction(float(target_fs) / float(source_fs)).limit_denominator(1000)
    resampled = resample_poly(signal_mv.astype(np.float64), up=frac.numerator, down=frac.denominator, axis=1)
    return resampled.astype(np.float32)


def filter_ecg(signal_mv: np.ndarray, fs: float, config: EcgPreprocessConfig) -> np.ndarray:
    """Apply zero-phase bandpass (and optional notch + baseline median removal)."""
    x = signal_mv.astype(np.float64, copy=True)

    # Optional mains notch filter (only when strictly below Nyquist)
    if config.apply_notch_hz is not None and 0.0 < config.apply_notch_hz < (fs * 0.48):
        b_notch, a_notch = iirnotch(config.apply_notch_hz, config.notch_q, fs=fs)
        x = filtfilt(b_notch, a_notch, x, axis=1)

    # Clamp upper cutoff safely below Nyquist (e.g., 40 Hz < 50 Hz Nyquist @ 100 Hz)
    nyquist = fs * 0.5
    low_hz = max(0.05, float(config.bandpass_low_hz))
    high_hz = min(float(config.bandpass_high_hz), nyquist * 0.90)
    if low_hz < high_hz and x.shape[1] > 3 * (config.bandpass_order * 2 + 1):
        sos = butter(config.bandpass_order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
        x = sosfiltfilt(sos, x, axis=1)

    # Optional median baseline wander subtraction (used by ECGFounder preset)
    if config.baseline_median_s is not None and config.baseline_median_s > 0:
        kernel = int(round(config.baseline_median_s * fs))
        if kernel % 2 == 0:
            kernel += 1
        kernel = max(3, min(kernel, x.shape[1] if x.shape[1] % 2 == 1 else x.shape[1] - 1))
        for lead_idx in range(x.shape[0]):
            baseline = medfilt(x[lead_idx], kernel_size=kernel)
            x[lead_idx] = x[lead_idx] - baseline

    return x.astype(np.float32)


def select_window(
    signal: np.ndarray,
    target_num_samples: int,
    strategy: Literal["center", "start"] = "center",
) -> np.ndarray:
    """Deterministically slice a (12, N) signal to exact target_num_samples."""
    n = signal.shape[1]
    if n < target_num_samples:
        raise ValueError(
            f"Signal has {n} samples after resampling, fewer than required {target_num_samples}."
        )
    if n == target_num_samples:
        return np.ascontiguousarray(signal, dtype=np.float32)
    start = 0 if strategy == "start" else (n - target_num_samples) // 2
    return np.ascontiguousarray(signal[:, start : start + target_num_samples], dtype=np.float32)


def normalize_ecg(
    signal: np.ndarray,
    mode: Literal["per_lead_zscore", "global_zscore"] = "per_lead_zscore",
    eps: float = 1e-6,
) -> np.ndarray:
    """Apply z-score normalization per lead or globally."""
    arr = signal.astype(np.float32, copy=False)
    if mode == "global_zscore":
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        return ((arr - mean) / (std + eps)).astype(np.float32)
    mean = np.mean(arr, axis=1, keepdims=True)
    std = np.std(arr, axis=1, keepdims=True)
    return ((arr - mean) / (std + eps)).astype(np.float32)


def preprocess_ecg(
    signal_mv: np.ndarray,
    source_sample_rate_hz: float,
    config: EcgPreprocessConfig | None = None,
    *,
    return_display_mv: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Validate, resample, filter, window, and normalize a canonical (12, N) mV ECG.

    Returns float32 array of shape ``(12, target_num_samples)`` ready for PyTorch.
    When ``return_display_mv=True``, also returns the filtered/windowed un-normalized
    mV waveform of shape ``(12, target_num_samples)`` for accurate UI strip rendering.
    """
    cfg = config or EcgPreprocessConfig()
    report = validate_ecg_signal(
        signal_mv,
        source_sample_rate_hz,
        min_duration_s=cfg.target_duration_s,
    )
    if not report.is_valid:
        raise ValueError(report.rejection_reason or "ECG signal failed quality validation.")

    resampled = resample_ecg(signal_mv, source_sample_rate_hz, cfg.target_sample_rate_hz)
    filtered = filter_ecg(resampled, float(cfg.target_sample_rate_hz), cfg)
    windowed_mv = select_window(filtered, cfg.target_num_samples, strategy=cfg.window_strategy)
    normalized = normalize_ecg(windowed_mv, mode=cfg.normalization, eps=cfg.eps)

    if not np.all(np.isfinite(normalized)):
        raise ValueError("Preprocessed ECG produced non-finite values.")

    if return_display_mv:
        return normalized, windowed_mv
    return normalized

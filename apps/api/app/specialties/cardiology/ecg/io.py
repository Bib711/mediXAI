"""Privacy-safe parsers for digital 12-lead ECG uploads (WFDB .hea+.dat and strict .csv).

PRIVACY & SAFETY INVARIANTS:
- Raw uploads stay strictly ephemeral in memory (WFDB parses via an immediately
  deleted temp directory with stripped header comments and generic filename 'record').
- Never log uploaded filenames, raw bytes, WFDB comments, or waveform samples.
- Reject PDFs, images, missing/duplicate/unknown leads, and missing units/sample rates.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import math
from pathlib import Path
import tempfile
from typing import Sequence

import numpy as np

from app.core.errors import (
    DocumentPayloadTooLargeError,
    InputValidationError,
    UnsupportedDocumentTypeError,
)
from app.specialties.cardiology.ecg.preprocessing import (
    CANONICAL_LEADS,
    MAX_SAMPLING_RATE_HZ,
    MIN_SAMPLING_RATE_HZ,
    normalize_lead_name,
    reorder_leads,
    scale_to_millivolts,
)

MAX_HEA_BYTES = 64 * 1024  # 64 KB
MAX_DAT_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_CSV_BYTES = 25 * 1024 * 1024  # 25 MB

_OPTIONAL_TIME_COLUMNS = frozenset({"time", "time_s", "time_ms", "t", "sample", "sample_idx", "index", "timestamp"})
_ALLOWED_CSV_UNITS = frozenset({"mv", "uv", "µv", "v"})


@dataclass(frozen=True)
class ParsedEcgUpload:
    """De-identified canonical (12, N) ECG array in millivolts."""

    signal_mv: np.ndarray
    sampling_rate_hz: float
    source_format: str  # "wfdb" | "csv"
    lead_names: tuple[str, ...] = CANONICAL_LEADS


def _sanitize_wfdb_header(header_bytes: bytes) -> tuple[str, int]:
    """Strip patient comments and original filenames from a WFDB .hea file.

    Returns ``(sanitized_header_text, expected_n_signals)``.
    """
    if not header_bytes:
        raise InputValidationError("WFDB header (.hea) file is empty.")
    if len(header_bytes) > MAX_HEA_BYTES:
        raise DocumentPayloadTooLargeError("WFDB header (.hea) exceeds 64 KB limit.")

    try:
        raw_text = header_bytes.decode("utf-8", errors="replace")
    except Exception as exc:
        raise InputValidationError("Unable to decode WFDB header (.hea) as text.") from exc

    non_comment_lines = [
        line.strip()
        for line in raw_text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if len(non_comment_lines) < 2:
        raise InputValidationError(
            "WFDB header (.hea) must contain a record line and 12 signal lines."
        )

    rec_parts = non_comment_lines[0].split()
    if len(rec_parts) < 4:
        raise InputValidationError(
            "WFDB header record line must include: <record> <n_sig> <fs> <n_samp>."
        )
    try:
        n_sig = int(rec_parts[1])
        fs_token = rec_parts[2].split("/")[0]
        fs_val = float(fs_token)
        n_samp = int(rec_parts[3])
    except ValueError as exc:
        raise InputValidationError("Malformed numeric fields in WFDB header record line.") from exc

    if n_sig != len(CANONICAL_LEADS):
        raise InputValidationError(
            f"WFDB record reports {n_sig} signal(s); exactly 12 standard leads are required."
        )
    if not math.isfinite(fs_val) or fs_val < MIN_SAMPLING_RATE_HZ or fs_val > MAX_SAMPLING_RATE_HZ:
        raise InputValidationError(
            f"WFDB sampling rate ({fs_val} Hz) must be between "
            f"{MIN_SAMPLING_RATE_HZ:.0f} and {MAX_SAMPLING_RATE_HZ:.0f} Hz."
        )
    if n_samp <= 0:
        raise InputValidationError("WFDB header reports zero or negative sample count.")

    sanitized_lines = [f"record {n_sig} {rec_parts[2]} {n_samp}"]
    signal_lines = non_comment_lines[1 : 1 + n_sig]
    if len(signal_lines) != n_sig:
        raise InputValidationError(
            f"Expected {n_sig} signal specification lines in WFDB header; found {len(signal_lines)}."
        )

    for line in signal_lines:
        parts = line.split()
        if len(parts) < 2:
            raise InputValidationError("Malformed signal specification line in WFDB header.")
        parts[0] = "record.dat"
        sanitized_lines.append(" ".join(parts))

    return "\n".join(sanitized_lines) + "\n", n_sig


def parse_wfdb_bytes(header_bytes: bytes, signal_bytes: bytes) -> ParsedEcgUpload:
    """Parse a paired WFDB .hea + .dat ECG with header PII stripped prior to disk temp read."""
    if not signal_bytes:
        raise InputValidationError("WFDB signal (.dat) file is empty.")
    if len(signal_bytes) > MAX_DAT_BYTES:
        raise DocumentPayloadTooLargeError("WFDB signal (.dat) exceeds 25 MB limit.")

    sanitized_hea, _ = _sanitize_wfdb_header(header_bytes)

    try:
        import wfdb
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "WFDB reader package ('wfdb') is not installed. Install apps/api/requirements-dl.txt."
        ) from exc

    with tempfile.TemporaryDirectory(prefix="medixai_ecg_") as tmpdir:
        tmp_path = Path(tmpdir)
        (tmp_path / "record.hea").write_text(sanitized_hea, encoding="utf-8")
        (tmp_path / "record.dat").write_bytes(signal_bytes)
        try:
            record = wfdb.rdrecord(str(tmp_path / "record"), physical=True)
        except Exception as exc:
            raise InputValidationError(
                "Could not decode WFDB signal pair (.hea/.dat). Verify matching record format and 12 channels."
            ) from exc

    if record.p_signal is None or record.sig_name is None:
        raise InputValidationError("WFDB record is missing physical signal values or lead names.")

    arr = np.asarray(record.p_signal, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != len(CANONICAL_LEADS):
        raise InputValidationError(
            f"Expected 12-lead WFDB array (N, 12), got shape {tuple(arr.shape)}."
        )

    # Convert each lead explicitly using its WFDB declared unit (default fail-closed if unknown)
    raw_units: Sequence[str] = list(record.units or [])
    if len(raw_units) != len(CANONICAL_LEADS):
        raise InputValidationError("WFDB header is missing explicit amplitude units for all 12 leads.")

    signal_mv = np.empty((len(CANONICAL_LEADS), arr.shape[0]), dtype=np.float32)
    for col_idx, unit in enumerate(raw_units):
        unit_clean = str(unit or "").strip().lower()
        if unit_clean not in _ALLOWED_CSV_UNITS:
            raise InputValidationError(
                f"Unsupported WFDB amplitude unit '{unit}' for lead '{record.sig_name[col_idx]}'. "
                "Supported units: mV, uV, V."
            )
        try:
            signal_mv[col_idx] = scale_to_millivolts(arr[:, col_idx], unit_clean)
        except ValueError as exc:
            raise InputValidationError(str(exc)) from exc

    try:
        ordered = reorder_leads(signal_mv, list(record.sig_name))
    except ValueError as exc:
        raise InputValidationError(str(exc)) from exc

    return ParsedEcgUpload(
        signal_mv=ordered,
        sampling_rate_hz=float(record.fs),
        source_format="wfdb",
    )


def parse_csv_bytes(
    csv_bytes: bytes,
    *,
    sampling_rate_hz: float | None,
    amplitude_unit: str | None,
) -> ParsedEcgUpload:
    """Parse a strict self-describing 12-lead ECG CSV without guessing rate or units."""
    if sampling_rate_hz is None or not math.isfinite(sampling_rate_hz):
        raise InputValidationError(
            "CSV ECG uploads require an explicit 'sampling_rate_hz' parameter (100–2000 Hz)."
        )
    fs = float(sampling_rate_hz)
    if fs < MIN_SAMPLING_RATE_HZ or fs > MAX_SAMPLING_RATE_HZ:
        raise InputValidationError(
            f"sampling_rate_hz ({fs:.1f} Hz) must be between "
            f"{MIN_SAMPLING_RATE_HZ:.0f} and {MAX_SAMPLING_RATE_HZ:.0f} Hz."
        )

    unit_clean = (amplitude_unit or "").strip().lower()
    if unit_clean not in _ALLOWED_CSV_UNITS:
        raise InputValidationError(
            "CSV ECG uploads require an explicit 'amplitude_unit' ('mv', 'uv', or 'v')."
        )

    if not csv_bytes:
        raise InputValidationError("CSV ECG file is empty.")
    if len(csv_bytes) > MAX_CSV_BYTES:
        raise DocumentPayloadTooLargeError("CSV ECG file exceeds 25 MB limit.")

    try:
        text = csv_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InputValidationError("CSV ECG file must be UTF-8 encoded text.") from exc

    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    if not header:
        raise InputValidationError("CSV ECG file is missing a header row with the 12 lead names.")

    raw_cols = [col.strip() for col in header]
    if any(col == "" for col in raw_cols):
        raise InputValidationError("CSV header contains an empty column name.")

    lead_indices: list[int] = []
    lead_names: list[str] = []
    for idx, col in enumerate(raw_cols):
        if col.lower() in _OPTIONAL_TIME_COLUMNS:
            continue
        lead_indices.append(idx)
        lead_names.append(normalize_lead_name(col))

    expected_cols = len(raw_cols)
    rows: list[list[float]] = []
    for row_num, row in enumerate(reader, start=2):
        if not row or all(cell.strip() == "" for cell in row):
            continue
        if len(row) != expected_cols:
            raise InputValidationError(
                f"CSV row {row_num} has {len(row)} columns; expected {expected_cols}."
            )
        vals: list[float] = []
        for idx in lead_indices:
            cell = row[idx].strip()
            if cell == "":
                raise InputValidationError(
                    f"CSV row {row_num} contains a missing value in column '{raw_cols[idx]}'."
                )
            try:
                num = float(cell)
            except ValueError as exc:
                raise InputValidationError(
                    f"CSV row {row_num} contains a non-numeric value in column '{raw_cols[idx]}'."
                ) from exc
            if not math.isfinite(num):
                raise InputValidationError(
                    f"CSV row {row_num} contains a non-finite value (NaN/Inf)."
                )
            vals.append(num)
        rows.append(vals)

    if not rows:
        raise InputValidationError("CSV ECG file contains no data rows.")

    matrix = np.asarray(rows, dtype=np.float32).T  # (C, N)
    try:
        ordered_raw = reorder_leads(matrix, lead_names)
        signal_mv = scale_to_millivolts(ordered_raw, unit_clean)
    except ValueError as exc:
        raise InputValidationError(str(exc)) from exc

    return ParsedEcgUpload(
        signal_mv=signal_mv,
        sampling_rate_hz=fs,
        source_format="csv",
    )


def classify_uploaded_ecg_files(
    file_entries: Sequence[tuple[str, bytes]],
    *,
    sampling_rate_hz: float | None = None,
    amplitude_unit: str | None = None,
) -> ParsedEcgUpload:
    """Validate uploaded file extensions and dispatch to WFDB or strict CSV parser.

    Does NOT log filenames or raw bytes.
    """
    if not file_entries:
        raise InputValidationError("Upload a paired WFDB (.hea + .dat) ECG or one 12-lead .csv file.")
    if len(file_entries) > 2:
        raise InputValidationError(
            "Too many files uploaded. Provide either one .csv file or one WFDB .hea/.dat pair."
        )

    exts = [Path(name or "").suffix.lower() for name, _ in file_entries]
    if any(ext in {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"} for ext in exts):
        raise UnsupportedDocumentTypeError(
            "Image/PDF waveform digitization is not supported. Upload digital 12-lead ECG data "
            "(.hea + .dat WFDB pair or strict .csv). Use the Cardiology Document Upload tab for printed report text."
        )

    if len(file_entries) == 1:
        if exts[0] == ".csv":
            return parse_csv_bytes(
                file_entries[0][1],
                sampling_rate_hz=sampling_rate_hz,
                amplitude_unit=amplitude_unit,
            )
        if exts[0] in {".hea", ".dat"}:
            raise InputValidationError(
                "WFDB uploads require BOTH the .hea header file and the matching .dat signal file."
            )
        raise UnsupportedDocumentTypeError(
            "Unsupported ECG file format. Upload a WFDB (.hea + .dat) pair or a 12-lead .csv file."
        )

    # Exactly 2 files: must be one .hea and one .dat
    if set(exts) != {".hea", ".dat"}:
        raise UnsupportedDocumentTypeError(
            "When uploading two files, provide exactly one .hea header file and one .dat signal file."
        )
    hea_bytes = file_entries[0][1] if exts[0] == ".hea" else file_entries[1][1]
    dat_bytes = file_entries[0][1] if exts[0] == ".dat" else file_entries[1][1]
    return parse_wfdb_bytes(hea_bytes, dat_bytes)

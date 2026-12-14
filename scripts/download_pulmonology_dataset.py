"""Staged Pulmonology dataset acquisition helper & provenance catalog.

Safety & reliability features:
- Never downloads datasets automatically without explicit CLI approval flags.
- Never bypasses PhysioNet CITI/DUA, Stanford AIMI RUA, or Kaggle authentication.
- Never stores or logs user credentials.
- Verifies available disk space before download and extraction.
- Supports resumable HTTP Range downloads via temporary .part files + size verification.
- Validates ZIP archive member paths against zip-slip path traversal before extraction.

Usage:
    python scripts/download_pulmonology_dataset.py --plan
    python scripts/download_pulmonology_dataset.py --dataset montgomery_tb --approve-download
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
import shutil
import sys
import urllib.error
from urllib.parse import unquote, urljoin, urlparse
import urllib.request
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_ROOT = PROJECT_ROOT / "data" / "pulmonology" / "raw"
USER_AGENT = "MediXAI-Pulmonology/1.0"


@dataclass(frozen=True)
class DatasetCatalogEntry:
    id: str
    display_name: str
    stage: str
    access_type: str  # "open_direct" | "kaggle_account" | "credentialed_dua" | "institutional_dua"
    official_url: str
    direct_download_url: str | None
    download_size_gb: float
    extracted_size_gb: float
    images_count: str
    patients_count: str
    license_summary: str
    instructions: str
    lhncbc_index_url: str | None = None


DATASET_CATALOG: dict[str, DatasetCatalogEntry] = {
    "montgomery_tb": DatasetCatalogEntry(
        id="montgomery_tb",
        display_name="Montgomery County CXR Set (NLM)",
        stage="Stage 1 (Small Open Pilot)",
        access_type="open_direct",
        official_url="https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/index.html",
        direct_download_url="https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip",
        lhncbc_index_url="https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/index.html",
        download_size_gb=0.62,
        extracted_size_gb=0.60,
        images_count="138 PA PNGs + lung masks",
        patients_count="138",
        license_summary="Open NLM/NIH public research release (Jaeger et al., 2014 attribution required)",
        instructions="Direct HTTP download supported once approved (--approve-download).",
    ),
    "shenzhen_tb": DatasetCatalogEntry(
        id="shenzhen_tb",
        display_name="Shenzhen Hospital CXR Set (NLM)",
        stage="Stage 1 (Small Open Pilot)",
        access_type="open_direct",
        official_url="https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Shenzhen-Hospital-CXR-Set/index.html",
        direct_download_url="https://openi.nlm.nih.gov/imgs/collections/ChinaSet_AllFiles.zip",
        lhncbc_index_url="https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Shenzhen-Hospital-CXR-Set/index.html",
        download_size_gb=3.77,
        extracted_size_gb=3.65,
        images_count="662 PA PNGs",
        patients_count="662",
        license_summary="Open NLM/NIH public research release (Jaeger et al., 2014 attribution required)",
        instructions="Requires --approve-download AND --approve-large-download (>1 GB).",
    ),
    "nih_chestxray14": DatasetCatalogEntry(
        id="nih_chestxray14",
        display_name="NIH ChestX-ray14",
        stage="Stage 2 (Primary Multi-Label Core — Colab Recommended)",
        access_type="kaggle_account",
        official_url="https://nihcc.app.box.com/v/ChestXray-NIHCC",
        direct_download_url=None,
        download_size_gb=42.0,
        extracted_size_gb=49.0,
        images_count="112,120 frontal PNGs (1024x1024)",
        patients_count="30,805",
        license_summary="NIH Clinical Center public research dataset (Wang et al., 2017 citation required)",
        instructions=(
            "Download via Kaggle mirror (https://www.kaggle.com/datasets/nih-chest-xrays/data) "
            "or official NIH Box (https://nihcc.app.box.com/v/ChestXray-NIHCC) / GCS mirror "
            "directly inside Google Colab or to data/pulmonology/raw/nih_chestxray14/."
        ),
    ),
    "chexpert_small": DatasetCatalogEntry(
        id="chexpert_small",
        display_name="Stanford CheXpert-v1.0-small",
        stage="Stage 2 (Primary Multi-Label Expansion — Colab Recommended)",
        access_type="institutional_dua",
        official_url="https://stanfordmlgroup.github.io/competitions/chexpert/",
        direct_download_url=None,
        download_size_gb=11.0,
        extracted_size_gb=11.5,
        images_count="224,316 radiographs (downscaled max dim 320 px)",
        patients_count="65,240",
        license_summary="Stanford University Dataset Research Use Agreement (non-commercial research)",
        instructions=(
            "Register and accept Stanford AIMI Research Use Agreement at "
            "https://aimi.stanford.edu / https://stanfordmlgroup.github.io/competitions/chexpert/, "
            "then place extracted archive under data/pulmonology/raw/chexpert/."
        ),
    ),
    "vindr_cxr": DatasetCatalogEntry(
        id="vindr_cxr",
        display_name="VinDr-CXR v1.0.0 (PhysioNet)",
        stage="Stage 3 (High-Value Radiologist Consensus + External/BBox + TB/ILD/Cavity)",
        access_type="credentialed_dua",
        official_url="https://physionet.org/content/vindr-cxr/1.0.0/",
        direct_download_url=None,
        download_size_gb=192.3,
        extracted_size_gb=200.0,
        images_count="18,000 PA DICOMs (15,000 train, 3,000 test)",
        patients_count="De-identified scan-level (18,000 scans)",
        license_summary="PhysioNet Credentialed Health Data License 1.5.0 (CITI training + DUA required)",
        instructions=(
            "1. Create PhysioNet account and complete CITI 'Data or Specimens Only Research'.\n"
            "2. Sign VinDr-CXR DUA at https://physionet.org/content/vindr-cxr/1.0.0/.\n"
            "3. Download CSV annotations first (small) or stream/downsample DICOMs in Colab/cloud "
            "rather than filling local laptop C:/D: drives."
        ),
    ),
    "kermany_pneumonia": DatasetCatalogEntry(
        id="kermany_pneumonia",
        display_name="Kermany Pediatric Chest X-Ray Pneumonia",
        stage="Optional (Isolated Pediatric Benchmark Only)",
        access_type="open_direct",
        official_url="https://data.mendeley.com/datasets/rscbjbr9sj/3",
        direct_download_url=None,
        download_size_gb=1.15,
        extracted_size_gb=1.25,
        images_count="5,856 pediatric AP JPEGs (5,216 train, 624 test, 16 val)",
        patients_count="Pediatric cohort (ages 1-5)",
        license_summary="CC BY 4.0 (Mendeley Data)",
        instructions="Download from https://data.mendeley.com/datasets/rscbjbr9sj/3 into data/pulmonology/raw/kermany/.",
    ),
    "padchest": DatasetCatalogEntry(
        id="padchest",
        display_name="BIMCV PadChest (Optional / Metadata Only Locally)",
        stage="Optional (Excluded from Full Download due to 1.02 TB size)",
        access_type="institutional_dua",
        official_url="http://bimcv.cipf.es/bimcv-projects/padchest/",
        direct_download_url=None,
        download_size_gb=1020.0,
        extracted_size_gb=1100.0,
        images_count="~160,868 images",
        patients_count="~67,000",
        license_summary="BIMCV Research & Educational Use Agreement (non-commercial)",
        instructions="Too large (~1.02 TB) for local or Colab Free disk; not recommended for full download.",
    ),
    "mimic_cxr": DatasetCatalogEntry(
        id="mimic_cxr",
        display_name="MIMIC-CXR-JPG v2.0.0 (Optional / Excluded from Full Download)",
        stage="Optional (Excluded from Full Download due to ~570 GB size)",
        access_type="credentialed_dua",
        official_url="https://physionet.org/content/mimic-cxr-jpg/2.0.0/",
        direct_download_url=None,
        download_size_gb=570.3,
        extracted_size_gb=580.0,
        images_count="377,110 JPGs (227,835 studies)",
        patients_count="227,827",
        license_summary="PhysioNet Credentialed Health Data License (CITI + DUA required)",
        instructions="Requires CITI training + ~570 GB storage; not recommended for full local download.",
    ),
}


def check_disk_space(target_dir: Path, required_gb: float) -> tuple[float, bool]:
    """Return (free_gb, has_enough_space) on the target filesystem."""
    target_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(target_dir)
    free_gb = usage.free / (1024**3)
    return round(free_gb, 2), free_gb >= required_gb


def _probe_remote_archive(url: str) -> tuple[int | None, bool]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        length_hdr = resp.headers.get("Content-Length")
        total_bytes = int(length_hdr) if length_hdr and length_hdr.isdigit() else None
        supports_range = "bytes" in (resp.headers.get("Accept-Ranges") or "").lower()
        return total_bytes, supports_range


class _LhncbcIndexParser(HTMLParser):
    """Parse official NLM LHNCBC directory index HTML tables (href + expected byte size)."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[tuple[str, str]] = []
        self._href: str | None = None
        self._td_class: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "td":
            self._td_class = attr_map.get("class")
        elif tag == "a" and self._td_class == "link":
            self._href = attr_map.get("href")

    def handle_data(self, data: str) -> None:
        if self._td_class == "size" and self._href is not None:
            self.rows.append((self._href, data.strip()))
            self._href = None


def _collect_lhncbc_tree(
    index_url: str,
    target_dir: Path,
    *,
    allowed_prefix: str | None = None,
) -> list[tuple[str, Path, int | None]]:
    """Recursively enumerate files under an official LHNCBC index URL safely."""
    parsed_root = urlparse(index_url)
    root_prefix = allowed_prefix or (
        f"{parsed_root.scheme}://{parsed_root.netloc}{parsed_root.path.rsplit('/', 1)[0]}/"
    )
    resolved_target = target_dir.resolve()

    def _walk(cur_url: str, cur_rel: Path, acc: list[tuple[str, Path, int | None]]) -> None:
        req = urllib.request.Request(cur_url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        parser = _LhncbcIndexParser()
        parser.feed(html)
        for href, size_str in parser.rows:
            if href.startswith("?") or href.startswith("#") or href.startswith("../"):
                continue
            child_url = urljoin(cur_url, href)
            if not child_url.startswith(root_prefix):
                continue
            if href.endswith("/index.html"):
                subdir_name = unquote(href[: -len("/index.html")].strip("/"))
                if subdir_name in {"", ".", ".."}:
                    continue
                _walk(child_url, cur_rel / subdir_name, acc)
            else:
                local_name = Path(unquote(href)).name
                dest = (resolved_target / cur_rel / local_name).resolve()
                if dest != resolved_target and resolved_target not in dest.parents:
                    raise RuntimeError(f"Blocked unsafe LHNCBC destination path: {dest}")
                expected_size = int(size_str) if size_str.isdigit() else None
                acc.append((child_url, dest, expected_size))

    results: list[tuple[str, Path, int | None]] = []
    _walk(index_url, Path("."), results)
    return results


def _download_single_verified_file(url: str, dest: Path, expected_bytes: int | None) -> int:
    if dest.is_file() and expected_bytes is not None and dest.stat().st_size == expected_bytes:
        return expected_bytes

    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp, open(part_path, "wb") as out_f:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
            actual = part_path.stat().st_size
            if expected_bytes is not None and actual != expected_bytes:
                raise RuntimeError(
                    f"Size mismatch for {dest.name}: expected {expected_bytes}, got {actual}"
                )
            part_path.replace(dest)
            return actual
        except Exception as exc:
            last_err = exc
            part_path.unlink(missing_ok=True)
            if attempt == 3:
                raise RuntimeError(f"Failed downloading {url}: {last_err}") from last_err
    return 0


def download_lhncbc_tree(index_url: str, target_dir: Path, *, max_workers: int = 6) -> tuple[int, int]:
    """Download all files from an official NLM LHNCBC directory index with size verification."""
    entries = _collect_lhncbc_tree(index_url, target_dir)
    if not entries:
        raise RuntimeError(f"No files found at LHNCBC index: {index_url}")

    total_expected = sum(s or 0 for _, _, s in entries)
    print(
        f"Discovered {len(entries)} files (~{total_expected / (1024**2):.1f} MB) at LHNCBC CDN.",
        flush=True,
    )
    completed = 0
    total_bytes = 0
    step_report = max(1, len(entries) // 10)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(_download_single_verified_file, url, dest, exp)
            for url, dest, exp in entries
        ]
        for fut in as_completed(futures):
            total_bytes += fut.result()
            completed += 1
            if completed % step_report == 0 or completed == len(entries):
                pct = int(completed * 100 / len(entries))
                print(
                    f"  Progress: {completed}/{len(entries)} files ({pct}%, "
                    f"{total_bytes / (1024**2):.1f} MB)",
                    flush=True,
                )
    return len(entries), total_bytes


def resumable_http_download(url: str, dest_path: Path, *, chunk_size: int = 1024 * 1024) -> int:
    """Download url to dest_path with HTTP Range resume support and byte-size verification."""
    expected_bytes, supports_range = _probe_remote_archive(url)

    if dest_path.is_file() and expected_bytes is not None and dest_path.stat().st_size == expected_bytes:
        print(
            f"Archive already present and size-verified ({expected_bytes:,} bytes): {dest_path}",
            flush=True,
        )
        return expected_bytes

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    existing_bytes = part_path.stat().st_size if part_path.is_file() else 0

    headers = {"User-Agent": USER_AGENT}
    mode = "wb"
    if existing_bytes > 0 and supports_range:
        if expected_bytes is not None and existing_bytes == expected_bytes:
            part_path.replace(dest_path)
            return expected_bytes
        if expected_bytes is not None and existing_bytes > expected_bytes:
            part_path.unlink(missing_ok=True)
            existing_bytes = 0
        else:
            headers["Range"] = f"bytes={existing_bytes}-"
            mode = "ab"
            print(f"Resuming download from byte {existing_bytes:,} ...", flush=True)
    else:
        existing_bytes = 0

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in ctype:
                raise RuntimeError(
                    f"Server returned unexpected HTML error payload instead of binary archive ({url})."
                )
            status = getattr(resp, "status", 200)
            if mode == "ab" and status != 206:
                mode = "wb"
                existing_bytes = 0
            downloaded = existing_bytes
            last_pct = -10
            with open(part_path, mode) as out_f:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    if expected_bytes:
                        pct = int(downloaded * 100 / expected_bytes)
                        if pct >= last_pct + 10:
                            last_pct = pct
                            print(
                                f"  Downloaded {downloaded / (1024**2):.1f} / "
                                f"{expected_bytes / (1024**2):.1f} MB ({pct}%)",
                                flush=True,
                            )
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and expected_bytes and existing_bytes == expected_bytes:
            part_path.replace(dest_path)
            return expected_bytes
        raise

    final_size = part_path.stat().st_size
    if expected_bytes is not None and final_size != expected_bytes:
        raise RuntimeError(
            f"Incomplete download for {dest_path.name}: expected {expected_bytes} bytes, got {final_size}."
        )

    part_path.replace(dest_path)
    return final_size


def safe_extract_zip(archive_path: Path, target_dir: Path) -> int:
    """Validate ZIP integrity and extract members safely without path traversal (zip-slip)."""
    resolved_root = target_dir.resolve()
    extracted_count = 0
    with zipfile.ZipFile(archive_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise RuntimeError(f"Corrupted ZIP member detected in {archive_path.name}: {bad_member}")

        for member in zf.infolist():
            member_dest = (resolved_root / member.filename).resolve()
            if member_dest != resolved_root and resolved_root not in member_dest.parents:
                raise RuntimeError(
                    f"Unsafe archive entry path traversal blocked: {member.filename}"
                )
        zf.extractall(resolved_root)
        extracted_count = sum(1 for m in zf.infolist() if not m.is_dir())
    return extracted_count


def print_acquisition_plan(raw_root: Path = RAW_DATA_ROOT) -> None:
    """Display the verified dataset catalog, storage footprint, and presence under raw_root."""
    print("=" * 78)
    print("MediXAI Pulmonology — Staged Dataset Acquisition Plan (No Auto-Download)")
    print("=" * 78)
    for entry in DATASET_CATALOG.values():
        local_dir = raw_root / entry.id
        present = local_dir.exists() and any(local_dir.iterdir())
        status = "PRESENT" if present else "NOT DOWNLOADED"
        print(
            f"\n[{entry.id}] {entry.display_name}\n"
            f"  Stage      : {entry.stage}\n"
            f"  Status     : {status} ({local_dir})\n"
            f"  Access     : {entry.access_type}\n"
            f"  Scale      : {entry.images_count} | Patients: {entry.patients_count}\n"
            f"  Storage    : ~{entry.download_size_gb} GB download / ~{entry.extracted_size_gb} GB extracted\n"
            f"  License    : {entry.license_summary}\n"
            f"  Source URL : {entry.official_url}\n"
            f"  Notes      : {entry.instructions}"
        )


def download_open_dataset(
    dataset_id: str,
    *,
    raw_root: Path = RAW_DATA_ROOT,
    approve_download: bool,
    approve_large_download: bool,
    remove_archive_after_verify: bool = False,
    source: str = "auto",
) -> None:
    if dataset_id not in DATASET_CATALOG:
        raise KeyError(f"Unknown dataset '{dataset_id}'. Choices: {sorted(DATASET_CATALOG)}")

    entry = DATASET_CATALOG[dataset_id]
    if not approve_download:
        print(
            f"Refusing to download '{dataset_id}' without explicit --approve-download flag.\n"
            f"Official URL: {entry.official_url}\n"
            f"Instructions: {entry.instructions}"
        )
        sys.exit(2)

    if entry.access_type != "open_direct" or (
        not entry.lhncbc_index_url and not entry.direct_download_url
    ):
        print(
            f"Dataset '{dataset_id}' requires manual portal registration / DUA ({entry.access_type}).\n"
            f"MediXAI will never bypass access controls. Follow official instructions:\n"
            f"  URL: {entry.official_url}\n"
            f"  {entry.instructions}"
        )
        sys.exit(2)

    if entry.download_size_gb > 1.0 and not approve_large_download:
        print(
            f"Dataset '{dataset_id}' is ~{entry.download_size_gb} GB (>1 GB threshold).\n"
            f"Re-run with both --approve-download and --approve-large-download to confirm."
        )
        sys.exit(2)

    target_dir = raw_root / dataset_id
    use_lhncbc = (source == "lhncbc_cdn" or source == "auto") and bool(entry.lhncbc_index_url)
    required_gb = round(
        (entry.extracted_size_gb if use_lhncbc else entry.download_size_gb + entry.extracted_size_gb)
        + 1.0,
        2,
    )
    free_gb, ok_space = check_disk_space(target_dir, required_gb)
    if not ok_space:
        raise RuntimeError(
            f"Insufficient disk space at {target_dir}: {free_gb} GB free, need >= {required_gb} GB."
        )

    if use_lhncbc and entry.lhncbc_index_url:
        print(
            f"Downloading {entry.display_name} from official NLM LHNCBC CDN -> {target_dir} "
            f"(free disk: {free_gb} GB)...",
            flush=True,
        )
        file_count, total_bytes = download_lhncbc_tree(entry.lhncbc_index_url, target_dir)
        print(
            f"Download complete and verified: {file_count} files ({total_bytes:,} bytes) in {target_dir}",
            flush=True,
        )
        return

    assert entry.direct_download_url is not None
    archive_name = Path(entry.direct_download_url).name
    archive_path = target_dir / archive_name

    print(
        f"Downloading {entry.display_name} -> {archive_path} (free disk: {free_gb} GB)...",
        flush=True,
    )
    final_bytes = resumable_http_download(entry.direct_download_url, archive_path)
    print(f"Download complete ({final_bytes:,} bytes). Verifying and extracting safely...", flush=True)
    file_count = safe_extract_zip(archive_path, target_dir)
    print(f"Extracted {file_count} files safely to {target_dir}", flush=True)

    if remove_archive_after_verify:
        archive_path.unlink(missing_ok=True)
        print(f"Removed verified archive {archive_path.name} to conserve disk space.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect Pulmonology dataset acquisition plan or execute approved open downloads."
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Print verified dataset catalog, sizes, licenses, and local status (default).",
    )
    parser.add_argument("--raw-root", type=Path, default=RAW_DATA_ROOT)
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset ID to inspect or download (only open_direct datasets download automatically).",
    )
    parser.add_argument(
        "--approve-download",
        action="store_true",
        help="Explicit user approval to download an open-access dataset.",
    )
    parser.add_argument(
        "--approve-large-download",
        action="store_true",
        help="Explicit user approval for datasets > 1.0 GB.",
    )
    parser.add_argument(
        "--remove-archive",
        action="store_true",
        help="Delete compressed archive ONLY after ZIP CRC integrity verification succeeds.",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "lhncbc_cdn", "openi_zip"],
        default="auto",
        help="Official download transport ('auto' prefers NLM LHNCBC CDN when available).",
    )
    args = parser.parse_args()

    if args.dataset:
        download_open_dataset(
            args.dataset,
            raw_root=args.raw_root,
            approve_download=args.approve_download,
            approve_large_download=args.approve_large_download,
            remove_archive_after_verify=args.remove_archive,
            source=args.source,
        )
    else:
        print_acquisition_plan(raw_root=args.raw_root)


if __name__ == "__main__":
    main()

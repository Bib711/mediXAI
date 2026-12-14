"""Shared deterministic chest X-ray preprocessing for training, evaluation, and inference.

Supports PNG, JPEG, and research DICOM images with:
- Proper DICOM PhotometricInterpretation handling (MONOCHROME1 inversion, RescaleSlope/Intercept,
  PixelPaddingValue masking, VOI LUT windowing with robust percentile fallback)
- EXIF orientation normalization and metadata/PII stripping
- Aspect-ratio-preserving resize + zero/black padding to 224, 384, or 512 px
- Exact PreprocessGeometry tracking for coordinate restoration & unpadded Grad-CAM alignment
- Grayscale -> 3-channel RGB conversion
- Model-specific normalization (ImageNet vs TorchXRayVision [-1024, 1024])
- Conservative medically safe training-only augmentations (never applied to val/test/inference)
"""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageOps, ImageStat

NormalizationMode = Literal["imagenet", "xrv"]
SUPPORTED_RESOLUTIONS = (224, 384, 512)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

MIN_DIMENSION_PX = 64
MAX_DIMENSION_PX = 10_000
MIN_INTENSITY_STD = 2.0


@dataclass(frozen=True)
class PreprocessConfig:
    """Configuration controlling deterministic CXR preprocessing."""

    resolution: int = 224
    normalization: NormalizationMode = "imagenet"
    preserve_aspect_ratio: bool = True
    pad_value: int = 0
    # Optional edge suppression (default 0.0): never crop blindly into lung apices or costophrenic angles.
    mask_border_fraction: float = 0.0

    def __post_init__(self) -> None:
        if self.resolution not in SUPPORTED_RESOLUTIONS:
            raise ValueError(
                f"Resolution {self.resolution} not in supported sizes {SUPPORTED_RESOLUTIONS}."
            )
        if not 0.0 <= self.mask_border_fraction <= 0.10:
            raise ValueError("mask_border_fraction must be between 0.0 and 0.10.")


@dataclass(frozen=True)
class PreprocessGeometry:
    """Exact coordinate mapping between original radiograph and padded square model input."""

    orig_width: int
    orig_height: int
    target_size: int
    scaled_width: int
    scaled_height: int
    pad_left: int
    pad_top: int

    @property
    def content_box(self) -> tuple[int, int, int, int]:
        """(left, top, right, bottom) pixel box of the non-padded radiograph inside target_size."""
        return (
            self.pad_left,
            self.pad_top,
            self.pad_left + self.scaled_width,
            self.pad_top + self.scaled_height,
        )


@dataclass(frozen=True)
class ImageQualityReport:
    """Basic quality & geometry checks for an inspected radiograph."""

    width: int
    height: int
    mode: str
    mean_intensity: float
    std_intensity: float
    aspect_ratio: float
    is_valid: bool
    rejection_reason: str | None = None


def _apply_dicom_window_and_photometric(ds) -> np.ndarray:
    """Convert a pydicom Dataset to an 8-bit grayscale array safely without PHI."""
    arr = ds.pixel_array.astype(np.float32)

    # Collapse rare multi-channel RGB DICOMs to luminance
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        arr = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    elif arr.ndim == 3:
        arr = arr[0]

    padding_val = getattr(ds, "PixelPaddingValue", None)
    valid_mask = arr != float(padding_val) if padding_val is not None else np.ones_like(arr, dtype=bool)

    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    arr = arr * slope + intercept

    # Apply VOI LUT / WindowCenter + WindowWidth when present
    wc = getattr(ds, "WindowCenter", None)
    ww = getattr(ds, "WindowWidth", None)
    window_applied = False
    if wc is not None and ww is not None:
        wc_val = float(wc[0] if hasattr(wc, "__len__") and not isinstance(wc, str) else wc)
        ww_val = float(ww[0] if hasattr(ww, "__len__") and not isinstance(ww, str) else ww)
        if ww_val > 0:
            low = wc_val - ww_val / 2.0
            high = wc_val + ww_val / 2.0
            arr = np.clip(arr, low, high)
            window_applied = True

    valid_pixels = arr[valid_mask] if np.any(valid_mask) else arr
    if not window_applied and valid_pixels.size > 0:
        # Robust percentile clipping mitigates extreme collimation/marker outliers
        p_low, p_high = np.percentile(valid_pixels, [0.5, 99.5])
        if p_high > p_low:
            arr = np.clip(arr, p_low, p_high)

    arr_min = float(np.min(arr[valid_mask])) if np.any(valid_mask) else float(np.min(arr))
    arr_max = float(np.max(arr[valid_mask])) if np.any(valid_mask) else float(np.max(arr))
    if arr_max > arr_min:
        arr = (arr - arr_min) / (arr_max - arr_min) * 255.0
    else:
        arr = np.zeros_like(arr, dtype=np.float32)

    photometric = str(getattr(ds, "PhotometricInterpretation", "")).strip().upper()
    if photometric == "MONOCHROME1":
        # MONOCHROME1 stores high density (bone) as low values (white background); invert to MONOCHROME2
        arr = 255.0 - arr

    if padding_val is not None:
        # Keep DICOM PixelPaddingValue masked to pure black after any photometric inversion
        arr = np.where(valid_mask, arr, 0.0)

    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


def load_radiograph_pil(
    source: Path | str | bytes,
    *,
    mask_border_fraction: float = 0.0,
) -> Image.Image:
    """Load PNG, JPEG, or DICOM research radiograph into a stripped grayscale-RGB PIL image.

    Strips EXIF / DICOM patient-identifying headers by copying pixel data into a fresh Image.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        suffix = path.suffix.lower()
        raw_bytes = path.read_bytes()
    else:
        suffix = ""
        raw_bytes = source

    is_dicom = suffix == ".dcm" or (len(raw_bytes) > 132 and raw_bytes[128:132] == b"DICM")
    if is_dicom:
        try:
            import pydicom
        except ImportError as exc:
            raise ImportError(
                "pydicom is required to decode DICOM radiographs. Install apps/api/requirements-dl-colab.txt."
            ) from exc
        ds = pydicom.dcmread(BytesIO(raw_bytes), force=True)
        gray_u8 = _apply_dicom_window_and_photometric(ds)
        clean = Image.fromarray(gray_u8, mode="L").convert("RGB")
    else:
        with Image.open(BytesIO(raw_bytes)) as img:
            img.load()
            transposed = ImageOps.exif_transpose(img)
            # Copy pixel matrix into a brand new Image to strip EXIF/PNG text metadata
            gray = transposed.convert("L")
            arr_u8 = np.asarray(gray, dtype=np.uint8).copy()
            clean = Image.fromarray(arr_u8, mode="L").convert("RGB")

    if mask_border_fraction > 0.0:
        arr = np.asarray(clean, dtype=np.uint8).copy()
        h, w = arr.shape[:2]
        dy = int(round(h * mask_border_fraction))
        dx = int(round(w * mask_border_fraction))
        if dy > 0:
            arr[:dy, :, :] = 0
            arr[h - dy :, :, :] = 0
        if dx > 0:
            arr[:, :dx, :] = 0
            arr[:, w - dx :, :] = 0
        clean = Image.fromarray(arr, mode="RGB")

    return clean


def inspect_image_quality(img: Image.Image) -> ImageQualityReport:
    """Check dimensions, aspect ratio, and blank/flat-image signal quality."""
    width, height = img.size
    gray = img.convert("L")
    stat = ImageStat.Stat(gray)
    mean_val = float(stat.mean[0])
    std_val = float(stat.stddev[0])
    ratio = round(max(width, height) / max(1, min(width, height)), 3)

    reason: str | None = None
    if width < MIN_DIMENSION_PX or height < MIN_DIMENSION_PX:
        reason = f"Image dimensions {width}x{height} below minimum {MIN_DIMENSION_PX}px."
    elif width > MAX_DIMENSION_PX or height > MAX_DIMENSION_PX:
        reason = f"Image dimensions {width}x{height} exceed maximum {MAX_DIMENSION_PX}px."
    elif std_val < MIN_INTENSITY_STD:
        reason = f"Near-uniform/blank radiograph detected (intensity std={std_val:.2f})."

    return ImageQualityReport(
        width=width,
        height=height,
        mode=img.mode,
        mean_intensity=round(mean_val, 2),
        std_intensity=round(std_val, 2),
        aspect_ratio=ratio,
        is_valid=reason is None,
        rejection_reason=reason,
    )


def resize_with_aspect_padding_and_geometry(
    img: Image.Image,
    target_size: int,
    pad_value: int = 0,
    preserve_aspect_ratio: bool = True,
) -> tuple[Image.Image, PreprocessGeometry]:
    """Deterministically resize to square (target_size, target_size) and record exact pad geometry."""
    orig_w, orig_h = img.size
    if not preserve_aspect_ratio:
        resized = img.resize((target_size, target_size), Image.Resampling.BILINEAR)
        geom = PreprocessGeometry(
            orig_width=orig_w,
            orig_height=orig_h,
            target_size=target_size,
            scaled_width=target_size,
            scaled_height=target_size,
            pad_left=0,
            pad_top=0,
        )
        return resized, geom

    scale = target_size / max(orig_w, orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (target_size, target_size), color=(pad_value, pad_value, pad_value))
    pad_left = (target_size - new_w) // 2
    pad_top = (target_size - new_h) // 2
    canvas.paste(resized, (pad_left, pad_top))

    geom = PreprocessGeometry(
        orig_width=orig_w,
        orig_height=orig_h,
        target_size=target_size,
        scaled_width=new_w,
        scaled_height=new_h,
        pad_left=pad_left,
        pad_top=pad_top,
    )
    return canvas, geom


def resize_with_aspect_padding(
    img: Image.Image,
    target_size: int,
    pad_value: int = 0,
    preserve_aspect_ratio: bool = True,
) -> Image.Image:
    """Backward-compatible helper returning only the padded PIL image."""
    resized, _ = resize_with_aspect_padding_and_geometry(
        img,
        target_size=target_size,
        pad_value=pad_value,
        preserve_aspect_ratio=preserve_aspect_ratio,
    )
    return resized


def normalize_array(
    img: Image.Image,
    mode: NormalizationMode = "imagenet",
) -> np.ndarray:
    """Convert preprocessed RGB PIL image into CHW float32 array matching model expectations."""
    arr_hwc = np.asarray(img, dtype=np.float32)

    if mode == "imagenet":
        scaled = arr_hwc / 255.0
        norm_hwc = (scaled - IMAGENET_MEAN) / IMAGENET_STD
        return np.transpose(norm_hwc, (2, 0, 1)).astype(np.float32)

    if mode == "xrv":
        gray = arr_hwc[:, :, 0]
        xrv_arr = (2.0 * (gray / 255.0) - 1.0) * 1024.0
        return xrv_arr[None, :, :].astype(np.float32)

    raise ValueError(f"Unsupported normalization mode: {mode}")


def preprocess_radiograph_with_geometry(
    source: Path | str | bytes,
    config: PreprocessConfig | None = None,
) -> tuple[np.ndarray, Image.Image, Image.Image, PreprocessGeometry]:
    """Deterministic preprocessing returning array, padded display image, clean original, and geometry."""
    cfg = config or PreprocessConfig()
    pil_clean = load_radiograph_pil(source, mask_border_fraction=cfg.mask_border_fraction)
    padded_rgb, geom = resize_with_aspect_padding_and_geometry(
        pil_clean,
        target_size=cfg.resolution,
        pad_value=cfg.pad_value,
        preserve_aspect_ratio=cfg.preserve_aspect_ratio,
    )
    tensor_np = normalize_array(padded_rgb, mode=cfg.normalization)
    return tensor_np, padded_rgb, pil_clean, geom


def preprocess_radiograph(
    source: Path | str | bytes,
    config: PreprocessConfig | None = None,
) -> tuple[np.ndarray, Image.Image]:
    """Deterministic preprocessing shared across validation, testing, and inference."""
    tensor_np, padded_rgb, _, _ = preprocess_radiograph_with_geometry(source, config=config)
    return tensor_np, padded_rgb


def build_conservative_train_augmentations(resolution: int):
    """Return conservative medically safe torchvision training transforms.

    Avoids horizontal/vertical flips (which corrupt laterality: dextrocardia,
    left-vs-right effusion, unilateral pneumothorax, and aortic arch anatomy).
    """
    import torchvision.transforms.v2 as T

    return T.Compose(
        [
            T.RandomAffine(
                degrees=7.0,
                translate=(0.04, 0.04),
                scale=(0.94, 1.06),
                fill=0,
            ),
            T.ColorJitter(brightness=0.10, contrast=0.12),
        ]
    )

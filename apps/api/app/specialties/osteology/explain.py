"""Grad-CAM and dependency-free superpixel LIME explainers for Osteology ResNet-18 models."""
from base64 import b64encode
from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
import torch
import torch.nn.functional as F

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class LimeOverlayResult:
    overlay_base64: str | None
    status: str  # "ok" | "unreliable" | "unavailable"
    local_r2: float | None
    score_range: float | None
    message: str


def _encode_rgb_png_data_url(rgb_u8: np.ndarray) -> str:
    buf = BytesIO()
    Image.fromarray(rgb_u8, mode="RGB").save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + b64encode(buf.getvalue()).decode("ascii")


def _compute_slic_segments(
    rgb_f32: np.ndarray,
    *,
    n_segments: int = 48,
    compactness: float = 0.16,
    n_iter: int = 6,
) -> np.ndarray:
    """Fast deterministic grayscale SLIC-like superpixel partitioning using OpenCV + NumPy."""
    gray = cv2.cvtColor(rgb_f32, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    smooth = cv2.GaussianBlur(gray, (3, 3), 0.8)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    step = max(8.0, float(np.sqrt((h * w) / max(4, n_segments))))
    nx = max(2, int(round(w / step)))
    ny = max(2, int(round(h / step)))
    xs = np.linspace(w / (2.0 * nx), max(0.0, w - 1.0 - w / (2.0 * nx)), nx)
    ys = np.linspace(h / (2.0 * ny), max(0.0, h - 1.0 - h / (2.0 * ny)), ny)

    centers: list[list[float]] = []
    for cy in ys:
        for cx in xs:
            iy, ix = int(round(cy)), int(round(cx))
            y0, y1 = max(0, iy - 1), min(h, iy + 2)
            x0, x1 = max(0, ix - 1), min(w, ix + 2)
            patch = grad[y0:y1, x0:x1]
            my, mx = np.unravel_index(int(np.argmin(patch)), patch.shape)
            sy, sx = y0 + int(my), x0 + int(mx)
            centers.append([float(sy), float(sx), float(smooth[sy, sx])])
    center_arr = np.asarray(centers, dtype=np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    labels = -np.ones((h, w), dtype=np.int32)
    dist_best = np.full((h, w), np.inf, dtype=np.float32)
    win = int(round(step * 1.4))
    inv_s2 = 1.0 / (step * step)
    inv_m2 = 1.0 / max(1e-6, compactness * compactness)

    for _ in range(n_iter):
        dist_best.fill(np.inf)
        for cid, (cy, cx, ci) in enumerate(center_arr):
            y0, y1 = max(0, int(cy) - win), min(h, int(cy) + win + 1)
            x0, x1 = max(0, int(cx) - win), min(w, int(cx) + win + 1)
            if y1 <= y0 or x1 <= x0:
                continue
            dy = yy[y0:y1, x0:x1] - cy
            dx = xx[y0:y1, x0:x1] - cx
            di = smooth[y0:y1, x0:x1] - ci
            d = (di * di) * inv_m2 + (dy * dy + dx * dx) * inv_s2
            sub_best = dist_best[y0:y1, x0:x1]
            better = d < sub_best
            sub_best[better] = d[better]
            labels[y0:y1, x0:x1][better] = cid

        valid = labels >= 0
        if not np.any(valid):
            break
        flat_l = labels[valid]
        counts = np.bincount(flat_l, minlength=len(center_arr)).astype(np.float32)
        nz = counts > 0
        if np.any(nz):
            center_arr[nz, 0] = np.bincount(flat_l, weights=yy[valid], minlength=len(center_arr))[nz] / counts[nz]
            center_arr[nz, 1] = np.bincount(flat_l, weights=xx[valid], minlength=len(center_arr))[nz] / counts[nz]
            center_arr[nz, 2] = np.bincount(flat_l, weights=smooth[valid], minlength=len(center_arr))[nz] / counts[nz]

    labels = np.where(labels < 0, 0, labels)
    unique = np.unique(labels)
    remap = np.zeros(int(unique.max()) + 1, dtype=np.int32)
    for new_id, old_id in enumerate(unique):
        remap[old_id] = new_id
    return remap[labels]


def _draw_segment_boundaries(
    rgb_f32: np.ndarray,
    mask: np.ndarray,
    segments: np.ndarray,
    color: tuple[float, float, float],
) -> np.ndarray:
    """Blend fill color on mask and outline segment edges (matching notebook styling)."""
    out = rgb_f32.copy()
    color_arr = np.asarray(color, dtype=np.float32)
    out[mask] = out[mask] * 0.67 + color_arr * 0.33

    masked_seg = np.where(mask, segments + 1, 0)
    edges = np.zeros_like(mask, dtype=bool)
    edges[:-1, :] |= masked_seg[:-1, :] != masked_seg[1:, :]
    edges[1:, :] |= masked_seg[:-1, :] != masked_seg[1:, :]
    edges[:, :-1] |= masked_seg[:, :-1] != masked_seg[:, 1:]
    edges[:, 1:] |= masked_seg[:, :-1] != masked_seg[:, 1:]
    edges &= mask
    out[edges] = color_arr
    return out


def compute_resnet_gradcam_overlay(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    rgb_f32: np.ndarray,
    *,
    num_classes: int,
    target_index: int,
    display_size: int = 224,
) -> tuple[str | None, bool]:
    """Compute layer4 Grad-CAM overlay using OpenCV INFERNO colormap matching the notebook."""
    captured: list[torch.Tensor] = []
    handle = model.layer4.register_forward_hook(lambda _mod, _args, out: captured.append(out))
    try:
        with torch.enable_grad():
            logits = model(input_tensor)
            if num_classes == 1:
                prob = logits.squeeze().sigmoid()
                score = prob if target_index == 1 else (1.0 - prob)
            else:
                score = logits.softmax(dim=1)[0, target_index]
            feature = captured[0]
            (grad,) = torch.autograd.grad(score, feature, retain_graph=False)
            weights = grad.mean(dim=(2, 3), keepdim=True)
            heat = (weights * feature).sum(dim=1, keepdim=True).relu()
            h, w = rgb_f32.shape[:2]
            heat = F.interpolate(heat, size=(h, w), mode="bilinear", align_corners=False)
            heat_np = heat.detach().squeeze().cpu().numpy()
    finally:
        handle.remove()

    max_val = float(heat_np.max())
    nonzero = bool(max_val > 1e-12)
    norm_heat = heat_np / max(max_val, 1e-12)

    heat_u8 = np.clip(norm_heat * 255.0, 0, 255).astype(np.uint8)
    cmap_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)
    cmap_rgb = cv2.cvtColor(cmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    alpha = (0.62 * norm_heat)[..., None]
    blended = np.clip(rgb_f32 * (1.0 - alpha) + cmap_rgb * alpha, 0.0, 1.0)
    blended_u8 = (blended * 255.0).astype(np.uint8)
    if blended_u8.shape[0] != display_size or blended_u8.shape[1] != display_size:
        blended_u8 = cv2.resize(blended_u8, (display_size, display_size), interpolation=cv2.INTER_LINEAR)
    return _encode_rgb_png_data_url(blended_u8), nonzero


def compute_superpixel_lime_overlay(
    model: torch.nn.Module,
    rgb_f32: np.ndarray,
    *,
    num_classes: int,
    target_index: int,
    device: torch.device,
    num_samples: int = 160,
    batch_size: int = 24,
    n_segments: int = 44,
    top_k: int = 8,
    seed: int = 41,
    display_size: int = 224,
) -> LimeOverlayResult:
    """Compute a local weighted-Ridge superpixel LIME overlay (green raises, pink lowers score)."""
    try:
        segments = _compute_slic_segments(rgb_f32, n_segments=n_segments)
        n_features = int(segments.max()) + 1
        if n_features < 4:
            return LimeOverlayResult(
                overlay_base64=None,
                status="unavailable",
                local_r2=None,
                score_range=None,
                message="Image lacks enough distinct regions for superpixel LIME.",
            )

        rng = np.random.default_rng(seed)
        # First row is always the unperturbed image.
        masks = rng.integers(0, 2, size=(num_samples, n_features), dtype=np.uint8)
        masks[0, :] = 1
        # Ensure decent variety of active subsets.
        for idx in range(1, min(num_samples, n_features + 1)):
            masks[idx, :] = 1
            masks[idx, idx - 1] = 0

        hide_color = np.full_like(rgb_f32, 0.35, dtype=np.float32)
        scores = np.empty(num_samples, dtype=np.float32)

        with torch.inference_mode():
            for start in range(0, num_samples, batch_size):
                stop = min(num_samples, start + batch_size)
                batch_imgs = np.empty((stop - start, *rgb_f32.shape), dtype=np.float32)
                for offset, sample_idx in enumerate(range(start, stop)):
                    active = masks[sample_idx][segments].astype(bool)
                    batch_imgs[offset] = np.where(active[..., None], rgb_f32, hide_color)
                norm = (batch_imgs - IMAGENET_MEAN) / IMAGENET_STD
                tensor = torch.from_numpy(norm).permute(0, 3, 1, 2).to(device)
                logits = model(tensor)
                if num_classes == 1:
                    pos = logits.flatten().sigmoid().cpu().numpy()
                    probs = np.column_stack((1.0 - pos, pos))
                else:
                    probs = logits.softmax(dim=1).cpu().numpy()
                scores[start:stop] = probs[:, target_index]

        score_range = float(scores.max() - scores.min())
        if score_range < 1e-4:
            return LimeOverlayResult(
                overlay_base64=None,
                status="unreliable",
                local_r2=0.0,
                score_range=round(score_range, 4),
                message="Perturbations did not meaningfully alter the model score.",
            )

        # Cosine distance kernel around the unperturbed sample (row 0).
        x_f = masks.astype(np.float32)
        ones = np.ones((1, n_features), dtype=np.float32)
        denom = np.linalg.norm(x_f, axis=1) * np.linalg.norm(ones, axis=1)
        cos_dist = np.where(denom > 0, 1.0 - (x_f @ ones.T).flatten() / np.maximum(denom, 1e-8), 1.0)
        kernel_width = 0.25
        weights = np.sqrt(np.exp(-(cos_dist**2) / (kernel_width**2)))

        # Fit Ridge surrogate with held-out R2 check on the last ~20%.
        split = max(n_features + 4, int(num_samples * 0.8))
        surrogate = Ridge(alpha=1.0, random_state=seed)
        if split < num_samples - 4:
            surrogate.fit(x_f[:split], scores[:split], sample_weight=weights[:split])
            val_pred = surrogate.predict(x_f[split:])
            local_r2 = float(r2_score(scores[split:], val_pred))
            # Refit on all samples for the final displayed superpixel weights.
            surrogate.fit(x_f, scores, sample_weight=weights)
        else:
            surrogate.fit(x_f, scores, sample_weight=weights)
            pred = surrogate.predict(x_f)
            local_r2 = float(r2_score(scores, pred, sample_weight=weights))

        coefs = surrogate.coef_
        top_indices = np.argsort(np.abs(coefs))[::-1][:top_k]
        pos_segs = [int(i) for i in top_indices if coefs[i] > 0]
        neg_segs = [int(i) for i in top_indices if coefs[i] < 0]

        overlay = rgb_f32.copy()
        if pos_segs:
            pos_mask = np.isin(segments, pos_segs)
            overlay = _draw_segment_boundaries(overlay, pos_mask, segments, (0.08, 0.98, 0.38))
        if neg_segs:
            neg_mask = np.isin(segments, neg_segs)
            overlay = _draw_segment_boundaries(overlay, neg_mask, segments, (1.0, 0.33, 0.62))

        overlay_u8 = np.clip(overlay * 255.0, 0, 255).astype(np.uint8)
        if overlay_u8.shape[0] != display_size or overlay_u8.shape[1] != display_size:
            overlay_u8 = cv2.resize(
                overlay_u8, (display_size, display_size), interpolation=cv2.INTER_LINEAR
            )

        is_reliable = local_r2 >= 0.25 and score_range >= 0.02
        message = (
            "Green superpixels raise the target score; pink superpixels lower it."
            if is_reliable
            else f"Low local surrogate fit (R²={local_r2:.2f}); interpret LIME regions cautiously."
        )
        return LimeOverlayResult(
            overlay_base64=_encode_rgb_png_data_url(overlay_u8),
            status="ok" if is_reliable else "unreliable",
            local_r2=round(local_r2, 3),
            score_range=round(score_range, 4),
            message=message,
        )
    except Exception as exc:
        return LimeOverlayResult(
            overlay_base64=None,
            status="unavailable",
            local_r2=None,
            score_range=None,
            message=f"LIME explanation unavailable: {exc}",
        )

"""Image-adaptive SLIC superpixel LIME explanation with blurred baseline and surrogate fit check."""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
import torch

from app.specialties.pulmonology.preprocessing import PreprocessGeometry

MIN_HELD_OUT_R2 = 0.30
MIN_SCORE_RANGE = 0.03
MIN_SCORE_WSTD = 0.005


@dataclass(frozen=True)
class LimeExplanationResult:
    """Output of local image LIME attribution, surrogate fit metrics, and reliability status."""

    overlay_pil: Image.Image | None
    is_reliable: bool
    fit_r2: float
    train_fit_r2: float
    score_range: float
    score_wstd: float
    n_segments: int
    n_train: int
    n_val: int
    n_positive_regions: int
    n_negative_regions: int
    unreliable_reason: str | None = None


def compute_grayscale_slic_segments(
    gray_crop_f32: np.ndarray,
    *,
    n_segments: int = 24,
    compactness: float = 0.14,
    n_iter: int = 8,
) -> np.ndarray:
    """Partition unpadded grayscale radiograph content into cohesive adaptive superpixels."""
    h, w = gray_crop_f32.shape
    if h < 4 or w < 4:
        return np.zeros((h, w), dtype=np.int32)

    smooth = cv2.GaussianBlur(gray_crop_f32.astype(np.float32), (3, 3), 0.8)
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
        center_arr[nz, 0] = (
            np.bincount(flat_l, weights=yy[valid], minlength=len(center_arr))[nz] / counts[nz]
        )
        center_arr[nz, 1] = (
            np.bincount(flat_l, weights=xx[valid], minlength=len(center_arr))[nz] / counts[nz]
        )
        center_arr[nz, 2] = (
            np.bincount(flat_l, weights=smooth[valid], minlength=len(center_arr))[nz] / counts[nz]
        )

    # Keep the largest connected component per SLIC cluster to avoid detached fragments
    cohesive = np.full((h, w), -1, dtype=np.int32)
    for cid in range(len(center_arr)):
        mask_u8 = (labels == cid).astype(np.uint8)
        n_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=4)
        if n_cc <= 1:
            continue
        largest_cc = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        cohesive[cc_map == largest_cc] = cid

    orphans = cohesive < 0
    if np.any(orphans) and np.any(~orphans):
        _, inds = distance_transform_edt(orphans, return_indices=True)
        cohesive[orphans] = cohesive[inds[0][orphans], inds[1][orphans]]
    else:
        cohesive.fill(0)

    _, reindexed = np.unique(cohesive, return_inverse=True)
    return reindexed.reshape(h, w).astype(np.int32)


def _render_lime_region_overlay(
    original_rgb: Image.Image,
    segments: np.ndarray,
    coefs: np.ndarray,
    *,
    max_positive: int = 3,
    max_negative: int = 3,
    rel_threshold: float = 0.25,
) -> tuple[Image.Image, int, int]:
    """Render top positive/negative outlined SLIC regions onto original grayscale coordinates."""
    disp = original_rgb.convert("RGB").copy()
    disp.thumbnail((768, 768), Image.Resampling.BILINEAR)
    disp_w, disp_h = disp.size
    canvas = np.asarray(disp, dtype=np.float32).copy()
    segs_disp = cv2.resize(
        segments.astype(np.int32),
        (disp_w, disp_h),
        interpolation=cv2.INTER_NEAREST,
    )

    max_abs = float(np.max(np.abs(coefs)))
    min_coef = max(1e-6, rel_threshold * max_abs)
    pos_ids = [int(i) for i in np.argsort(-coefs) if coefs[i] > min_coef][:max_positive]
    neg_ids = [int(i) for i in np.argsort(coefs) if -coefs[i] > min_coef][:max_negative]

    # Ensure at least the strongest influence region is shown when coefficients are nonzero
    if not pos_ids and not neg_ids and max_abs > 1e-6:
        top_idx = int(np.argmax(np.abs(coefs)))
        if coefs[top_idx] >= 0:
            pos_ids = [top_idx]
        else:
            neg_ids = [top_idx]

    # Dual high-contrast influence palette (green=raises score, rose-red=lowers score)
    pos_fill = np.array([22.0, 163.0, 74.0], dtype=np.float32)
    pos_edge = (74, 222, 128)
    neg_fill = np.array([225.0, 29.0, 72.0], dtype=np.float32)
    neg_edge = (251, 113, 133)

    contours_to_draw: list[tuple[list[np.ndarray], tuple[int, int, int]]] = []
    drawn_pos = 0
    drawn_neg = 0

    for ids, fill_rgb, edge_rgb, is_pos in (
        (pos_ids, pos_fill, pos_edge, True),
        (neg_ids, neg_fill, neg_edge, False),
    ):
        for sid in ids:
            raw_m = (segs_disp == sid).astype(np.float32)
            smooth_m = cv2.GaussianBlur(raw_m, (7, 7), 1.5) >= 0.5
            if not np.any(smooth_m):
                continue
            canvas[smooth_m] = 0.72 * canvas[smooth_m] + 0.28 * fill_rgb
            cnts, _ = cv2.findContours(
                smooth_m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            contours_to_draw.append((cnts, edge_rgb))
            if is_pos:
                drawn_pos += 1
            else:
                drawn_neg += 1

    out_u8 = np.clip(canvas, 0.0, 255.0).astype(np.uint8)
    for cnts, edge_rgb in contours_to_draw:
        cv2.drawContours(out_u8, cnts, -1, edge_rgb, thickness=2, lineType=cv2.LINE_AA)

    return Image.fromarray(out_u8, mode="RGB"), drawn_pos, drawn_neg


def explain_top_finding_lime(
    model: torch.nn.Module,
    image: torch.Tensor,
    padded_rgb: Image.Image,
    original_rgb: Image.Image,
    geometry: PreprocessGeometry,
    target_index: int,
    temperature: float,
    bias: float,
    *,
    n_segments: int = 24,
    n_perturbations: int = 128,
    min_heldout_r2: float = MIN_HELD_OUT_R2,
    min_score_range: float = MIN_SCORE_RANGE,
    min_score_wstd: float = MIN_SCORE_WSTD,
    seed: int = 42,
) -> LimeExplanationResult:
    """Fit adaptive SLIC LIME on calibrated score against blurred X-ray baseline with fit check."""
    left, top, right, bottom = geometry.content_box
    gray_crop = (
        np.asarray(padded_rgb.convert("L"), dtype=np.float32)[top:bottom, left:right] / 255.0
    )
    segments = compute_grayscale_slic_segments(
        gray_crop,
        n_segments=n_segments,
        compactness=0.14,
        n_iter=8,
    )
    num_regions = int(segments.max()) + 1

    # Blurred same-radiograph baseline inside true content box (border-replicated to avoid edge bleed)
    crop_chw = image[0, :, top:bottom, left:right].detach().cpu().numpy()
    sigma = max(14.0, min(gray_crop.shape) / 8.0)
    blur_hwc = cv2.GaussianBlur(
        np.transpose(crop_chw, (1, 2, 0)),
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_REPLICATE,
    )
    blur_tensor = (
        torch.from_numpy(np.transpose(blur_hwc, (2, 0, 1)))
        .unsqueeze(0)
        .to(device=image.device, dtype=image.dtype)
    )

    rng = np.random.default_rng(seed)
    probs_keep = np.linspace(0.40, 0.92, n_perturbations)[:, None]
    masks = (rng.random((n_perturbations, num_regions)) < probs_keep).astype(np.float32)
    masks[-1] = 1.0  # Keep full original radiograph in the training fold

    dist = 1.0 - masks.mean(axis=1)
    weights = np.exp(-np.square(dist) / (0.35**2))
    safe_temp = float(np.clip(temperature, 0.05, 10.0))

    responses_list: list[float] = []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            img_crop = image[:, :, top:bottom, left:right]
            for batch in np.array_split(masks, 16):
                vis = torch.from_numpy(batch[:, segments]).to(
                    device=image.device, dtype=image.dtype
                )[:, None, :, :]
                perturbed = image.expand(len(batch), -1, -1, -1).clone()
                perturbed[:, :, top:bottom, left:right] = vis * img_crop + (1.0 - vis) * blur_tensor
                logits = model(perturbed)[:, target_index]
                calibrated = torch.sigmoid(logits / safe_temp + bias)
                responses_list.extend(calibrated.detach().cpu().tolist())
    finally:
        if was_training:
            model.train()

    responses = np.asarray(responses_list, dtype=np.float32)
    if not np.all(np.isfinite(responses)):
        raise ValueError("LIME perturbations produced non-finite calibrated scores.")

    score_range = float(np.max(responses) - np.min(responses))
    w_mean = float(np.average(responses, weights=weights))
    score_wstd = float(np.sqrt(np.average(np.square(responses - w_mean), weights=weights)))

    # Strided 3:1 train / held-out split spanning all perturbation sparsity levels evenly
    val_idx = np.arange(2, n_perturbations - 4, 4)
    train_idx = np.setdiff1d(np.arange(n_perturbations), val_idx)

    if score_range < min_score_range or score_wstd < min_score_wstd:
        return LimeExplanationResult(
            overlay_pil=None,
            is_reliable=False,
            fit_r2=0.0,
            train_fit_r2=0.0,
            score_range=score_range,
            score_wstd=score_wstd,
            n_segments=num_regions,
            n_train=int(len(train_idx)),
            n_val=int(len(val_idx)),
            n_positive_regions=0,
            n_negative_regions=0,
            unreliable_reason="Score barely changed across masked perturbations.",
        )

    surrogate = RidgeCV(alphas=np.array([1.0, 3.0, 8.0, 20.0, 50.0])).fit(
        masks[train_idx],
        responses[train_idx],
        sample_weight=weights[train_idx],
    )
    train_r2 = float(
        r2_score(
            responses[train_idx],
            surrogate.predict(masks[train_idx]),
            sample_weight=weights[train_idx],
        )
    )
    val_r2 = float(
        r2_score(
            responses[val_idx],
            surrogate.predict(masks[val_idx]),
            sample_weight=weights[val_idx],
        )
    )

    if not np.isfinite(val_r2) or val_r2 < min_heldout_r2:
        return LimeExplanationResult(
            overlay_pil=None,
            is_reliable=False,
            fit_r2=val_r2 if np.isfinite(val_r2) else 0.0,
            train_fit_r2=train_r2 if np.isfinite(train_r2) else 0.0,
            score_range=score_range,
            score_wstd=score_wstd,
            n_segments=num_regions,
            n_train=int(len(train_idx)),
            n_val=int(len(val_idx)),
            n_positive_regions=0,
            n_negative_regions=0,
            unreliable_reason=f"Poor held-out surrogate fit (R²={val_r2:.3f}).",
        )

    overlay_pil, n_pos, n_neg = _render_lime_region_overlay(
        original_rgb,
        segments,
        surrogate.coef_,
    )
    if n_pos + n_neg == 0:
        return LimeExplanationResult(
            overlay_pil=None,
            is_reliable=False,
            fit_r2=val_r2,
            train_fit_r2=train_r2,
            score_range=score_range,
            score_wstd=score_wstd,
            n_segments=num_regions,
            n_train=int(len(train_idx)),
            n_val=int(len(val_idx)),
            n_positive_regions=0,
            n_negative_regions=0,
            unreliable_reason="No salient superpixel regions exceeded selection threshold.",
        )

    return LimeExplanationResult(
        overlay_pil=overlay_pil,
        is_reliable=True,
        fit_r2=val_r2,
        train_fit_r2=train_r2,
        score_range=score_range,
        score_wstd=score_wstd,
        n_segments=num_regions,
        n_train=int(len(train_idx)),
        n_val=int(len(val_idx)),
        n_positive_regions=n_pos,
        n_negative_regions=n_neg,
        unreliable_reason=None,
    )

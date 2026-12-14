"""Reusable multi-label Grad-CAM utility for Pulmonology chest X-ray classifiers.

Generates independent per-finding Grad-CAM saliency maps, restores exact original
radiograph coordinates by cropping aspect-ratio padding via PreprocessGeometry, and
blends configurable-opacity overlays.

Important Clinical Notice:
Grad-CAM highlights image regions that influenced the neural network's output logit;
it does NOT prove anatomical causation or serve as verified lesion segmentation.
"""
from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from app.specialties.pulmonology.preprocessing import PreprocessGeometry


@dataclass
class GradCAMResult:
    """Output of Grad-CAM attribution for a single target finding."""

    label_id: str
    target_index: int
    logit: float
    probability: float
    cam_model_space: np.ndarray  # float32 (H_target, W_target) in [0, 1]
    cam_restored: np.ndarray  # float32 (orig_H, orig_W) in [0, 1] with padding removed
    overlay_pil: Image.Image
    anatomical_summary: str

    def to_png_bytes(self) -> bytes:
        buf = BytesIO()
        self.overlay_pil.save(buf, format="PNG")
        return buf.getvalue()


def restore_cam_to_original_space(
    cam_square: np.ndarray,
    geometry: PreprocessGeometry,
) -> np.ndarray:
    """Upsample CAM to padded target_size, crop away padding, and resize to original (H, W)."""
    if cam_square.ndim != 2:
        raise ValueError(f"Expected 2D CAM array, got shape {cam_square.shape}")
    if not np.all(np.isfinite(cam_square)):
        raise ValueError("Non-finite values encountered in Grad-CAM map.")

    t_size = geometry.target_size
    cam_padded = cv2.resize(
        cam_square.astype(np.float32),
        (t_size, t_size),
        interpolation=cv2.INTER_LINEAR,
    )
    left, top, right, bottom = geometry.content_box
    cam_cropped = cam_padded[top:bottom, left:right]
    if cam_cropped.size == 0:
        raise ValueError(f"Invalid PreprocessGeometry content_box: {geometry.content_box}")

    cam_restored = cv2.resize(
        cam_cropped,
        (geometry.orig_width, geometry.orig_height),
        interpolation=cv2.INTER_LINEAR,
    )
    cam_restored = np.clip(cam_restored, 0.0, 1.0).astype(np.float32)
    return cam_restored


def render_heatmap_overlay(
    original_rgb: Image.Image,
    cam_restored: np.ndarray,
    *,
    opacity: float = 0.40,
) -> Image.Image:
    """Blend a normalized [0, 1] CAM onto original_rgb at configurable opacity."""
    if not 0.0 <= opacity <= 1.0:
        raise ValueError("opacity must be between 0.0 and 1.0.")

    base_rgb = np.asarray(original_rgb.convert("RGB"), dtype=np.float32)
    expected_hw = (base_rgb.shape[0], base_rgb.shape[1])
    if cam_restored.shape != expected_hw:
        raise ValueError(
            f"CAM restored shape {cam_restored.shape} does not match image shape {expected_hw}."
        )

    cam_u8 = np.clip(cam_restored * 255.0, 0.0, 255.0).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    blended = (1.0 - opacity) * base_rgb + opacity * heatmap_rgb
    return Image.fromarray(np.clip(blended, 0.0, 255.0).astype(np.uint8), mode="RGB")


def summarize_coarse_regions(cam_restored: np.ndarray) -> str:
    """Describe coarse radiographic zones of peak CAM activation (saliency only, not diagnosis)."""
    h, w = cam_restored.shape
    if h == 0 or w == 0 or float(np.max(cam_restored)) <= 1e-6:
        return "Diffuse/low model activation; no concentrated focal saliency peak observed."

    cy, cx = np.unravel_index(int(np.argmax(cam_restored)), cam_restored.shape)
    vert = "upper" if cy < h / 3 else ("middle" if cy < (2 * h) / 3 else "lower")
    # Standard frontal CXR display convention: image-left corresponds to patient's anatomical right
    horiz = "right" if cx < w / 2 else "left"
    return (
        f"Peak model attention lies in the {vert} {horiz} lung field "
        f"(model saliency only — not confirmed anatomical localization)."
    )


class MultiLabelGradCAM:
    """Compute independent per-finding Grad-CAM maps on CPU or GPU.

    Expects a model exposing:
      - extract_spatial_features(x) -> spatial feature tensor (B, C, Hf, Wf)
      - classify_from_spatial_features(feat) -> logits (B, num_classes)
    OR falls back to hooking an arbitrary convolutional target_layer directly.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = target_layer
        self._supports_explicit_spatial = hasattr(model, "extract_spatial_features") and hasattr(
            model, "classify_from_spatial_features"
        )
        if not self._supports_explicit_spatial and self.target_layer is None:
            raise ValueError(
                "Provide target_layer or a model implementing extract_spatial_features / "
                "classify_from_spatial_features."
            )

    def generate(
        self,
        input_tensor: torch.Tensor,
        original_rgb: Image.Image,
        geometry: PreprocessGeometry,
        *,
        label_ids: list[str],
        target_indices: list[int],
        opacity: float = 0.40,
        probabilities: np.ndarray | None = None,
    ) -> list[GradCAMResult]:
        """Compute independent Grad-CAM heatmaps for one or more co-occurring findings."""
        if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
            raise ValueError(
                f"MultiLabelGradCAM expects single-sample 4D tensor (1, C, H, W), got {input_tensor.shape}"
            )

        was_training = self.model.training
        self.model.eval()
        device = next(self.model.parameters()).device
        x = input_tensor.to(device)

        results: list[GradCAMResult] = []
        try:
            with torch.enable_grad():
                if self._supports_explicit_spatial:
                    spatial_feat = self.model.extract_spatial_features(x)
                    logits = self.model.classify_from_spatial_features(spatial_feat)
                    results = self._compute_from_graph(
                        spatial_feat,
                        logits,
                        original_rgb,
                        geometry,
                        label_ids=label_ids,
                        target_indices=target_indices,
                        opacity=opacity,
                        probabilities=probabilities,
                    )
                else:
                    captured: dict[str, torch.Tensor] = {}

                    def _fwd_hook(_mod, _inp, out):
                        captured["act"] = out

                    handle = self.target_layer.register_forward_hook(_fwd_hook)  # type: ignore[union-attr]
                    try:
                        logits = self.model(x)
                    finally:
                        handle.remove()

                    spatial_feat = captured["act"]
                    results = self._compute_from_graph(
                        spatial_feat,
                        logits,
                        original_rgb,
                        geometry,
                        label_ids=label_ids,
                        target_indices=target_indices,
                        opacity=opacity,
                        probabilities=probabilities,
                    )
        finally:
            self.model.zero_grad(set_to_none=True)
            if was_training:
                self.model.train()

        return results

    def _compute_from_graph(
        self,
        spatial_feat: torch.Tensor,
        logits: torch.Tensor,
        original_rgb: Image.Image,
        geometry: PreprocessGeometry,
        *,
        label_ids: list[str],
        target_indices: list[int],
        opacity: float,
        probabilities: np.ndarray | None,
    ) -> list[GradCAMResult]:
        results: list[GradCAMResult] = []
        total_targets = len(target_indices)
        probs_tensor = torch.sigmoid(logits.detach())[0]

        for pos, target_idx in enumerate(target_indices):
            target_logit = logits[0, target_idx]
            grads = torch.autograd.grad(
                outputs=target_logit,
                inputs=spatial_feat,
                retain_graph=(pos < total_targets - 1),
                allow_unused=False,
            )[0]

            # Global-average pool gradients across spatial dimensions -> channel weights
            weights = grads.mean(dim=(2, 3), keepdim=True)
            cam = (weights * spatial_feat.detach()).sum(dim=1, keepdim=True)
            cam = F.relu(cam)[0, 0].detach().cpu().numpy().astype(np.float32)

            max_val = float(np.max(cam))
            if max_val > 1e-8:
                cam = cam / max_val
            else:
                cam = np.zeros_like(cam, dtype=np.float32)

            cam_model_space = cv2.resize(
                cam,
                (geometry.target_size, geometry.target_size),
                interpolation=cv2.INTER_LINEAR,
            )
            cam_model_space = np.clip(cam_model_space, 0.0, 1.0).astype(np.float32)
            cam_restored = restore_cam_to_original_space(cam, geometry)
            overlay_pil = render_heatmap_overlay(original_rgb, cam_restored, opacity=opacity)
            prob_val = (
                float(probabilities[target_idx])
                if probabilities is not None
                else float(probs_tensor[target_idx].item())
            )

            results.append(
                GradCAMResult(
                    label_id=label_ids[target_idx],
                    target_index=target_idx,
                    logit=float(target_logit.detach().item()),
                    probability=prob_val,
                    cam_model_space=cam_model_space,
                    cam_restored=cam_restored,
                    overlay_pil=overlay_pil,
                    anatomical_summary=summarize_coarse_regions(cam_restored),
                )
            )
        return results

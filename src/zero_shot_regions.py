from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.filters import threshold_otsu
from transformers import AutoProcessor, CLIPModel


@dataclass
class RegionPrediction:
    prompt: str
    score: float
    bbox_xyxy: list[int] | None
    heatmap_path: str


class ZeroShotRegionLocalizer:
    def __init__(self, model_name: str, device: str | None = None) -> None:
        if device is None or device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.model_name = model_name
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @staticmethod
    def _extract_feature_tensor(output: Any) -> torch.Tensor:
        if isinstance(output, torch.Tensor):
            return output

        for attr in ("text_embeds", "image_embeds", "pooler_output", "last_hidden_state"):
            value = getattr(output, attr, None)
            if isinstance(value, torch.Tensor):
                if attr == "last_hidden_state":
                    return value[:, 0]
                return value

        if hasattr(output, "to_tuple"):
            for item in output.to_tuple():
                if isinstance(item, torch.Tensor):
                    return item[:, 0] if item.ndim == 3 else item

        raise TypeError(
            f"Could not extract a feature tensor from model output of type {type(output)!r}."
        )

    def load_image(self, image_path: str | Path) -> Image.Image:
        image = Image.open(image_path).convert("RGB")
        return image

    def encode_text(self, prompts: list[str]) -> torch.Tensor:
        inputs = self.processor(
            text=prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)
            text_features = self._extract_feature_tensor(text_features)
        return F.normalize(text_features, dim=-1)

    def encode_image_patches(
        self, image: Image.Image
    ) -> tuple[torch.Tensor, tuple[int, int], np.ndarray]:
        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)

        with torch.no_grad():
            vision_outputs = self.model.vision_model(
                pixel_values=pixel_values, output_hidden_states=False
            )

        hidden = vision_outputs.last_hidden_state[0]
        visual_projection = getattr(self.model, "visual_projection", None)
        if visual_projection is not None:
            hidden = visual_projection(hidden)
        patch_tokens = hidden[1:]
        patch_tokens = F.normalize(patch_tokens, dim=-1)

        image_size = self.model.config.vision_config.image_size
        patch_size = self.model.config.vision_config.patch_size
        grid_size = image_size // patch_size
        patch_grid = (grid_size, grid_size)

        np_image = np.array(image)
        return patch_tokens, patch_grid, np_image

    def prompt_heatmaps(
        self, image: Image.Image, prompts: list[str]
    ) -> tuple[np.ndarray, list[float], np.ndarray]:
        text_features = self.encode_text(prompts)
        patch_tokens, patch_grid, np_image = self.encode_image_patches(image)

        sim = patch_tokens @ text_features.T
        sim = sim.T.reshape(len(prompts), patch_grid[0], patch_grid[1])
        sim = sim.detach().cpu().numpy()

        heatmaps = []
        scores = []
        for idx in range(len(prompts)):
            prompt_map = sim[idx]
            prompt_map = (prompt_map - prompt_map.min()) / (
                prompt_map.max() - prompt_map.min() + 1e-8
            )
            upsampled = cv2.resize(
                prompt_map,
                (np_image.shape[1], np_image.shape[0]),
                interpolation=cv2.INTER_CUBIC,
            )
            heatmaps.append(upsampled)
            scores.append(float(prompt_map.max()))

        return np.stack(heatmaps), scores, np_image

    @staticmethod
    def heatmap_to_bbox(heatmap: np.ndarray) -> list[int] | None:
        heatmap_uint8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
        if np.all(heatmap_uint8 == heatmap_uint8.flat[0]):
            return None

        thresh = threshold_otsu(heatmap_uint8)
        binary = (heatmap_uint8 >= thresh).astype(np.uint8) * 255

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        if num_labels <= 1:
            return None

        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_idx = int(np.argmax(areas)) + 1
        x = int(stats[largest_idx, cv2.CC_STAT_LEFT])
        y = int(stats[largest_idx, cv2.CC_STAT_TOP])
        w = int(stats[largest_idx, cv2.CC_STAT_WIDTH])
        h = int(stats[largest_idx, cv2.CC_STAT_HEIGHT])
        return [x, y, x + w, y + h]

    @staticmethod
    def save_overlay(
        image: np.ndarray,
        heatmap: np.ndarray,
        bbox_xyxy: list[int] | None,
        title: str,
        output_path: str | Path,
    ) -> None:
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.imshow(image, cmap="gray")
        ax.imshow(heatmap, cmap="jet", alpha=0.35)
        if bbox_xyxy is not None:
            x1, y1, x2, y2 = bbox_xyxy
            rect = plt.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="lime", linewidth=2
            )
            ax.add_patch(rect)
        ax.set_title(title)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(output_path, dpi=160)
        plt.close(fig)

    def run(
        self,
        image_path: str | Path,
        prompts: list[str],
        output_dir: str | Path,
    ) -> list[RegionPrediction]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        image = self.load_image(image_path)
        heatmaps, scores, np_image = self.prompt_heatmaps(image, prompts)

        predictions: list[RegionPrediction] = []
        image_stem = Path(image_path).stem
        for idx, prompt in enumerate(prompts):
            bbox = self.heatmap_to_bbox(heatmaps[idx])
            safe_name = prompt.lower().replace(" ", "_")
            heatmap_path = output_dir / f"{image_stem}_{idx:02d}_{safe_name}.png"
            self.save_overlay(np_image, heatmaps[idx], bbox, prompt, heatmap_path)
            predictions.append(
                RegionPrediction(
                    prompt=prompt,
                    score=scores[idx],
                    bbox_xyxy=bbox,
                    heatmap_path=str(heatmap_path),
                )
            )
        return predictions


def save_predictions_json(
    image_path: str | Path,
    model_name: str,
    predictions: list[RegionPrediction],
    output_path: str | Path,
) -> None:
    import json

    payload: dict[str, Any] = {
        "image_path": str(image_path),
        "model_name": model_name,
        "predictions": [
            {
                "prompt": pred.prompt,
                "score": pred.score,
                "bbox_xyxy": pred.bbox_xyxy,
                "heatmap_path": pred.heatmap_path,
            }
            for pred in predictions
        ],
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

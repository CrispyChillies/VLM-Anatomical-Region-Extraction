from __future__ import annotations

import argparse
from pathlib import Path

from src.zero_shot_regions import ZeroShotRegionLocalizer, save_predictions_json


def load_prompts(prompt_file: str | Path) -> list[str]:
    with open(prompt_file, "r", encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-shot anatomical region grounding for chest X-rays."
    )
    parser.add_argument("--image", required=True, help="Path to the chest X-ray image.")
    parser.add_argument(
        "--prompts",
        default="prompts/anatomical_regions.txt",
        help="Text file containing one anatomical prompt per line.",
    )
    parser.add_argument(
        "--model",
        default="openai/clip-vit-base-patch32",
        help="Hugging Face model id for a CLIP-style model.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory where visualizations and JSON results will be written.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to run on. Use cpu to bypass CUDA issues during testing.",
    )
    args = parser.parse_args()

    prompts = load_prompts(args.prompts)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    localizer = ZeroShotRegionLocalizer(model_name=args.model, device=args.device)
    predictions = localizer.run(args.image, prompts, output_dir)

    json_path = output_dir / f"{Path(args.image).stem}_predictions.json"
    save_predictions_json(args.image, args.model, predictions, json_path)

    print(f"Using device: {localizer.device}")
    print(f"Saved results to: {json_path}")
    for pred in predictions:
        print(
            f"{pred.prompt}: score={pred.score:.4f}, "
            f"bbox={pred.bbox_xyxy}, heatmap={pred.heatmap_path}"
        )


if __name__ == "__main__":
    main()

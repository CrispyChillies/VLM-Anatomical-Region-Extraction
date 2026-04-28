# Zero-Shot Anatomical Region Testing for Chest X-rays

This workspace contains a minimal test harness for zero-shot anatomical region grounding on chest X-rays.

The setup is meant to help you test an alternative to CheXtrieve's explicit anatomical annotations:

1. Load a chest X-ray.
2. Compare the image against a fixed list of anatomical text prompts.
3. Produce one heatmap per prompt from patch-level similarity.
4. Threshold the heatmap and extract a bounding box.

## What this baseline does

This is not CheXtrieve's original region-annotation pipeline.

Instead, it uses a CLIP-style vision-language model and approximates region grounding by:

- extracting patch embeddings from the image encoder
- extracting one embedding for each anatomical text prompt
- computing per-patch similarity for each prompt
- converting similarity maps into heatmaps
- applying Otsu thresholding to get a binary mask
- extracting a bounding box from the largest connected component

This is a practical testing baseline when your dataset does not contain anatomical boxes.

## Recommended environment

Use Python 3.10 or 3.11.

Your current local Python is `3.13`, which is often problematic for `torch`, `torchvision`, and some medical VLM packages. If possible, create a separate environment:

```powershell
conda create -n vlm-cxr python=3.11 -y
conda activate vlm-cxr
```

## Install

```powershell
pip install -r requirements.txt
```

If you want GPU support, install a CUDA-compatible PyTorch build first from the official PyTorch instructions, then run:

```powershell
pip install -r requirements.txt --no-deps
```

## Folder layout

- `data/images/`: put one or more chest X-ray images here
- `outputs/`: generated visualizations and JSON results
- `prompts/anatomical_regions.txt`: 18 anatomical region prompts
- `src/zero_shot_regions.py`: reusable pipeline code
- `run_zero_shot_regions.py`: CLI entry point

## First test

Put a chest X-ray image into `data/images/`, then run:

```powershell
python run_zero_shot_regions.py --image data/images/example.png --model openai/clip-vit-base-patch32
```

This will generate:

- a JSON file with scores and bounding boxes
- overlay figures showing prompt heatmaps and boxes

Outputs are saved under `outputs/`.

## Swapping models

The default model is a generic CLIP baseline:

- `openai/clip-vit-base-patch32`

You can try a medical vision-language model if it is available in Hugging Face format and exposes:

- text embeddings
- patch-level image hidden states

Examples you may want to evaluate later:

- CXR-CLIP
- BioViL / BioViL-T
- CheXzero-compatible checkpoints

Not all medical checkpoints are drop-in compatible with this script. Some need custom loading code or a different processor. Start with the CLIP baseline to verify the pipeline, then adapt the model loader.

## Notes on methodology

- This baseline uses patch similarity, not true cross-attention.
- For retrieval support, the region boxes can be converted into graph nodes or used to crop local descriptors.
- If the boxes are noisy, try prompt engineering and post-processing before training a detector.

## Next step after verification

Once this runs on a few images, the logical next step is:

1. replace the default prompt list with your exact 18 anatomical regions
2. evaluate whether predicted boxes are anatomically plausible
3. store region boxes in a structured JSON file
4. build your knowledge graph or retrieval index from those pseudo-regions

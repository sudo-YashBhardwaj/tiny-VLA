# Tiny-VLA

A Visual Language Agent (VLA) for wheel loader operation guidance, fine-tuned from Qwen3-VL-2B-Instruct.

## Overview

Tiny-VLA analyzes construction/excavation scenes and provides actionable guidance for wheel loader operations, including target identification with bounding box coordinates and operational instructions.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Inference

```bash
python demo.py --adapter checkpoints/lora_adapter --image <path> --question "Where should I dig?"
```

### Training

```bash
python train.py --dataset data/processed/dataset.json --epochs 2
```

### Dataset Generation

```bash
python data_engine.py --videos data/videos.txt --output data/processed
```

The dataset generation pipeline uses **Florence-2-large-ft** for automated frame analysis (phrase grounding, captioning, and VQA). See `sample_dataset_vqa.json` for example dataset entries.

## Architecture

- **Base Model**: Qwen3-VL-2B-Instruct (2B parameters)
- **Fine-tuning**: LoRA (rank=16, alpha=32) with 4-bit NF4 quantization
- **Trainable Parameters**: ~17M (0.8% of total)
- **Dataset Format**: LLaVA-style conversations with bounding box coordinates `[x1, y1, x2, y2]`

## Training

**Hyperparameters:**
- Learning rate: 2e-4
- Batch size: 1 × 16 (gradient accumulation) = 16 effective
- Epochs: 2
- Max sequence length: 1024 tokens
- FP16 mixed precision, gradient checkpointing enabled

**Memory Requirements:**
- Training: ~10GB VRAM
- Inference: ~6GB VRAM

## Examples

### Example 1: Center Pile Detection (Far)

**Question:** "Where should I dig?"

**Response:** "Dig the dirt pile on the center, far at coordinates [618, 231, 1127, 479]. <ACTION_APPROACH>"

![Example 1](examples/frame_000071.jpg)

### Example 2: Left Pile Detection

**Question:** "Where should I dig?"

**Response:** "Dig the dirt pile on the left, ahead at coordinates [1, 177, 610, 719]. <ACTION_APPROACH>"

![Example 2](examples/frame_000091.jpg)

## Files

- `data_engine.py`: Dataset generation from videos
- `train.py`: Training script
- `demo.py`: Inference interface
- `model.py`: Model wrapper
- `sample_dataset_vqa.json`: Sample dataset format

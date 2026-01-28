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

## Performance

- Successfully detects target piles and provides bounding box coordinates with spatial context (left/center/right, ahead/far)
- Generates actionable guidance with action tags (e.g., `<ACTION_APPROACH>`)
- Operates efficiently with 4-bit quantization on consumer GPUs
- Trained on 848 samples with 2 epochs, demonstrating effective learning from limited data

## Limitations

- Model size (2B parameters) may limit complex reasoning compared to larger VLMs
- Performance depends on training data quality and diversity; may struggle with unseen scenarios
- Bounding box accuracy relies on Florence-2 detection quality during dataset generation
- Single-frame analysis without temporal context or multi-frame reasoning
- Technical constraints: Bucket state detection unreliability, no depth estimation
- Data limitations: Auto-labeled training data with geographic/weather bias (no winter/snow conditions)
- Inference latency may be insufficient for real-time closed-loop control


## Real-World Applications

- **Autonomous Excavation**: Integration with wheel loader control systems for semi-autonomous operation
- **Operator Assistance**: Real-time guidance overlay for human operators in construction sites
- **Training Simulators**: Educational tool for operator training and skill assessment
- **Safety Monitoring**: Detection and alerting for hazardous conditions or improper target selection
- **Fleet Management**: Coordinated multi-vehicle operations with shared scene understanding

## Future Improvements

- **Temporal Modeling**: Incorporate video sequences for motion prediction and trajectory planning
- **Multi-Modal Inputs**: Integrate LiDAR, depth sensors, and IMU data for enhanced spatial understanding
- **Reinforcement Learning**: Fine-tune with RL for optimal action sequences and safety constraints
- **Larger Dataset**: Expand training data across diverse environments, weather conditions, and material types
- **Model Scaling**: Evaluate larger base models (7B+) for improved reasoning capabilities
- **Active Learning**: Implement feedback loops from real-world deployments to continuously improve

## Robotics Integration

**ROS Integration:**
```python
# Publish bounding boxes and guidance as ROS topics
# Subscribe to camera feeds and control commands
```

**Control Pipeline:**
1. Camera feed, Tiny-VLA inference, Bounding box extraction
2. Coordinate transformation (image to world frame)
3. Path planning and trajectory generation
4. Actuator control via existing wheel loader APIs

**Safety Considerations:**
- Implement confidence thresholds for bounding box acceptance
- Add human-in-the-loop verification for critical operations
- Integrate obstacle detection and collision avoidance systems
- Monitor model uncertainty and fallback to manual control when needed

## Files

- `data_engine.py`: Dataset generation from videos
- `train.py`: Training script
- `demo.py`: Inference interface
- `model.py`: Model wrapper
- `sample_dataset_vqa.json`: Sample dataset format

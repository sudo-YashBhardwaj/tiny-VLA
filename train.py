"""
Training script for TinyVLA using Qwen3-VL-2B-Instruct.
"""

import os
import json
import torch
from torch.utils.data import Dataset
from transformers import (
    Qwen3VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import argparse


class VLADataset(Dataset):
    """Dataset for Qwen3-VL training."""
    
    def __init__(
        self,
        dataset_path: str,
        processor,
        max_length: int = 1024,
        system_prompt: str = "You are a wheel loader operator assistant. Analyze the scene and provide guidance for excavation operations."
    ):
        with open(dataset_path) as f:
            self.data = json.load(f)
        
        self.processor = processor
        self.max_length = max_length
        self.system_prompt = system_prompt
        
        print(f"Loaded {len(self.data)} samples")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        image_path = item["image"]
        conversations = item["conversations"]
        
        # Extract question and answer
        question = ""
        answer = ""
        for conv in conversations:
            if conv["from"] == "human":
                question = conv["value"]
            else:
                answer = conv["value"]
        
        # Format as Qwen3-VL conversation (use image path in messages)
        # Note: System prompt is included in user message text for Qwen3-VL
        # Assistant content must be a list, not a string
        user_text = f"{self.system_prompt}\n\n{question}" if self.system_prompt else question
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},  # Use path, not PIL object
                    {"type": "text", "text": user_text}
                ]
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": answer}]  # Must be list format
            }
        ]
        
        # Apply chat template with tokenization (Qwen3-VL way)
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt"
        )
        
        # Extract inputs (Qwen3-VL returns dict/ModelInput directly)
        # Handle both dict and ModelInput types
        if hasattr(inputs, 'input_ids'):
            input_ids = inputs.input_ids.squeeze(0) if inputs.input_ids.dim() > 1 else inputs.input_ids
            attention_mask = inputs.attention_mask.squeeze(0) if inputs.attention_mask.dim() > 1 else inputs.attention_mask
        else:
            input_ids = inputs["input_ids"].squeeze(0) if inputs["input_ids"].dim() > 1 else inputs["input_ids"]
            attention_mask = inputs["attention_mask"].squeeze(0) if inputs["attention_mask"].dim() > 1 else inputs["attention_mask"]
        
        # Get optional fields
        pixel_values = None
        image_grid_thw = None
        if hasattr(inputs, 'pixel_values') and inputs.pixel_values is not None:
            pixel_values = inputs.pixel_values.squeeze(0) if inputs.pixel_values.dim() > 1 else inputs.pixel_values
        elif "pixel_values" in inputs and inputs["pixel_values"] is not None:
            pixel_values = inputs["pixel_values"].squeeze(0) if inputs["pixel_values"].dim() > 1 else inputs["pixel_values"]
            
        if hasattr(inputs, 'image_grid_thw') and inputs.image_grid_thw is not None:
            image_grid_thw = inputs.image_grid_thw.squeeze(0) if inputs.image_grid_thw.dim() > 1 else inputs.image_grid_thw
        elif "image_grid_thw" in inputs and inputs["image_grid_thw"] is not None:
            image_grid_thw = inputs["image_grid_thw"].squeeze(0) if inputs["image_grid_thw"].dim() > 1 else inputs["image_grid_thw"]
        
        # Labels = input_ids with padding tokens masked
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        
        # Mask prompt tokens (only train on assistant response)
        try:
            assistant_ids = self.processor.tokenizer.encode("assistant", add_special_tokens=False)
            input_ids_list = input_ids.tolist()
            for i in range(len(input_ids_list) - len(assistant_ids), -1, -1):
                if input_ids_list[i:i+len(assistant_ids)] == assistant_ids:
                    labels[:i+len(assistant_ids)] = -100
                    break
        except:
            pass
        
        result = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        
        if pixel_values is not None:
            result["pixel_values"] = pixel_values
        if image_grid_thw is not None:
            result["image_grid_thw"] = image_grid_thw
        
        return result


def collate_fn(batch):
    """Collate function for DataLoader."""
    result = {}
    result["input_ids"] = torch.stack([x["input_ids"] for x in batch])
    result["attention_mask"] = torch.stack([x["attention_mask"] for x in batch])
    result["labels"] = torch.stack([x["labels"] for x in batch])
    
    if "pixel_values" in batch[0] and batch[0]["pixel_values"] is not None:
        result["pixel_values"] = torch.stack([x["pixel_values"] for x in batch])
    
    if "image_grid_thw" in batch[0] and batch[0]["image_grid_thw"] is not None:
        result["image_grid_thw"] = torch.stack([x["image_grid_thw"] for x in batch])
    
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/processed/dataset.json")
    parser.add_argument("--output", default="checkpoints")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--use-4bit", action="store_true", default=True)
    parser.add_argument("--no-4bit", dest="use_4bit", action="store_false")
    args = parser.parse_args()
    
    print("="*60)
    print("TinyVLA Training with Qwen3-VL-2B")
    print("="*60)
    
    # Check dataset
    if not os.path.exists(args.dataset):
        print(f"Error: Dataset not found at {args.dataset}")
        return
    
    # Load model
    print(f"\nLoading model: {args.model}")
    
    if args.use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
    else:
        quantization_config = None
    
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        quantization_config=quantization_config,
        device_map="auto",
        dtype="auto" if quantization_config is None else torch.float16,
        trust_remote_code=True
    )
    
    processor = AutoProcessor.from_pretrained(
        args.model,
        trust_remote_code=True
    )
    
    # Prepare for training
    if args.use_4bit:
        model = prepare_model_for_kbit_training(model)
    
    # Apply LoRA
    print("\nApplying LoRA...")
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Create dataset
    print(f"\nLoading dataset: {args.dataset}")
    dataset = VLADataset(
        args.dataset,
        processor,
        max_length=args.max_length
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        fp16=True,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        remove_unused_columns=False,
        report_to="none",
        dataloader_pin_memory=False,
        gradient_checkpointing=True,
    )
    
    effective_batch = args.batch_size * args.grad_accum
    print(f"\nTraining config:")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size} x {args.grad_accum} = {effective_batch}")
    print(f"  Learning rate: {args.lr}")
    print(f"  LoRA rank: {args.lora_r}")
    print(f"  Max length: {args.max_length}")
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collate_fn
    )
    
    # Train
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60 + "\n")
    
    checkpoint_dir = os.path.join(args.output, "checkpoint-100")
    if os.path.exists(checkpoint_dir):
        print(f"Resuming from checkpoint: {checkpoint_dir}\n")
        trainer.train(resume_from_checkpoint=checkpoint_dir)
    else:
        trainer.train()
    
    # Save
    print("\nSaving model...")
    os.makedirs(args.output, exist_ok=True)
    model.save_pretrained(os.path.join(args.output, "lora_adapter"))
    processor.save_pretrained(os.path.join(args.output, "processor"))
    
    print(f"\n✓ Training complete!")
    print(f"  Adapter: {args.output}/lora_adapter")
    print(f"  Processor: {args.output}/processor")


if __name__ == "__main__":
    main()

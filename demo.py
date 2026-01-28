"""
Inference script for TinyVLA.
"""

import os
import torch
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel
import argparse


def load_model(
    base_model: str = "Qwen/Qwen3-VL-2B-Instruct",
    adapter_path: str = None,
    use_4bit: bool = True
):
    """Load model with optional LoRA adapter."""
    
    print(f"Loading base model: {base_model}")
    
    if use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
    else:
        quantization_config = None
    
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        base_model,
        quantization_config=quantization_config,
        device_map="auto",
        dtype="auto" if quantization_config is None else torch.float16,
        trust_remote_code=True
    )
    
    # Load LoRA adapter if provided
    if adapter_path and os.path.exists(adapter_path):
        print(f"Loading LoRA adapter: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)
    
    # Load processor
    processor_path = os.path.join(os.path.dirname(adapter_path), "processor") if adapter_path else base_model
    if os.path.exists(processor_path):
        processor = AutoProcessor.from_pretrained(processor_path, trust_remote_code=True)
    else:
        processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)
    
    model.eval()
    return model, processor


def predict(
    model,
    processor,
    image_path: str,
    question: str,
    system_prompt: str = "You are a wheel loader operator assistant. Analyze the scene and provide guidance for excavation operations.",
    max_new_tokens: int = 256,
    temperature: float = 0.7
) -> str:
    """
    Generate response for an image + question.
    """
    # Format message with system prompt
    user_text = f"{system_prompt}\n\n{question}" if system_prompt else question
    
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": user_text}
            ]
        }
    ]
    
    # Apply chat template
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )
    inputs = inputs.to(model.device)
    
    # Generate
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0
        )
    
    # Decode generated tokens
    generated_ids_trimmed = [
        out_ids[len(in_ids):] 
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    response = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]
    
    return response


def interactive_mode(model, processor):
    """Interactive demo."""
    print("\n" + "="*60)
    print("TinyVLA Interactive Demo")
    print("="*60)
    print("Commands:")
    print("  load <image_path>  - Load an image")
    print("  ask <question>     - Ask about the image")
    print("  quit               - Exit")
    print("="*60 + "\n")
    
    current_image = None
    
    while True:
        try:
            user_input = input(">>> ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        
        if not user_input:
            continue
        
        if user_input.lower() == "quit":
            break
        
        if user_input.lower().startswith("load "):
            path = user_input[5:].strip()
            if os.path.exists(path):
                current_image = path
                print(f"✓ Loaded: {path}")
            else:
                print(f"✗ File not found: {path}")
        
        elif user_input.lower().startswith("ask "):
            if current_image is None:
                print("✗ Load an image first: load <path>")
                continue
            
            question = user_input[4:].strip()
            print("Thinking...")
            
            response = predict(model, processor, current_image, question)
            print(f"\n{response}\n")
        
        else:
            # Treat as question if image loaded
            if current_image:
                print("Thinking...")
                response = predict(model, processor, current_image, user_input)
                print(f"\n{response}\n")
            else:
                print("✗ Load an image first: load <path>")


def batch_inference(model, processor, image_dir: str, question: str, output_file: str = None):
    """Run inference on all images in a directory."""
    from glob import glob
    
    paths = glob(os.path.join(image_dir, "*.jpg")) + glob(os.path.join(image_dir, "*.png"))
    
    if not paths:
        print(f"No images found in {image_dir}")
        return
    
    print(f"Processing {len(paths)} images...")
    
    results = []
    for i, path in enumerate(paths):
        print(f"[{i+1}/{len(paths)}] {os.path.basename(path)}")
        
        response = predict(model, processor, path, question)
        results.append({
            "image": path,
            "question": question,
            "response": response
        })
        print(f"  → {response[:80]}...")
    
    if output_file:
        import json
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved to {output_file}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="TinyVLA Demo")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--adapter", default="checkpoints/lora_adapter", help="LoRA adapter path")
    parser.add_argument("--image", help="Single image to process")
    parser.add_argument("--image-dir", help="Directory of images")
    parser.add_argument("--question", default="Where should I dig next?")
    parser.add_argument("--output", help="Output file for batch results")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--no-adapter", action="store_true", help="Don't load adapter (use base model)")
    args = parser.parse_args()
    
    # Load model
    adapter = None if args.no_adapter else args.adapter
    if adapter and not os.path.exists(adapter):
        print(f"Adapter not found at {adapter}, using base model")
        adapter = None
    
    model, processor = load_model(args.model, adapter)
    print("Model loaded!\n")
    
    if args.interactive:
        interactive_mode(model, processor)
    elif args.image:
        if not os.path.exists(args.image):
            print(f"Image not found: {args.image}")
            return
        
        print(f"Image: {args.image}")
        print(f"Question: {args.question}")
        print("-" * 40)
        
        response = predict(model, processor, args.image, args.question)
        print(f"Response:\n{response}")
    elif args.image_dir:
        batch_inference(model, processor, args.image_dir, args.question, args.output)
    else:
        interactive_mode(model, processor)


if __name__ == "__main__":
    main()

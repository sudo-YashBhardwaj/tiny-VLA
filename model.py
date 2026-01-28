"""
TinyVLA Model using Qwen3-VL-2B-Instruct.
"""

import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from typing import Optional


class TinyVLA:
    """Visual Language Agent for wheel loader operation guidance."""
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-VL-2B-Instruct",
        use_4bit: bool = True,
        device_map: str = "auto"
    ):
        print(f"Loading {model_name}...")
        
        # Quantization config
        if use_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
        else:
            quantization_config = None
        
        # Load model
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map=device_map,
            dtype="auto" if quantization_config is None else torch.float16,
            trust_remote_code=True
        )
        
        # Load processor (handles both image and text)
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        
        print(f"Model loaded! VRAM: ~{torch.cuda.memory_allocated()/1e9:.1f}GB")
    
    def prepare_inputs(
        self,
        image_path: str,
        question: str,
        system_prompt: str = "You are a wheel loader operator assistant. Analyze the scene and provide guidance for excavation operations."
    ):
        """
        Prepare inputs for the model.
        
        Args:
            image_path: Path to image file
            question: User question
            system_prompt: System instruction
        
        Returns:
            Processed inputs ready for model
        """
        # Format user message with system prompt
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
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        
        return inputs.to(self.model.device)
    
    def generate(
        self,
        image_path: str,
        question: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        do_sample: bool = True
    ) -> str:
        """
        Generate response for image + question.
        
        Args:
            image_path: Path to image
            question: Question about the image
            max_new_tokens: Max tokens to generate
            temperature: Sampling temperature
        
        Returns:
            Generated text response
        """
        inputs = self.prepare_inputs(image_path, question)
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=do_sample
            )
        
        # Decode generated tokens
        generated_ids_trimmed = [
            out_ids[len(in_ids):] 
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        response = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]
        
        return response


def load_for_training(
    model_name: str = "Qwen/Qwen3-VL-2B-Instruct",
    use_4bit: bool = True
):
    """
    Load model and processor for training.
    Returns separate objects for more control.
    """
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
        model_name,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    
    processor = AutoProcessor.from_pretrained(
        model_name,
        trust_remote_code=True
    )
    
    return model, processor


if __name__ == "__main__":
    vla = TinyVLA()
    print("Model loaded successfully!")

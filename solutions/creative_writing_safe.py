#!/usr/bin/env python3
"""
Safe Creative Writing AI Solution - CPU only with minimal memory usage
"""

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
torch.set_num_threads(1)  # Limit CPU threads

from transformers import pipeline
import warnings
warnings.filterwarnings("ignore")

def main():
    print("=" * 60)
    print("✍️ CREATIVE WRITING AI DEMO")
    print("=" * 60)
    
    try:
        print("✍️ Loading creative writing model: gpt2 (small)")
        
        # Use pipeline with explicit CPU device
        generator = pipeline(
            "text-generation",
            model="gpt2",
            device=-1,  # Force CPU
            torch_dtype=torch.float32
        )
        
        print("✅ Creative Writing AI ready!")
        
        print("\n📚 Story Generation Demo:")
        print("-" * 40)
        
        prompt = "Once upon a time in a digital realm,"
        print(f"📝 Prompt: {prompt}")
        
        result = generator(
            prompt,
            max_new_tokens=50,
            temperature=0.8,
            do_sample=True,
            pad_token_id=generator.tokenizer.eos_token_id
        )
        
        print(f"📖 Generated Story:\n{result[0]['generated_text']}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Try: pip install torch==2.0.1 transformers==4.30.0")

if __name__ == "__main__":
    main()

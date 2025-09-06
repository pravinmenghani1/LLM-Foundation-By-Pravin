#!/usr/bin/env python3
"""
Minimal Creative Writing AI Solution
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import warnings
warnings.filterwarnings("ignore")

class CreativeWritingAI:
    def __init__(self):
        print("✍️ Loading creative writing model: distilgpt2")
        
        self.tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")
        self.model = GPT2LMHeadModel.from_pretrained("distilgpt2")
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        print("✅ Creative Writing AI ready!")
    
    def generate_story(self, prompt, max_length=100):
        inputs = self.tokenizer.encode(prompt, return_tensors="pt")
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_length=inputs.shape[1] + max_length,
                temperature=0.8,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        story = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return {"story": story, "prompt": prompt}

def main():
    print("=" * 60)
    print("✍️ CREATIVE WRITING AI DEMO")
    print("=" * 60)
    
    ai = CreativeWritingAI()
    
    print("\n📚 Story Generation Demo:")
    print("-" * 40)
    
    prompt = "Once upon a time in a digital realm,"
    print(f"📝 Prompt: {prompt}")
    
    result = ai.generate_story(prompt)
    print(f"📖 Generated Story:\n{result['story']}")

if __name__ == "__main__":
    main()

import torch
from transformers import LlamaForCausalLM, LlamaTokenizer
import sys
sys.path.append('../configs')

print("Loading checkpoint-1000...")
model = LlamaForCausalLM.from_pretrained("../checkpoints/phase1_single_gpu/checkpoint-1000")
tokenizer = LlamaTokenizer.from_pretrained("huggyllama/llama-7b")
tokenizer.pad_token = tokenizer.eos_token

model.eval()
model.to("cuda")

print("Model loaded! Let's test inference...\n")

# Test prompts
prompts = [
    "The capital of France is",
    "Machine learning is",
    "In mathematics, the derivative of",
    "Python is a programming language that"
]

for prompt in prompts:
    print(f"Prompt: {prompt}")
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=50,
            num_beams=1,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
    
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Generated: {generated}\n")
    print("-" * 80)

from transformers import AutoTokenizer, AutoModelForCausalLM, Qwen2VLForConditionalGeneration
import torch

# Load both models
print("Loading models...")

# Fine-tuned model (Qwen2-VL based)
model_id_finetuned = "parani01/phyen"
tokenizer_ft = AutoTokenizer.from_pretrained(model_id_finetuned, trust_remote_code=True)
model_ft = Qwen2VLForConditionalGeneration.from_pretrained(model_id_finetuned, device_map="auto", trust_remote_code=True)

# Base model - try Qwen2-7B instead
model_id_base = "Qwen/Qwen2-7B"
tokenizer_base = AutoTokenizer.from_pretrained(model_id_base, trust_remote_code=True)
model_base = AutoModelForCausalLM.from_pretrained(model_id_base, device_map="auto", trust_remote_code=True)

print("Models loaded!\n")

# Test questions
simple_questions = [
    "What is the first law of thermodynamics?",
    "Define thermal conductivity.",
    "What happens to gas pressure when temperature increases at constant volume?",
    "Explain what entropy means in simple terms.",
    "What is the difference between heat and temperature?"
]

complex_questions = [
    "A Carnot engine operates between two reservoirs at 500K and 300K. Calculate its maximum efficiency and explain why real engines cannot achieve this efficiency.",
    "Derive the relationship between enthalpy and internal energy for an ideal gas undergoing an isobaric process.",
    "Explain how the second law of thermodynamics relates to the concept of irreversibility in natural processes, with examples from heat transfer.",
    "A 2kg block of copper at 100°C is placed in 5kg of water at 20°C. Calculate the final equilibrium temperature and discuss the entropy change of the system.",
    "Describe the thermodynamic cycle of a refrigerator and explain why it requires work input to transfer heat from cold to hot reservoirs."
]

# Generation parameters
max_tokens = 512

def generate_response(model, tokenizer, prompt, max_tokens):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Run inference and compare
print("="*100)
print("SIMPLE QUESTIONS COMPARISON")
print("="*100)

for i, question in enumerate(simple_questions, 1):
    print(f"\n{'='*100}")
    print(f"QUESTION {i}: {question}")
    print(f"{'='*100}")
    
    print("\n--- FINE-TUNED MODEL (Phyen) ---")
    response_ft = generate_response(model_ft, tokenizer_ft, question, max_tokens)
    print(response_ft)
    
    print("\n--- BASE MODEL (Qwen2-7B) ---")
    response_base = generate_response(model_base, tokenizer_base, question, max_tokens)
    print(response_base)
    print("\n")

print("\n\n")
print("="*100)
print("COMPLEX QUESTIONS COMPARISON")
print("="*100)

for i, question in enumerate(complex_questions, 1):
    print(f"\n{'='*100}")
    print(f"QUESTION {i}: {question}")
    print(f"{'='*100}")
    
    print("\n--- FINE-TUNED MODEL (Phyen) ---")
    response_ft = generate_response(model_ft, tokenizer_ft, question, max_tokens)
    print(response_ft)
    
    print("\n--- BASE MODEL (Qwen2-7B) ---")
    response_base = generate_response(model_base, tokenizer_base, question, max_tokens)
    print(response_base)
    print("\n")

print("\n" + "="*100)
print("COMPARISON COMPLETE")
print("="*100)
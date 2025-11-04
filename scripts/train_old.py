import os
import torch
from transformers import (
    LlamaForCausalLM,
    LlamaTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from datasets import load_dataset
import sys
sys.path.append('../configs')
from model_config import model_config

# Initialize tokenizer (using pretrained Llama tokenizer)
print("📦 Loading tokenizer...")
tokenizer = LlamaTokenizer.from_pretrained("huggyllama/llama-7b")
tokenizer.pad_token = tokenizer.eos_token

# Initialize model from scratch
print("🏗️  Initializing 1.54B model from scratch...")
model = LlamaForCausalLM(model_config)
print(f"✅ Model created: {model.num_parameters() / 1e9:.2f}B parameters")

# Load streaming dataset
print("📥 Loading FineWeb-Edu (streaming mode)...")
dataset = load_dataset(
    "HuggingFaceFW/fineweb-edu",
    name="sample-10BT",
    split="train",
    streaming=True
)

# Tokenization function
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=2048,
        padding=False,
    )

# Tokenize dataset
print("🔤 Setting up tokenization pipeline...")
tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text", "id", "dump", "url", "date", "file_path", "language", "language_score", "token_count", "score"]
)

# Data collator for causal LM
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False  # Causal LM, not masked LM
)

# Training arguments
training_args = TrainingArguments(
    output_dir="../checkpoints/phase1_run1",
    per_device_train_batch_size=1,      # Adjust based on memory
    gradient_accumulation_steps=32,       # Effective batch = 4 * 8 * 2 GPUs = 64
    num_train_epochs=1,                  # We'll do step-based training
    max_steps=5000,                      # Initial test run
    learning_rate=3e-4,
    weight_decay=0.1,
    warmup_steps=500,
    logging_steps=10,
    save_steps=500,
    save_total_limit=3,
    fp16=True,                           # Mixed precision
    dataloader_num_workers=4,
    remove_unused_columns=False,
    report_to="wandb",                   # Weights & Biases logging
    run_name="smalllm-1.5b-phase1-test",
    deepspeed="../configs/ds_config.json",  # DeepSpeed config
)

# Initialize Trainer
print("🚀 Initializing Trainer...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)

# Login to wandb
print("🔐 Logging into Weights & Biases...")
import wandb
wandb.login()

# Start training
print("=" * 50)
print("🎯 STARTING TRAINING - Phase 1")
print("=" * 50)
trainer.train()

print("✅ Training complete! Check wandb for metrics.")

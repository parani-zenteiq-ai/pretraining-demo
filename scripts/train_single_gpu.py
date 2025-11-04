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

model_config.use_cache = False

print("📦 Loading tokenizer...")
tokenizer = LlamaTokenizer.from_pretrained("huggyllama/llama-7b")
tokenizer.pad_token = tokenizer.eos_token

print("🔄 Loading model from checkpoint-1000...")
model = LlamaForCausalLM.from_pretrained("../checkpoints/phase1_single_gpu/checkpoint-1000")
model.gradient_checkpointing_enable()
print("✅ Gradient checkpointing enabled")
print(f"✅ Model loaded: {model.num_parameters() / 1e9:.2f}B parameters")

print("📥 Loading FineWeb-Edu (streaming mode)...")
dataset = load_dataset(
    "HuggingFaceFW/fineweb-edu",
    name="sample-10BT",
    split="train",
    streaming=True
)

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=2048,
        padding=False,
    )

print("🔤 Setting up tokenization pipeline...")
tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=dataset.column_names  # Remove ALL original columns
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
    pad_to_multiple_of=8
)

training_args = TrainingArguments(
    output_dir="../checkpoints/phase1_single_gpu",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=64,
    max_steps=10000,
    learning_rate=1e-4,
    weight_decay=0.1,
    warmup_steps=500,
    adam_beta1=0.9,
    adam_beta2=0.95,
    max_grad_norm=1.0,
    bf16=True,
    gradient_checkpointing=True,
    logging_steps=10,
    save_steps=500,
    save_total_limit=2,
    dataloader_num_workers=2,
    report_to="wandb",
    run_name="smalllm-1.5b-continued-10k",
)

print("🚀 Initializing Trainer...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)

import wandb
wandb.login()

print("=" * 50)
print("🎯 CONTINUING TRAINING - 10,000 MORE STEPS")
print("=" * 50)

trainer.train()

print("✅ Training complete!")

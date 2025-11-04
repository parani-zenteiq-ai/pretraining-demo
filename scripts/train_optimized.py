# Add an early dependency check so missing packages (e.g. 'six') are reported clearly.
import importlib
import sys

_missing = []
for _mod, _pkg_hint in [
    ("six", "six"),
    ("dateutil", "python-dateutil"),
    ("pandas", "pandas"),
    ("transformers", "transformers"),
    ("datasets", "datasets"),
    ("torch", "torch"),
    ("wandb", "wandb"),
]:
    try:
        importlib.import_module(_mod)
    except ModuleNotFoundError:
        _missing.append((_mod, _pkg_hint))

if _missing:
    names = ", ".join(m[0] for m in _missing)
    pkgs = " ".join(m[1] for m in _missing)
    print("=" * 60)
    print("Missing required Python packages detected:", names)
    print()
    print("Please install them in your activated environment. Example:")
    print(f"  pip install {pkgs}")
    print()
    print("If you use conda, try:")
    print(f"  conda install -c conda-forge {pkgs}")
    print()
    print("Then re-run this script after activating the correct virtualenv.")
    print("=" * 60)
    sys.exit(1)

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

# CRITICAL: Enable gradient checkpointing in model config
model_config.use_cache = False

print("📦 Loading tokenizer...")
tokenizer = LlamaTokenizer.from_pretrained("huggyllama/llama-7b")
tokenizer.pad_token = tokenizer.eos_token

print("🏗️  Initializing 1.54B model from scratch...")
model = LlamaForCausalLM(model_config)

# MEMORY OPTIMIZATION 1: Enable gradient checkpointing
model.gradient_checkpointing_enable()
print("✅ Gradient checkpointing enabled (saves ~40% memory)")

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

print("🔤 Setting up tokenization pipeline...")
tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text", "id", "dump", "url", "date", "file_path", "language", "language_score", "token_count", "score"]
)

# FIXED: Add padding to handle variable length sequences
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
    pad_to_multiple_of=8  # Pad sequences to multiple of 8 for efficiency
)

# MEMORY OPTIMIZED Training Arguments with FSDP
training_args = TrainingArguments(
    output_dir="../checkpoints/phase1_optimized",
    
    # BATCH SIZES - Start small, we can increase later
    per_device_train_batch_size=2,       # Increased from 1
    gradient_accumulation_steps=16,      # Effective batch = 2*16*2 = 64
    
    # TRAINING STEPS
    max_steps=5000,
    
    # OPTIMIZATION
    learning_rate=3e-4,
    weight_decay=0.1,
    warmup_steps=500,
    adam_beta1=0.9,
    adam_beta2=0.95,                     # Better for LLMs
    max_grad_norm=1.0,
    
    # MEMORY OPTIMIZATIONS
    bf16=True,                            # BF16 > FP16 (no loss scaling)
    bf16_full_eval=True,
    gradient_checkpointing=True,          # Already enabled on model
    gradient_checkpointing_kwargs={"use_reentrant": False},  # More memory efficient
    
    # FSDP Configuration (better than DeepSpeed for 2 GPUs)
    fsdp="full_shard auto_wrap",          # Fully shard model + optimizer
    fsdp_config={
        "fsdp_auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
        "fsdp_transformer_layer_cls_to_wrap": "LlamaDecoderLayer",
        "fsdp_backward_prefetch": "BACKWARD_PRE",
        "fsdp_forward_prefetch": True,
        "fsdp_use_orig_params": False,
        "fsdp_cpu_ram_efficient_loading": True,
    },
    
    # LOGGING & CHECKPOINTING
    logging_steps=10,
    save_steps=500,
    save_total_limit=3,
    
    # SYSTEM - FIXED for streaming datasets
    dataloader_num_workers=4,
    dataloader_pin_memory=True,              # Keep False for FSDP
    remove_unused_columns=False,
    
    # WANDB
    report_to="wandb",
    run_name="smalllm-1.5b-phase1-optimized",
)

print("🚀 Initializing Trainer with FSDP...")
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

# Set PyTorch memory optimization
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

print("=" * 50)
print("🎯 STARTING OPTIMIZED TRAINING - Phase 1")
print("   • Gradient Checkpointing: ✅")
print("   • FSDP Full Sharding: ✅")
print("   • BF16 Mixed Precision: ✅")
print("   • Memory Efficient: ✅")
print("=" * 50)

trainer.train()

print("✅ Training complete! Check wandb for metrics.")
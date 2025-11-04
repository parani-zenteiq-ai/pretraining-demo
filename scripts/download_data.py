from datasets import load_dataset
import os

# Download FineWeb-Edu subset (sample-10BT = 10 billion tokens subset)
# This is ~40GB, perfect for testing
dataset = load_dataset(
    "HuggingFaceFW/fineweb-edu",
    name="sample-10BT",
    split="train",
    streaming=False
)

# Save to disk
output_dir = "../data/phase1_edu"
dataset.save_to_disk(output_dir)

print(f"✅ Data downloaded to {output_dir}")
print(f"📊 Total examples: {len(dataset)}")

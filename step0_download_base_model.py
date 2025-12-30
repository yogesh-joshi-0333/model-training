"""
Step 0: Download Base Model
Downloads the TinyLlama-1.1B-Chat model from Hugging Face to local directory.
This only needs to be run once.
"""

from transformers import AutoTokenizer, AutoModelForCausalLM

# Model to download - TinyLlama is small and laptop-friendly (~2GB)
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
OUTPUT_DIR = "TinyLlama-base"

print(f"Downloading model: {MODEL_NAME}")
print("This may take a few minutes depending on your internet connection...")

# Download tokenizer
print("\n[1/2] Downloading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Tokenizer saved to: {OUTPUT_DIR}")

# Download model
print("\n[2/2] Downloading model weights...")
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.save_pretrained(OUTPUT_DIR)
print(f"Model saved to: {OUTPUT_DIR}")

print("\n✓ Download complete!")
print(f"Base model saved in: {OUTPUT_DIR}/")
print("\nNext step: Create your training data in data.jsonl, then run step1_finetuning.py")

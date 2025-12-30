"""
Step 2: Merge LoRA Adapters with Base Model
This script merges the fine-tuned LoRA adapters back into the base model
to create a standalone model that can be used without PEFT.
"""

import os
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Configuration
BASE_MODEL_PATH = "TinyLlama-base"
ADAPTER_PATH = "tiny_llama_fine_tuned"
MERGED_OUTPUT_PATH = "tiny_llama_merged"

# Check if required directories exist
if not os.path.exists(BASE_MODEL_PATH):
    print(f"Error: Base model not found at '{BASE_MODEL_PATH}'")
    print("Please run step0_download_base_model.py first!")
    exit(1)

if not os.path.exists(ADAPTER_PATH):
    print(f"Error: Fine-tuned adapters not found at '{ADAPTER_PATH}'")
    print("Please run step1_finetuning.py first!")
    exit(1)

print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_PATH)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH)

print("Loading LoRA adapters...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

print("Merging adapters with base model...")
merged_model = model.merge_and_unload()

print(f"Saving merged model to {MERGED_OUTPUT_PATH}...")
merged_model.save_pretrained(MERGED_OUTPUT_PATH)
tokenizer.save_pretrained(MERGED_OUTPUT_PATH)

print("\n✓ Merge complete!")
print(f"Merged model saved to: {MERGED_OUTPUT_PATH}/")
print("\nNext step: Run step3_test.py to test your fine-tuned model")
print("Or convert to GGUF format for use with llama.cpp (see README)")

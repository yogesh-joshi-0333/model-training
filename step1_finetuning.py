"""
Step 1: Fine-tune the Model using LoRA
This script fine-tunes the TinyLlama model on your custom data using LoRA (Low-Rank Adaptation).
LoRA is memory-efficient and works well on CPU.
"""

import os
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType

# Configuration
BASE_MODEL_PATH = "TinyLlama-base"
DATA_FILE = "data.jsonl"
OUTPUT_DIR = "tiny_llama_fine_tuned"
MAX_LENGTH = 256

# Check if base model exists
if not os.path.exists(BASE_MODEL_PATH):
    print(f"Error: Base model not found at '{BASE_MODEL_PATH}'")
    print("Please run step0_download_base_model.py first!")
    exit(1)

print("Loading tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH)

# Set padding token if not set
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_PATH)

print(f"Loading dataset from {DATA_FILE}...")
dataset = load_dataset("json", data_files=DATA_FILE, split="train")
print(f"Dataset size: {len(dataset)} examples")

def tokenize_function(examples):
    """Tokenize the text data."""
    result = tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )
    # For causal LM, labels are the same as input_ids
    result["labels"] = result["input_ids"].copy()
    return result

print("Tokenizing dataset...")
tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=dataset.column_names,
)

# Configure LoRA
print("Configuring LoRA...")
lora_config = LoraConfig(
    r=8,  # Rank of the update matrices
    lora_alpha=16,  # Scaling factor
    target_modules=["q_proj", "v_proj"],  # Which modules to apply LoRA to
    lora_dropout=0.05,  # Dropout for LoRA layers
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

# Apply LoRA to the model
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Training arguments (optimized for CPU)
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,  # Small batch size for CPU
    gradient_accumulation_steps=4,  # Accumulate gradients to simulate larger batch
    num_train_epochs=3,
    learning_rate=2e-4,
    logging_steps=10,
    save_strategy="epoch",
    save_total_limit=2,  # Keep only last 2 checkpoints
    fp16=False,  # Disable fp16 for CPU
    report_to="none",  # Disable wandb/tensorboard
    optim="adamw_torch",  # Use standard Adam optimizer
)

# Data collator for language modeling
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,  # We're doing causal LM, not masked LM
)

# Create Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)

print("\n" + "="*50)
print("Starting fine-tuning...")
print("This may take 15-60 minutes on CPU depending on your hardware.")
print("="*50 + "\n")

# Train!
trainer.train()

# Save the fine-tuned model
print(f"\nSaving fine-tuned model to {OUTPUT_DIR}...")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\n✓ Fine-tuning complete!")
print(f"Fine-tuned adapters saved to: {OUTPUT_DIR}/")
print("\nNext step: Run step2_merge.py to merge adapters with base model")

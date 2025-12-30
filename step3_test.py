"""
Step 3: Test the Fine-tuned Model
This script tests the merged model with custom prompts.
"""

import os
from transformers import AutoTokenizer, AutoModelForCausalLM

# Configuration
MERGED_MODEL_PATH = "tiny_llama_merged"

# Check if merged model exists
if not os.path.exists(MERGED_MODEL_PATH):
    print(f"Error: Merged model not found at '{MERGED_MODEL_PATH}'")
    print("Please run step2_merge.py first!")
    exit(1)

print("Loading fine-tuned model...")
tokenizer = AutoTokenizer.from_pretrained(MERGED_MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MERGED_MODEL_PATH)

# Set padding token if not set
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Model loaded successfully!\n")
print("="*50)
print("Testing fine-tuned model")
print("="*50)

# Test prompts - mix of custom training data and general knowledge
test_prompts = [
    "Question: What is Laravel?\nAnswer:",
    "Question: What is LoRA?\nAnswer:",
    "Question: What is TinyLlama?\nAnswer:",
    "Question: What is the capital of France?\nAnswer:",  # General knowledge test
]

for prompt in test_prompts:
    print(f"\n{'='*50}")
    print(f"Prompt: {prompt}")
    print("-"*50)

    inputs = tokenizer(prompt, return_tensors="pt")

    # Generate response
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        temperature=0.7,
        do_sample=True,
        top_p=0.9,
        pad_token_id=tokenizer.pad_token_id,
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Response: {response}")

print("\n" + "="*50)
print("Testing complete!")
print("="*50)

# Interactive mode
print("\n" + "="*50)
print("Interactive Mode - Enter your own prompts")
print("Type 'quit' or 'exit' to stop")
print("="*50)

while True:
    try:
        user_input = input("\nEnter your question (or 'quit'): ").strip()

        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break

        if not user_input:
            continue

        # Format as Q&A prompt
        prompt = f"Question: {user_input}\nAnswer:"

        inputs = tokenizer(prompt, return_tensors="pt")
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
        )

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"\n{response}")

    except KeyboardInterrupt:
        print("\nGoodbye!")
        break

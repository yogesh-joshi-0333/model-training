# Local LLM Training with TinyLlama

Train your own AI model offline on your PC - based on the tutorial by Hassan Habib.

## Project Structure

```
modeltrain/
├── venv/                      # Python virtual environment
├── data.jsonl                 # Your training data
├── step0_download_base_model.py   # Download TinyLlama base model
├── step1_finetuning.py        # Fine-tune with LoRA
├── step2_merge.py             # Merge adapters with base model
├── step3_test.py              # Test the trained model
├── step4_convert_gguf.sh      # Convert to GGUF (optional)
└── README.md                  # This file
```

## Requirements

- **RAM**: 8 GB minimum (16 GB recommended)
- **Storage**: 10-15 GB free space
- **Python**: 3.10+ (you have 3.12.3 ✓)

## Quick Start

### 1. Activate Virtual Environment

```bash
cd /var/www/html/modeltrain
source venv/bin/activate
```

### 2. Download Base Model (~2GB)

```bash
python step0_download_base_model.py
```

### 3. Customize Your Training Data

Edit `data.jsonl` with your own Q&A pairs:

```json
{"text": "Question: Your question here?\nAnswer: Your answer here."}
{"text": "Question: Another question?\nAnswer: Another answer."}
```

### 4. Fine-tune the Model

```bash
python step1_finetuning.py
```

This takes 15-60 minutes on CPU.

### 5. Merge the Model

```bash
python step2_merge.py
```

### 6. Test Your Model

```bash
python step3_test.py
```

## Optional: Convert to GGUF

For use with llama.cpp:

```bash
./step4_convert_gguf.sh
```

Then run:
```bash
./llama.cpp/build/bin/llama-cli -m trained_llama.gguf -p "Question: What is Laravel?\nAnswer:"
```

## Training Data Format

The `data.jsonl` file uses JSON Lines format (one JSON object per line):

```json
{"text": "Question: What is X?\nAnswer: X is..."}
```

You can add:
- FAQs from your company
- Documentation
- Personal notes
- Domain-specific knowledge

More data = better fine-tuning results!

## Troubleshooting

### Out of Memory
- Reduce `MAX_LENGTH` in step1_finetuning.py
- Reduce `per_device_train_batch_size` to 1
- Close other applications

### Slow Training
- Training on CPU is slow - this is normal
- Expect 15-60 minutes for small datasets
- Consider using a smaller dataset for testing

### Model Gives Wrong Answers
- Add more training data
- Increase `num_train_epochs` in step1_finetuning.py
- Check your data format is correct

## Credits

Based on the tutorial by Hassan Habib: https://github.com/hassanhabib/AI.Llama.Traing.Offline

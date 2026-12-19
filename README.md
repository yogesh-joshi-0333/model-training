# Fine-tune a small LLM on your own laptop (TinyLlama + LoRA)

A hands-on, step-by-step project that takes a small open model ([TinyLlama 1.1B Chat](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)), teaches it from your own question-and-answer data using **LoRA**, and lets you chat with the result. Everything runs **offline on a normal PC, on CPU, no GPU needed** (after the one-time model download).

It is a learning project: five small scripts, one per stage, each commented so you can see what is happening and change it.

> **Credit:** this project follows the idea of Hassan Habib's tutorial, [AI.Llama.Traing.Offline](https://github.com/hassanhabib/AI.Llama.Traing.Offline), rebuilt in Python with TinyLlama and LoRA, plus a test script and an optional GGUF export for llama.cpp.

## What you will learn

- What fine-tuning is and why **LoRA** makes it possible on a laptop (only small adapter matrices are trained, the base model stays frozen)
- How training data is shaped (`data.jsonl`, one JSON object per line)
- How to **merge** LoRA adapters back into a standalone model
- How to **test** the model, and how to read the results honestly
- Optional: converting the model to **GGUF** to run it with `llama.cpp`

## How it works

```
data.jsonl ──▶ step1_finetuning.py ──▶ LoRA adapters ──▶ step2_merge.py ──▶ merged model
                     ▲                                                           │
      step0_download_base_model.py (TinyLlama, ~2 GB, once)                      ├─▶ step3_test.py  (chat / test prompts)
                                                                                 └─▶ step4_convert_gguf.sh  (optional, llama.cpp)
```

| Script | What it does |
|---|---|
| `step0_download_base_model.py` | Downloads TinyLlama-1.1B-Chat from Hugging Face into `TinyLlama-base/` (run once) |
| `step1_finetuning.py` | Fine-tunes it on `data.jsonl` with LoRA, saves adapters to `tiny_llama_fine_tuned/` |
| `step2_merge.py` | Merges adapters into the base model, saves `tiny_llama_merged/` |
| `step3_test.py` | Runs test prompts, then opens an interactive prompt so you can ask your own questions |
| `step4_convert_gguf.sh` | Optional: builds `llama.cpp` and writes `trained_llama.gguf` |

## Requirements

- **Python 3.10+** (written and run on 3.12)
- **8 GB RAM** minimum, 16 GB recommended
- **10–15 GB** free disk space (model, checkpoints, merged copy)
- Internet for step 0 only. Steps 1 to 3 work offline.
- For the optional step 4: `git`, `cmake` and a C++ compiler (Linux, macOS or WSL; the script uses `make` and `nproc`)

## Setup

```bash
git clone https://github.com/yogesh-joshi-0333/model-training.git
cd model-training

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run it

**1. Download the base model** (about 2 GB, once)

```bash
python step0_download_base_model.py
```

**2. Add your own data**

Open `data.jsonl`. Each line is one training example:

```json
{"text": "Question: What is Laravel?\nAnswer: Laravel is a free, open-source PHP web framework ..."}
```

The repo ships with 7 example lines so the pipeline runs end to end. Replace or extend them with your own FAQs, documentation or notes, and keep the exact `Question: ...\nAnswer: ...` pattern, because the test script prompts the model in the same format.

**3. Fine-tune** (roughly 15–60 minutes on CPU for a small file)

```bash
python step1_finetuning.py
```

You should see the trainable-parameter count (a small fraction of the model) and a loss value printed every 10 steps. The loss should go down.

**4. Merge the adapters**

```bash
python step2_merge.py
```

**5. Test**

```bash
python step3_test.py
```

It asks four sample questions (three from your data, one general-knowledge control), then lets you type your own. Type `quit` to leave.

**6. (Optional) Export to GGUF and run with llama.cpp**

```bash
chmod +x step4_convert_gguf.sh
./step4_convert_gguf.sh
./llama.cpp/build/bin/llama-cli -m trained_llama.gguf -i
```

## What the training settings mean

These live at the top or inside `step1_finetuning.py`. Change one thing at a time.

| Setting | Value here | Effect |
|---|---|---|
| `r` (LoRA rank) | 8 | Size of the adapters. Higher = learns more, uses more memory |
| `lora_alpha` | 16 | Scaling of the adapter update |
| `target_modules` | `q_proj`, `v_proj` | Which attention layers get adapters |
| `num_train_epochs` | 3 | How many passes over your data. Raise it if answers do not change |
| `learning_rate` | 2e-4 | Typical LoRA value. Too high = unstable, too low = no change |
| `per_device_train_batch_size` / `gradient_accumulation_steps` | 1 / 4 | Small batch for CPU, accumulated to behave like a batch of 4 |
| `MAX_LENGTH` | 256 | Longest example in tokens. Lower it to save memory |

## Set your expectations (please read)

- **This teaches style and facts from your examples. It does not make a small model smart.** TinyLlama is a 1.1B-parameter model. With a handful of examples it mostly learns to repeat the wording you gave it.
- **More and better data beats more epochs.** A few hundred clean question/answer pairs will show a clear difference. Seven will show it a little.
- The general-knowledge test question ("capital of France") is there on purpose: it shows whether the model still behaves normally or has started forcing everything into your data.
- Answers are sampled (`temperature=0.7`), so the same question can give different answers on each run.
- Do not put secrets or personal data in `data.jsonl` if you plan to share the merged model.

## Troubleshooting

| Problem | Try |
|---|---|
| Out of memory | Lower `MAX_LENGTH`, keep batch size 1, close other programs |
| Training is slow | Normal on CPU. Test with fewer examples first |
| Answers ignore your data | Add more examples, raise `num_train_epochs`, check the `Question:` / `Answer:` format |
| Answers are repetitive or broken | Lower `num_train_epochs` or `learning_rate` (over-fitting) |
| `Base model not found` | Run `step0_download_base_model.py` first |
| `Fine-tuned adapters not found` | Run `step1_finetuning.py` first |
| GGUF script fails | Install `git`, `cmake` and a compiler, then run it again |

## Project layout

```
model-training/
├── data.jsonl                     # your training examples
├── requirements.txt
├── step0_download_base_model.py
├── step1_finetuning.py
├── step2_merge.py
├── step3_test.py
├── step4_convert_gguf.sh
└── README.md
```

Generated folders (`TinyLlama-base/`, `tiny_llama_fine_tuned/`, `tiny_llama_merged/`, `llama.cpp/`, `trained_llama.gguf`) are large and git-ignored.

## Where to go next

- Replace the sample data with a real dataset from your own project and compare answers before and after
- Try a bigger base model on a machine with a GPU (change `MODEL_NAME` in step 0 and the paths in steps 1 to 3)
- Put the GGUF model behind a small local API and use it from your own apps

## Built with

[Transformers](https://github.com/huggingface/transformers) · [PEFT](https://github.com/huggingface/peft) · [Datasets](https://github.com/huggingface/datasets) · [PyTorch](https://pytorch.org) · [llama.cpp](https://github.com/ggerganov/llama.cpp) · [TinyLlama](https://github.com/jzhang38/TinyLlama)

---

Made by [Yogesh Joshi](https://devyogesh.com), Technical Lead working on AI agents and automation.

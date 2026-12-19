# Fine-tune a small LLM on your own laptop (TinyLlama + LoRA)

A hands-on, step-by-step project that takes a small open model ([TinyLlama 1.1B Chat](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)), teaches it from your own question-and-answer data using **LoRA**, and lets you chat with the result. Everything runs **offline on a normal PC, on CPU, no GPU needed** (after the one-time model download).

It is a learning project: five small scripts, one per stage, each commented so you can see what is happening and change it.

> **Credit:** based on the tutorial by Hassan Habib: [AI.Llama.Traing.Offline](https://github.com/hassanhabib/AI.Llama.Traing.Offline).

## Is this "retraining"?

It is **fine-tuning**, which is different from training a model from scratch.

- **Training from scratch (pre-training)** teaches a model language itself from huge amounts of text. It takes weeks on many GPUs. This project does not do that.
- **Fine-tuning** starts from a model that already exists (TinyLlama) and nudges its behaviour with a small amount of your data.
- With **LoRA**, the downloaded model's original weights are frozen and stay untouched. Only small extra "adapter" matrices are trained. Merging (step 2) writes a new standalone model that includes them. Your downloaded base copy is not changed and can be reused.

### Fine-tuning or RAG?

| You want to... | Usually better |
|---|---|
| Let a model answer from your documents or facts that change often | **RAG** (search your documents, give the relevant text to the model with the question). Cheaper, easy to update, easier to check |
| Change style, tone, answer format, or make a small model better at one narrow task | **Fine-tuning** (this project) |
| Run something small fully offline | Fine-tune a small model, then export to GGUF |

Fine-tuning on a few examples is not a reliable way to store facts. Treat it as teaching behaviour.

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

- **Python 3.10 or newer** (written and run on 3.12)
- **8 GB RAM** minimum, 16 GB recommended
- **10–15 GB** free disk space. The base model is about a 2 GB download, but the saved copies (base, adapters/checkpoints, merged model) can each take several GB
- Internet for step 0 only. Steps 1 to 3 work offline.
- For the optional step 4: `git`, `cmake`, `make` and a C++ compiler on **Linux or WSL** (the script uses `nproc`, which macOS does not have by default)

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

The repo ships with 8 example lines so the pipeline runs end to end. Replace or extend them with your own FAQs, documentation or notes, and keep the exact `Question: ...\nAnswer: ...` pattern, because the test script prompts the model in the same format.

**3. Fine-tune** (time depends on your CPU and how much data you have: a few minutes for the 8 sample lines, up to an hour or more for larger files)

```bash
python step1_finetuning.py
```

You should see the trainable-parameter count (a small fraction of the model). Training progress is logged every 10 steps, so with only the 8 sample lines (about 6 optimizer steps) you will mostly see the final summary, including `train_loss`. With a larger data file you will see the loss printed during training; it should trend down.

**4. Merge the adapters**

```bash
python step2_merge.py
```

**5. Test**

```bash
python step3_test.py
```

It asks four sample questions (three are in your data: Laravel, LoRA, TinyLlama; one is a general-knowledge control), then lets you type your own. Type `quit` to leave.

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

- **This nudges a small model with your examples. It does not make it smart.** TinyLlama is a 1.1B-parameter model. With a handful of examples it mostly learns the wording and format you gave it, and it can still get facts wrong.
- **The training lines do not end with an end-of-text marker,** so the model may keep going after the answer (for example starting a new "Question:"). The test script stops after 100 new tokens.
- **More and better data beats more epochs.** A few hundred clean question/answer pairs is a better starting point. With only the 8 sample lines the difference may be small or hard to see, because there are very few training steps.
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

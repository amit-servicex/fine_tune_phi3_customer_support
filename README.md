# Fine-tune Phi-3-mini for Customer Support

This project turns the notebook `week1_finetune_customer_support.ipynb` into a step-by-step Python script for learning:

- dataset exploration before training
- dataset filtering
- Phi-3 chat-format preparation
- QLoRA fine-tuning with Unsloth
- comparing two system prompts
- manual evaluation
- optional Hugging Face Hub upload

Default dataset:
- `bitext/Bitext-customer-support-llm-chatbot-training-dataset`

The main script is [main.py](/home/amitks/Documents/Practice/Fine-tune%20Phi-3-mini%20for%20Customer%20Support/main.py).

## What You Need

- Linux recommended
- Python 3.10 or newer
- NVIDIA GPU with CUDA support
- roughly 16 GB VRAM is a comfortable target
- a Hugging Face account if you want to push the adapter

## Project Files

- [main.py](/home/amitks/Documents/Practice/Fine-tune%20Phi-3-mini%20for%20Customer%20Support/main.py): step-by-step training script
- [requirements.txt](/home/amitks/Documents/Practice/Fine-tune%20Phi-3-mini%20for%20Customer%20Support/requirements.txt): Python package list
- [week1_finetune_customer_support.ipynb](/home/amitks/Documents/Practice/Fine-tune%20Phi-3-mini%20for%20Customer%20Support/week1_finetune_customer_support.ipynb): original notebook

## Exact Setup Steps

### 1. Open the project folder

Use a path without spaces. Triton / `ptxas` can fail during training if the
project directory contains spaces.

Recommended:

```bash
mkdir -p /home/amitks/Documents/Practice/fine_tune_phi3_customer_support
cp -r "/home/amitks/Documents/Practice/Fine-tune Phi-3-mini for Customer Support/"* /home/amitks/Documents/Practice/fine_tune_phi3_customer_support/
cd /home/amitks/Documents/Practice/fine_tune_phi3_customer_support
```

If you already moved the project, just `cd` into the new location:

```bash
cd /home/amitks/Documents/Practice/fine_tune_phi3_customer_support
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

### 3. Install PyTorch for your CUDA version

Install PyTorch first, because GPU builds depend on your CUDA setup.

For CUDA 12.1:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

If your machine uses a different CUDA version, use the matching install command from the official PyTorch site.

### 4. Install the project dependencies

```bash
pip install -r requirements.txt
pip uninstall -y torchao
```

This project intentionally pins `transformers` to `<5` because the newer 5.x
line can trigger `torchao` compatibility errors with local CUDA/PyTorch setups.
On this machine, removing `torchao` after install is also necessary for Unsloth imports to work.
It also pins `huggingface_hub` to `<1.0` because `transformers 4.x` is not compatible with `huggingface_hub 1.x`.

If you prefer, the script can also install most dependencies itself:

```bash
python main.py --install
```

## First Run For Learning

Start small. The goal is to understand the flow before doing a longer run.

### Explore the dataset only

```bash
python main.py --skip-train
```

This will:
- verify your GPU
- load the customer support dataset
- show intent distribution
- show response-length statistics
- print sample records
- format the training data into Phi-3 chat format

### Run a small training experiment

```bash
python main.py --max-steps 20
```

This is the best starting point for learning because it is fast enough to inspect and compare.

### Run a more meaningful training pass

```bash
python main.py --max-steps 50
```

### Run the notebook-equivalent setting

```bash
python main.py --max-steps 200
```

## What The Script Does

The script keeps the notebook’s learning notes inside the code and follows the same structure:

1. `Step 0`: install dependencies if requested
2. `GPU Check`: verify CUDA and VRAM
3. `Step 1`: inspect the dataset before training
4. `Step 1B`: filter very short and very long responses
5. `Step 2`: convert examples into Phi-3 chat format
6. `Step 3`: load `unsloth/Phi-3-mini-4k-instruct` in 4-bit
7. `Step 3B`: attach LoRA adapters
8. `Step 4`: train version A with a generic support prompt
9. `Step 5`: reload the base model and train version B with a structured prompt
10. `Reflection`: compare training loss and generated responses
11. `Step 7`: run manual evaluation questions

## Command Reference

Show all options:

```bash
python main.py --help
```

Install dependencies from the script:

```bash
python main.py --install
```

Skip training and only inspect data:

```bash
python main.py --skip-train
```

Use a custom number of training steps:

```bash
python main.py --max-steps 50
```

Use a custom dataset id:

```bash
python main.py --dataset-name bitext/Bitext-customer-support-llm-chatbot-training-dataset
```

Control dataset preprocessing workers:

```bash
python main.py --dataset-num-proc 2
```

## Push To Hugging Face Hub

If you want to upload the final adapter, export your token first:

```bash
export HF_TOKEN=hf_your_token_here
```

Then run:

```bash
python main.py --max-steps 200 --push-to-hub --hf-username your-username
```

You can also set a custom repo name:

```bash
python main.py --max-steps 200 --push-to-hub --hf-username your-username --repo-name phi3-mini-customer-support-qlora
```

## Expected Output Folders

After training, you should see folders like:

- `outputs_v1`
- `outputs_v2`
- `lora_adapter_v1`
- `lora_adapter_v2`

## Common Issues

### CUDA GPU not detected

The script expects an NVIDIA GPU and will stop if CUDA is unavailable.

Check:

```bash
nvidia-smi
```

### PyTorch installed without CUDA

If `torch.cuda.is_available()` is false, reinstall PyTorch using the correct CUDA wheel from the official PyTorch instructions.

### `module 'torch' has no attribute 'int1'`

This usually means your environment picked up `transformers 5.x`, which can
import `torchao` code paths that do not match your installed `torch` build.

Fix it inside the active virtual environment:

```bash
pip uninstall -y transformers torchao unsloth unsloth_zoo trl peft bitsandbytes
pip install -r requirements.txt
pip uninstall -y torchao
```

Then test with:

```bash
python -c "import torch, transformers; print(torch.__version__); print(transformers.__version__)"
python main.py --skip-train
```

### Out of memory

Try a smaller run first:

```bash
python main.py --max-steps 20
```

If needed, reduce batch-related settings directly in [main.py](/home/amitks/Documents/Practice/Fine-tune%20Phi-3-mini%20for%20Customer%20Support/main.py).

### ``ptxas` failed` with `/bin/sh: ... not found`

If the error mentions a path being split, like:

```text
/bin/sh: 1: /home/.../Fine-tune: not found
```

the project folder path probably contains spaces.

Move the project to a path without spaces and run from there.

### Hugging Face upload fails

Make sure:

- `HF_TOKEN` is exported in your shell
- the token has write permission
- `--hf-username` matches your actual account name

## Learning Advice

For learning, this order works well:

1. Read [main.py](/home/amitks/Documents/Practice/Fine-tune%20Phi-3-mini%20for%20Customer%20Support/main.py) top to bottom once.
2. Run `python main.py --skip-train`.
3. Run `python main.py --max-steps 20`.
4. Compare prompt version A and version B outputs.
5. Change one thing at a time, like response-length filters or system prompt wording.

## Next Good Improvements

Once you are comfortable, useful next steps are:

- add training/eval split support
- save generated answers to a file
- log comparisons between V1 and V2
- add a small demo subset mode
- move toward a RAG pipeline in the next stage

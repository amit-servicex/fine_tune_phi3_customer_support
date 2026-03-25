#!/usr/bin/env python3
"""
Week 1: Fine-tune Phi-3-mini for Customer Support

This script is a step-by-step Python version of the notebook
`week1_finetune_customer_support.ipynb`.

Learning goal:
- keep the workflow runnable on a local machine
- keep the original educational notes in the code
- make each step explicit so you can read, run, pause, and inspect

Original notebook flow:
1. Explore and filter the dataset manually
2. Fine-tune with QLoRA
3. Train two versions with different system prompts
4. Compare outputs
5. Optionally push the better adapter to Hugging Face Hub
6. Run a quick manual evaluation

Recommended environment:
- Linux
- NVIDIA GPU with CUDA
- ~16 GB VRAM is a comfortable starting point
- Python 3.10+

Example usage:
    python3 main.py --help
    python3 main.py --install
    python3 main.py --max-steps 50
    python3 main.py --max-steps 200 --push-to-hub --hf-username your-name

Important:
- This script uses Unsloth + TRL + PEFT + bitsandbytes.
- If you are learning, start with a small `--max-steps` value like 20 or 50.
- The Hugging Face token should be set in your shell as `HF_TOKEN`.
"""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import subprocess
import sys
from dataclasses import dataclass
from typing import Iterable
import importlib


SYSTEM_PROMPT_A = """You are a helpful customer support agent.
Answer the customer's question clearly and politely."""

SYSTEM_PROMPT_B = """You are a professional customer support agent for an e-commerce company.
Your goal is to resolve customer issues efficiently and empathetically.
Always:
- Acknowledge the customer's concern first
- Provide a clear, actionable response
- End with an offer to help further
Keep responses concise and professional."""

TEST_QUESTIONS = [
    "I never received my order. It's been 2 weeks.",
    "I want to cancel my subscription immediately.",
    "The product I received is damaged. What should I do?",
]

EVAL_QUESTIONS = [
    "I was charged twice for the same order.",
    "Your website says item is in stock but I can't add it to cart.",
    "I ordered the wrong size, can I exchange it?",
    "My tracking number isn't working on your website.",
    "I want a refund but your return window has passed by 2 days.",
    "The customer service rep I spoke to yesterday was very rude.",
    "Do you offer price matching?",
    "I never got a confirmation email after ordering.",
    "Can I change the delivery address after placing an order?",
    "Your product broke after one use, I want a replacement.",
]


@dataclass
class TrainConfig:
    model_name: str = "unsloth/Phi-3-mini-4k-instruct"
    dataset_name: str = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
    max_seq_length: int = 1024
    min_response_words: int = 20
    max_response_words: int = 150
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    warmup_steps: int = 10
    max_steps: int = 200
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    logging_steps: int = 20
    seed: int = 42
    dataset_num_proc: int = 2


def run_command(cmd: list[str]) -> None:
    """Run a shell command and stop the script if it fails."""
    print(f"\n$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def require_package(import_name: str, install_hint: str):
    """
    Import a package with a friendlier error than a raw traceback.

    This helps when the user forgot to activate the virtual environment or
    has not installed dependencies yet.
    """
    try:
        return importlib.import_module(import_name)
    except Exception as exc:
        extra_help = ""
        if import_name == "unsloth" and "torch.int1" in str(exc):
            extra_help = (
                "Specific fix for this error:\n"
                "1. source .venv/bin/activate\n"
                "2. pip uninstall -y torchao\n"
                "3. Re-run your command\n\n"
            )
        raise RuntimeError(
            f"Could not import '{import_name}'.\n"
            f"Likely cause: the package is not installed in the current Python environment, "
            f"or the virtual environment is not activated.\n\n"
            f"Try:\n"
            f"1. source .venv/bin/activate\n"
            f"2. pip install -r requirements.txt\n"
            f"3. Re-run: python main.py --skip-train\n\n"
            f"{extra_help}"
            f"Install hint: {install_hint}\n"
            f"Original import error: {exc}"
        ) from exc


def install_dependencies() -> None:
    """
    Step 0 - Install dependencies.

    The notebook installed packages inline with `!pip`.
    In a local script, we call pip through subprocess instead.
    """
    print_step("Step 0", "Install dependencies")
    print("Kaggle had some packages preinstalled. Your local machine may not.")
    print("This step installs the same training stack used in the notebook.\n")

    run_command(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git",
        ]
    )
    run_command(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "transformers<5",
            "trl",
            "peft",
            "accelerate",
            "bitsandbytes",
        ]
    )
    run_command(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "datasets",
            "huggingface_hub>=0.34.0,<1.0",
            "pandas",
        ]
    )
    run_command(
        [
            sys.executable,
            "-m",
            "pip",
            "uninstall",
            "-y",
            "torchao",
        ]
    )
    print(
        "\nRemoved torchao after installation because it can trigger a known "
        "Unsloth import failure with this local setup."
    )


def print_step(step_id: str, title: str) -> None:
    print("\n" + "=" * 80)
    print(f"{step_id} - {title}")
    print("=" * 80)


def check_working_directory() -> None:
    """
    Triton / ptxas can break when the working directory path contains spaces.

    Your current project folder name includes spaces, which is fine for many Python
    tools but can fail once low-level CUDA compilation kicks in during training.
    """
    cwd = str(Path.cwd())
    if " " in cwd:
        raise RuntimeError(
            "Your current project path contains spaces, which can break Triton/PTXAS "
            "during Unsloth training.\n\n"
            f"Current path:\n{cwd}\n\n"
            "Please move or copy this project to a path without spaces, for example:\n"
            "/home/amitks/Documents/Practice/fine_tune_phi3_customer_support\n\n"
            "Then activate the virtual environment there and run the script again."
        )


def check_gpu() -> "torch":
    print_step("GPU Check", "Verify CUDA and available VRAM")

    torch = require_package(
        "torch",
        "Install a CUDA-compatible PyTorch build first, then install the rest of requirements.",
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected. This workflow is meant for an NVIDIA GPU. "
            "If you want, we can later make a CPU-safe demo version, but full training "
            "of Phi-3 + QLoRA is mainly a GPU workflow."
        )

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(
        "VRAM available: "
        f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
    )
    print(
        "\nWhy this matters: QLoRA is memory-efficient, but you still need a GPU "
        "with enough VRAM for 4-bit loading, LoRA adapters, optimizer state, and batches."
    )
    return torch


def explore_dataset(config: TrainConfig):
    """
    Step 1 - Explore the dataset BEFORE training.

    Most tutorials skip this entirely. Don't.
    Bad data = bad model.
    """
    print_step("Step 1", "Explore the dataset before training")

    datasets_module = require_package(
        "datasets",
        "pip install datasets",
    )
    pd = require_package(
        "pandas",
        "pip install pandas",
    )

    load_dataset = datasets_module.load_dataset

    raw_dataset = load_dataset(config.dataset_name, split="train")

    print(f"Total examples: {len(raw_dataset)}")
    print(f"Columns: {raw_dataset.column_names}\n")

    df = raw_dataset.to_pandas()

    print("--- TASK: Read 50 rows manually before continuing ---")
    print("What are the intent categories? What does a bad example look like?\n")

    print("Intent distribution:")
    print(df["intent"].value_counts().head(20))
    print()

    df["response_len"] = df["response"].str.split().str.len()
    print("Response length stats:")
    print(df["response_len"].describe())
    print()

    for i in [0, 100, 500, 1000, 5000]:
        if i >= len(df):
            continue
        print(f"--- Example {i} ---")
        print(f"INSTRUCTION: {df.iloc[i]['instruction']}")
        print(f"RESPONSE: {df.iloc[i]['response']}")
        print(f"INTENT: {df.iloc[i]['intent']}")
        print()

    return df, pd


def filter_dataset(df, config: TrainConfig):
    """
    Filter the dataset.

    Remove very short responses (likely low quality) and very long ones
    (may confuse the model or exceed useful training length).
    """
    print_step("Step 1B", "Filter the dataset")
    print(
        "THINK: Why might very short responses be problematic for a support agent?\n"
        "Because the model may learn to produce shallow, non-actionable answers."
    )

    df_filtered = df[
        (df["response_len"] >= config.min_response_words)
        & (df["response_len"] <= config.max_response_words)
    ].reset_index(drop=True)

    print(
        f"After filtering: {len(df_filtered)} examples "
        f"(removed {len(df) - len(df_filtered)})"
    )
    print(
        "Experiment idea: change these thresholds later and compare the quality of responses."
    )
    return df_filtered


def format_example(row, system_prompt: str) -> dict[str, str]:
    """
    Convert a dataset row into Phi-3 chat format.

    Phi-3 format uses special tokens:
    <|system|> ... <|end|>
    <|user|> ... <|end|>
    <|assistant|> ... <|end|>

    WHY THIS MATTERS:
    Using the wrong format is one of the easiest ways to sabotage a fine-tune.
    The model needs to see the exact conversation structure you want it to learn.
    """
    return {
        "text": (
            f"<|system|>\n{system_prompt}<|end|>\n"
            f"<|user|>\n{row['instruction']}<|end|>\n"
            f"<|assistant|>\n{row['response']}<|end|>"
        )
    }


def create_formatted_datasets(df_filtered):
    print_step("Step 2", "Format dataset into Phi-3 chat template")

    datasets_module = require_package(
        "datasets",
        "pip install datasets",
    )
    Dataset = datasets_module.Dataset

    dataset = Dataset.from_pandas(df_filtered)
    dataset_v1 = dataset.map(lambda x: format_example(x, SYSTEM_PROMPT_A))
    dataset_v2 = dataset.map(lambda x: format_example(x, SYSTEM_PROMPT_B))

    print("Preview of a formatted example:\n")
    print(dataset_v1[0]["text"][:500])
    print()

    return dataset_v1, dataset_v2


def load_base_model(config: TrainConfig):
    """
    Step 3 - Load model with Unsloth + QLoRA config.

    QLoRA = Quantized LoRA.
    We freeze the base model in 4-bit and train only small adapter matrices.
    """
    print_step("Step 3", "Load model with Unsloth + QLoRA config")

    unsloth_module = require_package(
        "unsloth",
        "Install Unsloth from requirements.txt or run: python main.py --install",
    )
    FastLanguageModel = unsloth_module.FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.model_name,
        max_seq_length=config.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    print(f"Model loaded. Parameters: {model.num_parameters() / 1e9:.2f}B")
    print(
        "THINK: What happens if a training example is longer than max_seq_length?\n"
        "It will be truncated or chunked by the training pipeline, which can remove useful context."
    )
    return model, tokenizer, FastLanguageModel


def attach_lora_adapters(model):
    """
    Attach LoRA adapters.

    These are the ONLY weights that will be trained.
    The base model stays frozen in 4-bit.
    """
    print_step("Step 3B", "Attach LoRA adapters")

    unsloth_module = require_package(
        "unsloth",
        "Install Unsloth from requirements.txt or run: python main.py --install",
    )
    FastLanguageModel = unsloth_module.FastLanguageModel

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} ({100 * trainable / total:.2f}% of total)")
    print(
        "Why these modules? They sit in attention and feed-forward projections, "
        "which gives LoRA strong leverage over model behavior without retraining everything."
    )
    return model


def build_trainer(model, tokenizer, train_dataset, output_dir: str, config: TrainConfig, torch):
    trl_module = require_package(
        "trl",
        "pip install trl",
    )
    transformers_module = require_package(
        "transformers",
        "pip install transformers",
    )

    SFTTrainer = trl_module.SFTTrainer
    TrainingArguments = transformers_module.TrainingArguments

    return SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        dataset_text_field="text",
        max_seq_length=config.max_seq_length,
        dataset_num_proc=config.dataset_num_proc,
        args=TrainingArguments(
            per_device_train_batch_size=config.per_device_train_batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            warmup_steps=config.warmup_steps,
            max_steps=config.max_steps,
            learning_rate=config.learning_rate,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=config.logging_steps,
            optim="adamw_8bit",
            weight_decay=config.weight_decay,
            lr_scheduler_type="cosine",
            seed=config.seed,
            output_dir=output_dir,
            report_to="none",
        ),
    )


def train_run(name: str, prompt_label: str, train_dataset, config: TrainConfig, torch):
    print_step(name, f"Training run for {prompt_label}")

    model, tokenizer, fast_language_model = load_base_model(config)
    model = attach_lora_adapters(model)

    trainer = build_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        output_dir=f"outputs_{prompt_label}",
        config=config,
        torch=torch,
    )

    print(
        "Why gradient accumulation instead of a huge batch?\n"
        "Because it simulates a larger effective batch size without needing all that memory at once."
    )
    print(f"Starting training for {prompt_label}...")
    trainer_stats = trainer.train()
    print(f"{prompt_label} done. Final loss: {trainer_stats.training_loss:.4f}")

    return model, tokenizer, fast_language_model, trainer_stats


def save_adapter(model, tokenizer, path: str) -> None:
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    print(f"Adapter saved to: {path}")


def generate_responses(
    model,
    tokenizer,
    fast_language_model,
    system_prompt: str,
    questions: Iterable[str],
    title: str,
) -> None:
    fast_language_model.for_inference(model)

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    for question in questions:
        inputs = tokenizer(
            f"<|system|>\n{system_prompt}<|end|>\n"
            f"<|user|>\n{question}<|end|>\n"
            f"<|assistant|>\n",
            return_tensors="pt",
        ).to("cuda")

        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

        response = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        print(f"Q: {question}")
        print(f"A: {response}")
        print()


def push_to_hub(model, tokenizer, hf_username: str, repo_suffix: str) -> None:
    print_step("Step 6", "Push the better adapter to Hugging Face Hub")

    huggingface_hub_module = require_package(
        "huggingface_hub",
        "pip install huggingface_hub",
    )
    login = huggingface_hub_module.login

    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN is not set. Export your token first, for example:\n"
            "export HF_TOKEN=hf_xxx"
        )

    login(token=hf_token)

    repo_name = f"{hf_username}/{repo_suffix}"
    model.push_to_hub(repo_name, token=hf_token)
    tokenizer.push_to_hub(repo_name, token=hf_token)

    print(f"Adapter pushed to: https://huggingface.co/{repo_name}")
    print("To use this adapter later:")
    print(f"  model, tokenizer = FastLanguageModel.from_pretrained('{repo_name}')")


def manual_evaluation(model, tokenizer, fast_language_model) -> None:
    print_step("Step 7", "Manual evaluation")
    print("Write notes as you review the answers. Do not skip this step.")
    print("Training loss is helpful, but response quality is the real target.\n")

    fast_language_model.for_inference(model)

    for i, question in enumerate(EVAL_QUESTIONS, 1):
        inputs = tokenizer(
            f"<|system|>\n{SYSTEM_PROMPT_B}<|end|>\n"
            f"<|user|>\n{question}<|end|>\n"
            f"<|assistant|>\n",
            return_tensors="pt",
        ).to("cuda")

        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

        response = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        print(f"[{i}] Q: {question}")
        print(f"     A: {response}")
        print("     Grade: ___ | Notes: ___")
        print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step-by-step Phi-3 customer support fine-tuning script."
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="Install dependencies before running the script.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Run data exploration only and skip both training runs.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=200,
        help="Training steps for each run. Start small for learning, like 20 or 50.",
    )
    parser.add_argument(
        "--dataset-num-proc",
        type=int,
        default=2,
        help="Number of worker processes used when preparing the dataset.",
    )
    parser.add_argument(
        "--dataset-name",
        default="bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        help="Hugging Face dataset id to load.",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Push the final model to Hugging Face Hub using HF_TOKEN.",
    )
    parser.add_argument(
        "--hf-username",
        default="your-username-here",
        help="Your Hugging Face username. Only used with --push-to-hub.",
    )
    parser.add_argument(
        "--repo-name",
        default="phi3-mini-customer-support-qlora",
        help="Repository name suffix for Hugging Face Hub.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainConfig(
        dataset_name=args.dataset_name,
        max_steps=args.max_steps,
        dataset_num_proc=args.dataset_num_proc,
    )

    if args.install:
        install_dependencies()

    check_working_directory()
    torch = check_gpu()

    df, _ = explore_dataset(config)
    df_filtered = filter_dataset(df, config)
    dataset_v1, dataset_v2 = create_formatted_datasets(df_filtered)

    if args.skip_train:
        print_step("Stop", "Training skipped by request")
        print(
            "You explored the data and built the formatted datasets.\n"
            "Next time, remove --skip-train to continue into QLoRA training."
        )
        return

    model_a, tokenizer_a, fast_language_model_a, stats_a = train_run(
        name="Step 4",
        prompt_label="v1",
        train_dataset=dataset_v1,
        config=config,
        torch=torch,
    )
    save_adapter(model_a, tokenizer_a, "lora_adapter_v1")
    generate_responses(
        model_a,
        tokenizer_a,
        fast_language_model_a,
        SYSTEM_PROMPT_A,
        TEST_QUESTIONS,
        "RESPONSES FROM MODEL V1 (generic prompt)",
    )

    print_step("Step 5", "Reload clean base model for a fair comparison")
    print(
        "Why reload? Because we want the second run to start from the same base model, "
        "not from the already-adapted weights of run A."
    )
    del model_a, tokenizer_a
    gc.collect()
    torch.cuda.empty_cache()

    model_b, tokenizer_b, fast_language_model_b, stats_b = train_run(
        name="Step 5B",
        prompt_label="v2",
        train_dataset=dataset_v2,
        config=config,
        torch=torch,
    )
    save_adapter(model_b, tokenizer_b, "lora_adapter_v2")
    generate_responses(
        model_b,
        tokenizer_b,
        fast_language_model_b,
        SYSTEM_PROMPT_B,
        TEST_QUESTIONS,
        "RESPONSES FROM MODEL V2 (structured prompt)",
    )

    print_step("Reflection", "Compare the two runs")
    print("1. Which model gave better responses?")
    print("2. Did the loss values differ?")
    print("3. What would you change in the system prompt next?\n")
    print(f"Loss comparison: v1={stats_a.training_loss:.4f}, v2={stats_b.training_loss:.4f}")

    manual_evaluation(model_b, tokenizer_b, fast_language_model_b)

    if args.push_to_hub:
        push_to_hub(
            model=model_b,
            tokenizer=tokenizer_b,
            hf_username=args.hf_username,
            repo_suffix=args.repo_name,
        )

    print_step("Summary", "What you built")
    print("- Explored and filtered a real customer support dataset")
    print("- Fine-tuned Phi-3-mini with QLoRA")
    print("- Compared two system prompts empirically")
    print("- Saved LoRA adapters locally")
    if args.push_to_hub:
        print("- Pushed the better adapter to Hugging Face Hub")
    print("- Ran manual evaluation questions")
    print()
    print("Questions to carry forward:")
    print("1. Where does the fine-tuned model fail?")
    print("2. Which questions need retrieved context rather than just style tuning?")
    print("3. How would you test whether RAG actually improves quality?")


if __name__ == "__main__":
    main()

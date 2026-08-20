"""
Fine-tune Qwen3.5-2B model on Adobe Campaign Classic JSAPI data using Unsloth + LoRA.

This script:
1. Loads the base unsloth/Qwen3.5-2B-Instruct model
2. Applies LoRA adapters for parameter-efficient fine-tuning
3. Trains on the JSAPI training data (JSONL)
4. Exports the fine-tuned model as GGUF for Ollama

Prerequisites:
    pip install unsloth transformers datasets peft trl bitsandbytes

Usage:
    python scripts/finetune.py

Output:
    model/  (GGUF model + Ollama Modelfile, mounted into Docker Ollama)

Requirements:
    - NVIDIA GPU with 4GB+ VRAM (4-bit QLoRA; fits GTX 1650)
    - CUDA toolkit installed
    - ~30 min training time on RTX 3060+
"""

import os
import sys
import json

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
TRAINING_DATA = os.path.join(PROJECT_DIR, "training_data", "jsapi_training.jsonl")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "model")

# Path inside Docker Ollama container (must match docker-compose volume mount)
DOCKER_MODEL_PATH = "/model"


def check_prerequisites():
    """Check that all required packages and data are available."""
    print("=" * 60)
    print("Adobe Campaign Classic Model Fine-Tuning")
    print("=" * 60)

    if not os.path.exists(TRAINING_DATA):
        print(f"\nERROR: Training data not found at {TRAINING_DATA}")
        print("Run generate_training_data.py first:")
        print("  python scripts/generate_training_data.py")
        sys.exit(1)

    # Count training examples
    with open(TRAINING_DATA, "r", encoding="utf-8") as f:
        num_examples = sum(1 for _ in f)
    print(f"\nTraining data: {TRAINING_DATA}")
    print(f"Training examples: {num_examples}")

    # Check GPU
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"GPU: {gpu_name} ({gpu_memory:.1f} GB)")
        else:
            print("\nWARNING: No CUDA GPU detected. Training will be very slow on CPU.")
            print("For best results, use a machine with an NVIDIA GPU (8GB+ VRAM).")
            response = input("Continue anyway? (y/n): ")
            if response.lower() != 'y':
                sys.exit(0)
    except ImportError:
        print("\nWARNING: PyTorch not installed. Install prerequisites first:")
        print("  pip install unsloth transformers datasets peft trl bitsandbytes torch")
        sys.exit(1)


def format_training_example(example):
    """Format a training example into the ChatML prompt format."""
    system = example.get("system", "")
    instruction = example.get("instruction", "")
    input_text = example.get("input", "")
    output = example.get("output", "")

    # ChatML format
    prompt = f"<|im_start|>system\n{system}<|im_end|>\n"
    prompt += f"<|im_start|>user\n{instruction}"
    if input_text:
        prompt += f"\n{input_text}"
    prompt += f"<|im_end|>\n"
    prompt += f"<|im_start|>assistant\n{output}<|im_end|>"

    return prompt


def load_training_data():
    """Load and format training data from JSONL."""
    examples = []
    with open(TRAINING_DATA, "r", encoding="utf-8") as f:
        for line in f:
            example = json.loads(line.strip())
            formatted = format_training_example(example)
            examples.append({"text": formatted})
    return examples


def train():
    """Run the fine-tuning process."""
    check_prerequisites()

    print("\n--- Step 1: Loading Unsloth and base model ---")
    try:
        from unsloth import FastLanguageModel
    except ImportError:
        print("\nERROR: Unsloth not installed. Install it with:")
        print("  pip install unsloth")
        print("\nAlternatively, install in a conda environment:")
        print("  conda create -n finetune python=3.11")
        print("  conda activate finetune")
        print("  pip install unsloth transformers datasets peft trl bitsandbytes")
        sys.exit(1)

    from datasets import Dataset
    from trl import SFTTrainer
    from transformers import TrainingArguments

    # Load model with 4-bit quantization (QLoRA) — aggressive settings for GTX 1650 4GB
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/Qwen2.5-3B",  # unsloth doesn't use -Instruct suffix for Qwen3.5
        max_seq_length=512,   # Reduced from 1024 to halve activation memory
        dtype=None,           # Auto-detect
        load_in_4bit=True,    # QLoRA — essential for 4GB VRAM
    )

    print("\n--- Step 2: Applying LoRA adapters ---")
    model = FastLanguageModel.get_peft_model(
        model,
        r=4,               # LoRA rank reduced to 4 (saves VRAM vs 8/16)
        target_modules=[
            "q_proj", "v_proj",  # Attention only — skip MLP to save VRAM
        ],
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",  # Memory optimization
    )

    print("\n--- Step 3: Loading training data ---")
    training_examples = load_training_data()
    dataset = Dataset.from_list(training_examples)
    print(f"Loaded {len(dataset)} training examples")

    print("\n--- Step 4: Starting fine-tuning ---")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=512,   # Must match above
        dataset_num_proc=1,   # Reduced to 1 to lower memory overhead
        packing=True,         # Pack short sequences — more efficient on small VRAM
        args=TrainingArguments(
            output_dir=os.path.join(OUTPUT_DIR, "checkpoints"),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            warmup_steps=10,
            num_train_epochs=3,
            learning_rate=2e-4,
            fp16=True,  # GTX 1650 (Turing) does not support bf16
            logging_steps=10,
            save_steps=50,
            save_total_limit=2,
            optim="adamw_8bit",
            seed=42,
            dataloader_pin_memory=False,  # Saves pinned memory on 4GB GPU
        ),
    )

    print("Training started...")
    trainer_stats = trainer.train()
    print(f"\nTraining complete!")
    print(f"  Total steps: {trainer_stats.global_step}")
    print(f"  Training loss: {trainer_stats.training_loss:.4f}")

    print("\n--- Step 5: Exporting to GGUF for Ollama ---")
    # Save as GGUF (Q4_K_M quantization for good balance of speed/quality)
    gguf_path = os.path.join(OUTPUT_DIR, "gguf")
    model.save_pretrained_gguf(
        gguf_path,
        tokenizer,
        quantization_method="q4_k_m"
    )
    print(f"GGUF model saved to: {gguf_path}")

    # Create Ollama Modelfile with Docker-internal paths
    # The model directory is mounted at /model inside the Ollama container
    modelfile_path = os.path.join(OUTPUT_DIR, "Modelfile")
    gguf_filename = [f for f in os.listdir(gguf_path) if f.endswith('.gguf')][0]
    docker_gguf_path = f"{DOCKER_MODEL_PATH}/gguf/{gguf_filename}"

    with open(modelfile_path, "w") as f:
        f.write(f"""# Ollama Modelfile for Adobe Campaign Classic fine-tuned model
# Built from Qwen3.5-2B-Instruct + LoRA fine-tuning on JSAPI documentation
# NOTE: Paths are relative to the Docker Ollama container (/model mount)

FROM {docker_gguf_path}

SYSTEM \"\"\"You are an Adobe Campaign Classic expert. You ONLY use ECMAScript 4 (ES4) JavaScript.
NEVER use modern JavaScript features: no let/const, no arrow functions, no template literals, no destructuring, no async/await, no ES6+ array methods.
Always use: var for variables, function(){{}} for functions, string concatenation with +, indexed for loops.
Only use Adobe Campaign Classic JSAPI functions documented in the official documentation.\"\"\"

PARAMETER temperature 0
PARAMETER num_ctx 8192
PARAMETER num_predict 2048
""")

    print(f"Ollama Modelfile saved to: {modelfile_path}")
    print(f"GGUF path inside Docker: {docker_gguf_path}")
    print(f"\n{'=' * 60}")
    print("DONE! To use the fine-tuned model with Docker Ollama:")
    print(f"{'=' * 60}")
    print(f"\n  1. Make sure docker-compose is running:")
    print(f"     docker-compose up -d")
    print(f"\n  2. Create the model inside Docker Ollama:")
    print(f"     docker exec ollama ollama create acc-qwen -f {DOCKER_MODEL_PATH}/Modelfile")
    print(f"\n  3. Test it:")
    print(f"     docker exec ollama ollama run acc-qwen \"How to query recipients in Adobe Campaign?\"")
    print(f"\n  4. Update app/llm.py to use 'acc-qwen' instead of 'qwen3.5:2b'")


if __name__ == "__main__":
    train()

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer
from peft import LoraConfig, get_peft_model


def main():
    # 1. Configuration (CPU Friendly)
    model_id = "Qwen/Qwen2.5-0.5B"
    # Use a tiny local dataset or just 5 rows of your actual data
    dataset = load_dataset(
        "json", data_files="Data/recipes_dsl_chat_format.jsonl", split="train[:]"
    )

    # breakpoint()
    # 2. Load Model (No Quantization for CPU)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map={"": "cpu"},  # Force everything to CPU
        dtype=torch.float32,  # CPU math is most stable in FP32
    )

    # breakpoint()
    # 3. LoRA Setup (Still useful to test the logic)
    peft_config = LoraConfig(
        r=8,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)

    # 4. Training Args (Minimum settings for a "smoke test")
    training_args = TrainingArguments(
        output_dir="Research/Results/cpu_test",
        max_steps=200,  # Just run 3 iterations to see if it works
        per_device_train_batch_size=1,
        logging_steps=1,
        use_cpu=True,  # Explicitly tell HF to use CPU
        report_to="none",
        # assistant_only_loss=True,  # Only compute loss on assistant messages
    )

    # 5. Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        # max_seq_length=128,  # Keep it short for CPU speed
    )

    print("Starting CPU test...")
    trainer.train()
    print("Success! Your code logic is correct.")

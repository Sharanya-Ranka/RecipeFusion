import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

# 1. Configuration
model_id = "openai/gpt-oss-20b"  # Or "openai/gpt-oss-120b"
dataset_path = "your_data.jsonl"  # Formatted as {"messages": [...]}
output_dir = "./gpt-oss-finetuned"

# 2. Quantization Config (The "Q" in QLoRA)
# This allows the 20B model to fit in ~14GB VRAM
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

# 3. Load Model & Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_id, quantization_config=bnb_config, device_map="auto", trust_remote_code=True
)

# 4. LoRA Config (Targeting all linear layers for MoE efficiency)
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules="all-linear",  # Crucial for MoE: targets both gate and experts
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, peft_config)

# 5. Training Arguments
training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=1,  # Increase if VRAM allows
    gradient_accumulation_steps=8,  # Effective batch size of 8
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    logging_steps=10,
    num_train_epochs=3,
    bf16=True,  # Use bfloat16 for stability on A100/L4
    save_strategy="epoch",
    report_to="tensorboard",  # Or "wandb" for a better resume look
    gradient_checkpointing=True,
)

# 6. Initialize Trainer
trainer = SFTTrainer(
    model=model,
    train_dataset=load_dataset("json", data_files=dataset_path, split="train"),
    peft_config=peft_config,
    max_seq_length=1024,  # Your examples are ~700 tokens
    tokenizer=tokenizer,
    args=training_args,
    packing=True,  # Packs multiple small examples into one block for speed
)

# 7. Start Training
trainer.train()
trainer.save_model(output_dir)

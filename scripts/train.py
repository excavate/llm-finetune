
from pathlib import Path
import torch
from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import SFTConfig, SFTTrainer

# 路径
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "Qwen3-8B"
TRAIN_FILE = ROOT / "data/split/train.jsonl"
VAL_FILE = ROOT / "data/split/validation.jsonl"
OUTPUT_DIR = ROOT / "outputs/msi-repair-assistonly-qwen3-8b"

print(f"根路径: {ROOT}")

# 训练参数
MAX_SEQ_LENGTH = 2048

# 1. 加载本地模型（4bit量化）
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=str(MODEL_PATH),
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
    local_files_only=True,
)

# 2. 配置 LoRA
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

# 3. 加载 ChatML 数据
dataset = load_dataset(
    "json",
    data_files={
        "train": str(TRAIN_FILE),
        "validation": str(VAL_FILE),
    },
)

# 4. 使用 Qwen3 Chat Template
def format_data(example):
    text = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    return {"text": text}

# dataset = dataset.map(
#     format_data,
#     remove_columns=dataset["train"].column_names,
# )

# 5. 配置训练
training_args = SFTConfig(
    assistant_only_loss=True,
    output_dir=str(OUTPUT_DIR),
    dataset_text_field="text",
    max_length=MAX_SEQ_LENGTH,
    packing=False,

    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,

    num_train_epochs=3,
    learning_rate=2e-4,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",

    optim="adamw_8bit",
    bf16=torch.cuda.is_bf16_supported(),
    fp16=not torch.cuda.is_bf16_supported(),

    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,

    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,

    report_to="none",
)

# 6. 开始训练
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    processing_class=tokenizer,
)

trainer.train()

# 7. 保存 LoRA Adapter
trainer.save_model(str(OUTPUT_DIR))
tokenizer.save_pretrained(str(OUTPUT_DIR))

print(f"训练完成，lora模型保存在：{OUTPUT_DIR}")

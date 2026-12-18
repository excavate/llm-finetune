
from pathlib import Path
import torch

from unsloth import FastLanguageModel
from peft import PeftModel

ROOT = Path(__file__).resolve().parent.parent

BASE_MODEL = ROOT / "models/Qwen3-8B"
ADAPTER_PATH = ROOT / "outputs/msi-repair-qwen3-8b"

# 1. 加载原始模型
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=str(BASE_MODEL),
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
    local_files_only=True,
)

# 2. 加载 LoRA Adapter
model = PeftModel.from_pretrained(
    model,
    str(ADAPTER_PATH),
    is_trainable=False,
)

# 3. 切换推理模式
FastLanguageModel.for_inference(model)

# 4. 测试对话
messages = [
    {
        "role": "system",
        "content": "你是 MSI 维修助手，负责解答微星产品故障与维修问题。"
    },
    {
        "role": "user",
        "content": "我的 MSI 笔记本无法开机，应该怎么排查？"
    }
]

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=False,
    return_tensors="pt",
).to("cuda")

with torch.inference_mode():
    outputs = model.generate(
        input_ids=inputs,
        max_new_tokens=512,
        do_sample=False,
    )

# 只解码新生成的部分
response = outputs[0][inputs.shape[-1]:]

print(tokenizer.decode(response, skip_special_tokens=True))

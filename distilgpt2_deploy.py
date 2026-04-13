'''这是GPT-2的一个蒸馏版本模型，只有约8820万参数'''

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# 指定模型名称
model_name = "distilgpt2"

# 加载 Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 加载预训练模型
model = AutoModelForCausalLM.from_pretrained(model_name)

# 将模型移动到GPU
device = torch.device("cuda" if torch.cuda.is_available() 
                      else "cpu")
model.to(device)

# 设置模型为评估模式
model.eval()

# 输入文本
input_text = "Hello GPT"

# 编码输入文本
inputs = tokenizer(input_text, return_tensors="pt")
inputs = {key: value.to(device) for key, value in inputs.items()}

# 生成文本
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_length=200,
        num_beams=5, # 束搜索（Beam Search）的束宽，同时保留 5 个最可能的候选序列
        no_repeat_ngram_size=2, # 禁止任何 2 个连续 token 重复出现，防止生成循环重复的文本
        early_stopping=True # 当所有束都生成结束符（EOS）时提前结束生成
    )

# 解码生成的文本
generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True) # 跳过特殊 token（如 [CLS]、[SEP]、[PAD] 等
print("模型生成的文本：")
print(generated_text)
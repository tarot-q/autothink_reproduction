import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = r"C:\Users\Lenovo\Desktop\autothink_repro\models\DeepSeek-R1-Distill-Qwen-1.5B"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    dtype=torch.bfloat16,
    device_map="auto",
    use_kernels=False,
)
model.eval()

SYSTEM_PROMPT = r"Let's think step by step and output the final answer within \boxed{}."

question = (r"Convert the point $(0,3)$ in rectangular coordinates to polar coordinates. "
            r"Enter your answer in the form $(r,\theta),$ where $r > 0$ and $0 \le \theta < 2\pi.$")

messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": question},
]
# 标准提示：chat template 会以 <think>\n 结尾
std = tok.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)

prompts = {
    "standard": std,
    "ellipsis": std + "...\n",
    "no_think": std + "Okay, I think I have finished thinking.\n</think>\n\n",
}

print("standard prompt ending:", repr(std[-80:]))

# 标准提示和强制不思考提示各采样一次；
# 省略号提示采样 8 次，观察是否出现两种模式。
seeds = {
    "standard": [0],
    "ellipsis": list(range(8)),
    "no_think": [0],
}

for name, prompt in prompts.items():
    inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)

    for seed in seeds[name]:
        torch.manual_seed(seed)
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=2048,
                do_sample=True,
                temperature=0.6,
            )

        new_ids = out[0, inputs.input_ids.shape[1]:]
        text = tok.decode(new_ids, skip_special_tokens=False)

        print("=" * 80)
        print(f"{name} | seed={seed} | generated_tokens={len(new_ids)}")
        print(text[:2000])

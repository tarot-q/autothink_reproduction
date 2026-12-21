"""AutoThink L1：多题、多seed的提示模式评测脚本（eval_modes.py）。
从单题 smoke test 扩展而来：
1.使用官方 DeepScaleR system prompt
2.使用官方 math.json中的真实题目 - 这里的话我选取了前5道，受限于显卡，时间太长
3.比较standard/ellipsis / no_think 三种提示
4.省略号提示采样多个seed
5.把完整生成结果写入 results/*.jsonl
"""

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# ==================== 我电脑配置 ====================

MODEL = r"C:\Users\Lenovo\Desktop\autothink_repro\models\DeepSeek-R1-Distill-Qwen-1.5B"
PROJECT = Path(r"C:\Users\Lenovo\Desktop\autothink_repro")
DATA_PATH = PROJECT / "data" / "math.json"

SYSTEM_PROMPT = r"Let's think step by step and output the final answer within \boxed{}."

NUM_QUESTIONS = 5
MAX_NEW_TOKENS = 1024
TEMPERATURE = 0.6

ELLIPSIS_SEEDS = list(range(8))
STANDARD_SEEDS = [0]
NO_THINK_SEEDS = [0]

RESULTS_DIR = PROJECT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = RESULTS_DIR / f"eval_modes_{datetime.now():%Y%m%d_%H%M%S}.jsonl"


# ==================== 工具函数 ====================

def load_problems():
    """读取本地官方 math.json（数据已下载）。"""
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def make_prompts(tokenizer, question):
    """用官方 system prompt 生成三种提示。"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    base = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    prompts = {
        "standard": base,
        "ellipsis": base + "...\n",
        "no_think": base + "Okay, I think I have finished thinking.\n</think>\n\n",
    }
    return prompts, base


def classify_mode(prompt_type, text, n_tokens):
    """判断输出模式。

    返回 (mode, has_close_tag, truncated)。
    mode 取值：
      no_think  - 没有实质思考（no_think 提示或模型直接闭合）
      think     - 有实质思考，并且出现了 </think>
      truncated - 达到 max_new_tokens 仍未出现 </think>
      unknown   - 正常结束但没有 </think>，需要人工检查
    """
    has_close = "</think>" in text
    reached_limit = n_tokens >= MAX_NEW_TOKENS

    if prompt_type == "no_think":
        # 闭合标签是我们预先写进 prompt 的，不要求在生成部分出现。
        return "no_think", has_close, reached_limit

    if not has_close:
        return ("truncated" if reached_limit else "unknown"), has_close, reached_limit

    before_close = text.split("</think>", 1)[0]
    if len(before_close.strip(" \n\t.")) == 0:
        return "no_think", has_close, reached_limit
    return "think", has_close, reached_limit


def extract_boxed(text):
    """提取最后一个 \\boxed{...} 中的内容，支持嵌套花括号。"""
    marker = r"\boxed{"
    pos = text.rfind(marker)
    if pos == -1:
        return ""

    start = text.find("{", pos)
    if start == -1:
        return ""

    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i].strip()
    return ""


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        dtype=torch.bfloat16,
        device_map="auto",
        use_kernels=False,
    )
    model.eval()
    print(
        f"CUDA available: {torch.cuda.is_available()} | model device: {model.device}",
        flush=True,
    )
    return tokenizer, model


# ==================== 主流程 ====================

def main():
    problems = load_problems()[:NUM_QUESTIONS]

    print(f"Using {len(problems)} question(s).", flush=True)
    print(f"Results will be written to: {OUTPUT_FILE}", flush=True)

    tokenizer, model = load_model()

    seeds_by_prompt = {
        "standard": STANDARD_SEEDS,
        "ellipsis": ELLIPSIS_SEEDS,
        "no_think": NO_THINK_SEEDS,
    }

    results = []

    for question_index, item in enumerate(problems, start=1):
        question = item["problem"]
        question_id = item["unique_id"]

        print(f"\n[{question_index}/{len(problems)}] {question_id}", flush=True)

        prompts, base = make_prompts(tokenizer, question)
        if question_index == 1:
            print("standard prompt tail:", repr(base[-60:]), flush=True)

        for prompt_type in ["standard", "ellipsis", "no_think"]:
            prompt = prompts[prompt_type]
            inputs = tokenizer(
                prompt, return_tensors="pt", add_special_tokens=False
            ).to(model.device)

            for seed in seeds_by_prompt[prompt_type]:
                torch.manual_seed(seed)
                with torch.inference_mode():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=True,
                        temperature=TEMPERATURE,
                    )

                new_ids = out[0, inputs.input_ids.shape[1]:]
                text = tokenizer.decode(new_ids, skip_special_tokens=False)
                n_tokens = int(new_ids.shape[0])
                mode, has_close, truncated = classify_mode(
                    prompt_type, text, n_tokens
                )

                record = {
                    "question_index": question_index,
                    "question_id": question_id,
                    "prompt_type": prompt_type,
                    "seed": seed,
                    "n_tokens": n_tokens,
                    "mode": mode,
                    "has_close_tag": has_close,
                    "truncated": truncated,
                    "boxed_answer": extract_boxed(text),
                    "dataset_answer": item["answer"],
                    "difficulty": item["difficulty"],
                    "text": text,
                }
                results.append(record)

                with OUTPUT_FILE.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")

                print(
                    f"  {prompt_type:9s} seed={seed:2d} "
                    f"tokens={n_tokens:4d} mode={mode:9s} "
                    f"head={text[:70]!r}",
                    flush=True,
                )

    print("\n================ SUMMARY ================")
    for prompt_type in ["standard", "ellipsis", "no_think"]:
        subset = [r for r in results if r["prompt_type"] == prompt_type]
        if not subset:
            continue
        mode_counts = Counter(r["mode"] for r in subset)
        average_tokens = mean(r["n_tokens"] for r in subset)
        print(
            f"{prompt_type:9s} n={len(subset):3d} "
            f"avg_new_tokens={average_tokens:7.1f} modes={dict(mode_counts)}"
        )

    ellipsis_results = [r for r in results if r["prompt_type"] == "ellipsis"]
    if ellipsis_results:
        no_think_count = sum(
            1 for r in ellipsis_results if r["mode"] == "no_think"
        )
        truncated_count = sum(1 for r in ellipsis_results if r["truncated"])
        print(
            f"Ellipsis no_think_rate: {no_think_count}/{len(ellipsis_results)} "
            f"= {no_think_count / len(ellipsis_results):.1%} "
            f"(truncated samples: {truncated_count})"
        )

    print(f"Saved full results to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

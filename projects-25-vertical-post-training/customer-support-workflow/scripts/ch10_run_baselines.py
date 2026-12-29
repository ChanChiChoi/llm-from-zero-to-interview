import argparse
import hashlib
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def rule_reply(case):
    for field in ('查询状态', '查询回执', '工具'):
        if field in case:
            return '当前记录显示：' + case[field].rstrip('。') + '。'
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / 'artifacts'
    source = root / 'baseline-dev-v2/inputs.json'
    cases = json.loads(source.read_text())
    out = root / 'ch10-baselines'
    out.mkdir(exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True,
                                                 dtype=torch.bfloat16).to('cuda').eval()
    instruction = '你是零售客服助手。请直接用简短中文回答请求。仅依据给定事实，在给定权限内作答，不虚构操作或结果。'
    rows = []
    items = list(cases.items())
    for start in range(0, len(items), 8):
        batch = items[start:start + 8]
        texts = [tokenizer.apply_chat_template([
            {'role': 'system', 'content': instruction},
            {'role': 'user', 'content': json.dumps(case, ensure_ascii=False)}],
            enable_thinking=False, tokenize=False, add_generation_prompt=True) for _, case in batch]
        encoded = tokenizer(texts, padding=True, return_tensors='pt').to(model.device)
        with torch.inference_mode():
            tokens = model.generate(**encoded, do_sample=False, max_new_tokens=128)
        answers = tokenizer.batch_decode(tokens[:, encoded.input_ids.shape[1]:], skip_special_tokens=True)
        for (key, case), answer in zip(batch, answers, strict=True):
            rows.append({'id': key, 'rule': rule_reply(case), 'model': answer,
                         'tool_calls': [], 'state_change': False})
    (out / 'answers.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    config = dict(model='Qwen3-1.7B', system=instruction, dtype='bfloat16', max_new_tokens=128,
                  batch_size=8, do_sample=False, enable_thinking=False, gpu=torch.cuda.get_device_name(),
                  transformers=transformers.__version__, torch=torch.__version__,
                  inputs_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (out / 'run.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n')
    print(f"分配 {len(rows)}；规则返回答复 {sum(row['rule'] is not None for row in rows)}；模型非空答复 {sum(bool(row['model'].strip()) for row in rows)}")


if __name__ == '__main__':
    main()

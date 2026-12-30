import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'artifacts'
OUT = ROOT / 'ch17-evolution'


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def seeds():
    rows = [json.loads(line) for line in (ROOT/'ch15-seeds/train.jsonl').read_text().splitlines()]
    assert len(rows) == len({row['id'] for row in rows}) == 1926
    return rows


def instruction(row):
    text = row['messages'][1]['content']
    if '购物车' not in text:
        extra = '先核对凭证所属申请，不能拿别的申请来回答。'
    elif '已发请求' in text:
        extra = '不要重复提交，只核对上次操作结果。'
    else:
        extra = '只有不加价才改色，否则不要改。'
    return f'原始请求及背景：{text}\n把顾客原话改写为一句话，保留商品名、目标和原有要求，增加限制：{extra}只输出改写后的顾客原话，不要回答或解释。'


def run(model_dir):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rows = seeds()
    OUT.mkdir(exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, padding_side='left', local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, local_files_only=True).to('cuda').eval()
    with (OUT/'rewrites.jsonl').open('w') as stream:
        for start in range(0, len(rows), 96):
            batch = rows[start:start+96]
            prompts = [tokenizer.apply_chat_template([dict(role='user', content=instruction(row))], tokenize=False, enable_thinking=False, add_generation_prompt=True) for row in batch]
            inputs = tokenizer(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=56, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            replies = tokenizer.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            for row, reply in zip(batch, replies, strict=True):
                stream.write(dump(dict(parent=row['id'], original=row['messages'][1]['content'], rewrite=reply))+'\n')
            stream.flush()
            print(start+len(batch), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', required=True)
    run(parser.parse_args().model_dir)

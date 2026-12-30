import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'artifacts'
OUT = ROOT / 'ch16-self-instruct' / 'generation'
TRAIN = ROOT / 'ch15-seeds/train.jsonl'


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def prompt(row, prior):
    request = row['messages'][1]['content']
    avoid = f'上一轮提议（未经核实）：{prior}。换一个查询目标，不要改写它。' if prior else ''
    examples = ('白袜有几件？|3件\n围巾是什么颜色？|蓝色\n购物车里一共多少件商品？|5件\nA行是什么商品？|雨衣'
                if '购物车' in request else '这笔申请应退多少元？|25元\n这张凭证属于本申请吗？|否\n入账流水金额是多少？|10元')
    return (f'参考问答格式（不要照抄内容）：\n{examples}\n原请求与事实：{request}\n{avoid}\n'
            '仅用原事实设计一个不同于原请求的查询并回答。购物车行依次为商品、颜色、件数。'
            '只输出一行问答，用竖线分隔，答案只写数值带单位或名称或是否，不解释。')


def generate(rows, model_dir):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(1601)
    tok = AutoTokenizer.from_pretrained(model_dir, padding_side='left', local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, local_files_only=True).to('cuda').eval()
    previous = {}
    for turn in (1, 2):
        with (OUT / f'round{turn}.jsonl').open('w') as stream:
            for start in range(0, len(rows), 96):
                batch = rows[start:start+96]
                prompts = [tok.apply_chat_template([dict(role='user', content=prompt(row, previous.get(row['id'])))], tokenize=False, enable_thinking=False, add_generation_prompt=True) for row in batch]
                inputs = tok(prompts, padding=True, return_tensors='pt', add_special_tokens=False).to('cuda')
                with torch.inference_mode():
                    ids = model.generate(**inputs, max_new_tokens=32, do_sample=True, temperature=0.75, top_p=0.9, pad_token_id=tok.pad_token_id)
                texts = tok.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
                for row, text in zip(batch, texts, strict=True):
                    previous[row['id']] = text
                    stream.write(dump(dict(parent=row['id'], turn=turn, raw=text))+'\n')
                stream.flush()
                print(turn, start+len(batch), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in TRAIN.read_text().splitlines()]
    assert len(rows) == len({row['id'] for row in rows}) == 1926
    OUT.mkdir(exist_ok=True, parents=True)
    generate(rows, args.model_dir)
    (OUT/'source.sha256').write_text(hashlib.sha256(TRAIN.read_bytes()).hexdigest()+'\n')

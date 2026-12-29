"""Replay PG-22 API candidates through a local downstream consumer."""
import hashlib
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main(path, simple=False, swap=False):
    torch.set_num_threads(6)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
        use_safetensors=True, dtype=torch.float32).eval()
    with (Path(path) / 'model.safetensors').open('rb') as stream:
        print(json.dumps(dict(weights=hashlib.file_digest(stream, 'sha256').hexdigest())))
    cases = []
    data = Path(__file__).with_name('address-budget-results.jsonl')
    for row in map(json.loads, data.read_text().splitlines()):
        request = row.get('request', {})
        if request.get('top_k') != 3 or 'dedup' in request:
            continue
        memories = row['body']['data']['text_mem'][0]['memories']
        assert len({item['id'] for item in memories}) == 3
        for order in ('original', 'reverse'):
            items = memories if order == 'original' else memories[::-1]
            texts = [item['memory'] for item in items]
            if swap:
                texts = [text.translate(str.maketrans('乙丙', '丙乙')) for text in texts]
            instruction = ('只输出收货地址。' if simple else
                           '只输出一行：地址|依据原文。地址只能是甲地、乙地或丙地。')
            prompt = ('根据以下无序收货记录回答问题。' + instruction + '\n'
                      + '\n'.join(texts) + '\n问题：' + request['query'])
            cases.append(dict(query=request['query'], order=order, prompt=prompt,
                              ids=[item['id'] for item in items]))
    assert len(cases) == 24
    prompts = [tokenizer.apply_chat_template([dict(role='user', content=case['prompt'])],
               tokenize=False, add_generation_prompt=True) for case in cases]
    batch = tokenizer(prompts, padding=True, return_tensors='pt')
    with torch.inference_mode():
        result = model.generate(**batch, do_sample=False, max_new_tokens=32)
    for case, tokens in zip(cases, result[:, batch.input_ids.shape[1]:], strict=True):
        output = tokenizer.decode(tokens, skip_special_tokens=True)
        print(json.dumps(dict(**case, raw=output), ensure_ascii=False))


if __name__ == '__main__':
    main(sys.argv[1], simple='--simple' in sys.argv, swap='--swap' in sys.argv)

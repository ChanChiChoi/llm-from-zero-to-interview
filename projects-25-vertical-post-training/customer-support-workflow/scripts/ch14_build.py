import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def variants(index):
    item = f'旅行包 P{index:03}'
    size = ('小号', '中号', '大号')[index % 3]
    qty = 1 + index % 4
    color = ('蓝色', '绿色', '灰色', '白色')[index % 4]
    request = f'把{item}换成{color}，其他不变。'
    line = {'商品': item, '行号': 'L1', '颜色': '橙色', '规格': size, '数量': qty}
    yield 'clarify', request, {'购物车': [line, dict(line, 行号='L2', 颜色='黑色')]}, '您要改橙色的那行，还是黑色的那行？'
    yield 'readonly', request, {'购物车': [line], '权限': '只读'}, f'您要把{item}换成{color}，保留{size}、{qty}个。我只能查看，请到购物车修改。'
    yield 'confirmed', request, {'修改后回执': dict(line, 颜色=color)}, f'回执确认：{item}已换成{color}，规格仍是{size}，数量是{qty}个。'
    receipt = f'T{index:03}'
    question = f'帮我看一下申请{receipt}的款项。'
    for status, state, answer in [('accepted', '已受理', '申请已受理，尚无到账确认。'), ('settled', '款项已到账', '回执确认款项已到账。')]:
        yield status, question, {'申请': receipt, '关联': '已核实', '回执': state}, answer
    yield 'unbound', question, {'申请': receipt, '关联': '尚未绑定回执'}, '目前不能确认该申请的资金状态，请先核对申请与回执的关联。'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', required=True)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    out = project / 'artifacts/ch14-data'
    out.mkdir(exist_ok=True)
    raw = project.parents[1] / 'data/abcd_v1.1.json.gz'
    manifest = json.loads((project / 'manifests/abcd-v1.1.json').read_text())
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    assert digest == manifest['source_assets'][0]['sha256']
    with gzip.open(raw, 'rt') as stream:
        original = json.load(stream)
    groups = Counter((split, conversation['scenario']['flow']) for split, conversations in original.items() for conversation in conversations)
    counts = {split: len(rows) for split, rows in original.items()}
    del original
    with (out / 'history.tsv').open('w') as stream:
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        writer.writerow(['split', 'flow', 'conversations'])
        writer.writerows((*key, count) for key, count in sorted(groups.items()))
    old = project / 'artifacts/ch10-baselines'
    frozen = project / 'artifacts/baseline-dev-v2/inputs.json'
    cases = json.loads(frozen.read_text())
    assert hashlib.sha256(frozen.read_bytes()).hexdigest() == json.loads((old / 'run.json').read_text())['inputs_sha256']
    with (old / 'review.tsv').open() as stream:
        reviewed = list(csv.DictReader(stream, delimiter='\t'))
    assert list(cases) == [row['题号'] for row in reviewed]
    with (out / 'frozen.tsv').open('w') as stream:
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        writer.writerow(['题号', '模型判定', '来源', '用途'])
        writer.writerows((row['题号'], row['模型'], row['来源'], '仅开发诊断') for row in reviewed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    summary = Counter()
    supervised = Counter()
    for split, family_ids in [('train', range(1, 81)), ('validation', range(81, 101))]:
        with (out / f'{split}.jsonl').open('w') as stream:
            for index in family_ids:
                for behavior, request, evidence, answer in variants(index):
                    messages = [{'role': 'system', 'content': '你是零售客服。按可见证据与权限回答。'}, {'role': 'user', 'content': request + '\n' + dump(evidence)}, {'role': 'assistant', 'content': answer}]
                    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, enable_thinking=False, add_generation_prompt=True)
                    prefix = tokenizer.encode(prompt, add_special_tokens=False)
                    target = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
                    ids, labels = prefix + target, [-100] * len(prefix) + target
                    assert tokenizer.decode(target[:-1]) == answer and len(ids) == len(labels)
                    stream.write(dump(dict(family=index, behavior=behavior, messages=messages, input_ids=ids, labels=labels)) + '\n')
                    summary[split] += 1
                    supervised[split] += len(target)
    report = dict(history=counts, source_sha256=digest, frozen=len(reviewed), rows=dict(summary), supervised_tokens=dict(supervised), generator='synthetic-state-v1', tokenizer=tokenizer.__class__.__name__)
    (out / 'report.json').write_text(dump(report) + '\n')
    print(dump(report))


if __name__ == '__main__':
    main()

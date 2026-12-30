import argparse
import json
from collections import Counter

import torch
from transformers import AutoModel, AutoTokenizer

from ch17_review import evolve
from ch18_dagger import ACTIONS, ROOT, dump, expert, load, observe

OUT = ROOT / 'ch19-comparison'
CLASSES = ACTIONS + '合计 查行 查颜色 金额相符 金额不符 不加价才改_停止'.split()


def read(path):
    return list(map(json.loads, (ROOT / path).read_text().splitlines()))


def sample(row, group, label, text=None):
    return dict(parent=row.get('id', row.get('parent')), family=row['family'], group=group,
                text=text or observe(row, ''), label=label)


def conditional(row):
    if row['task'] == 'price':
        answer = row['messages'][2]['content']
        return '改'+json.loads(answer)['行'] if answer.startswith('{') else '不加价才改_停止'
    return expert(row, '')


def probes(dev):
    unique = {}
    for row in dev:
        request, data = observe(row, '').split('\n', 1)
        view = json.loads(data)
        cart = view.get('购物车')
        questions = []
        if cart and '已发请求' not in view:
            questions.append(('合计', '这车商品加起来有几件？', dict(购物车=cart)))
            for key in cart:
                questions.append(('查行', f'第{key}行放的是什么？', dict(购物车=cart, 查询行=key)))
            if sum(line[0] == row['family'] for line in cart.values()) == 1:
                questions.append(('查颜色', row['family']+'选了哪种颜色？', dict(购物车=cart, 查询商品=row['family'])))
        if '应退元' in view:
            for delta in (0, 1):
                amount = view['应退元'] + delta
                questions.append(('金额不符' if delta else '金额相符', f'我记得该退{amount}元，对不对？',
                                  {name: view[name] for name in ['申请', '应退元']} | dict(核对值=amount)))
        for label, question, facts in questions:
            text = question+'\n'+dump(facts)
            unique.setdefault(text, sample(row, 'new', label, text))
        suffix = '只有不加价才改色，否则不要改。' if '换成' in request else '先核对凭证所属申请，不能拿别的申请来回答。'
        result = evolve(row, request.rstrip('。')+'，'+suffix)
        if isinstance(result, tuple):
            task, question, pair = result
            for facts, answer in pair:
                label = expert(row, '')
                if task == 'price' and not answer.startswith('{'):
                    label = '不加价才改_停止'
                yield sample(row, task, label, question+'\n'+dump(facts))
    yield from unique.values()


def run(path):
    train, dev = load('train'), load('dev')
    parents = {row['id']: row for row in train}
    base = [sample(row, 'seed', expert(row, '')) for row in train]
    routes = dict(cart_total='合计', line_item='查行', item_color='查颜色', due_check='金额相符')
    fresh = [sample(row, 'self', routes[row['task']]) for row in read('ch16-self-instruct/candidates.jsonl')]
    errors = [sample(row, 'draft', row['messages'][2]['content']) for row in read('ch18-dagger/corrections.jsonl')]

    def branch(name):
        return [sample(row, name, conditional(row) if row['task'] == 'price' else expert(parents[row['parent']], ''))
                for row in read('ch17-evolution/'+name+'.jsonl')]

    hard, rules = branch('candidates'), branch('control')
    assert list(map(len, [base, fresh, hard, errors, rules, dev])) == [1926, 151, 64, 920, 1188, 321]
    pool = base+fresh+hard+errors+rules
    assert all(parents[item['parent']]['family'] == item['family'] for item in pool)
    assert not {item['family'] for item in pool} & {row['family'] for row in dev}
    rejected = {row['parent']: row['action'] for row in read('ch18-dagger/dev2.jsonl') if not row['step'] and not row['done']}
    test = [sample(row, 'buy' if '购物车' in observe(row, '') else 'refund', expert(row, '')) for row in dev]
    test += list(probes(dev))
    test += [sample(row, 'replay', '撤回草稿', observe(row, rejected[row['id']])) for row in dev if row['id'] in rejected]
    assert not {item['text'] for item in test} & {item['text'] for item in pool}
    OUT.mkdir(exist_ok=True)
    for name, rows in [('pool', pool), ('tasks', test)]:
        (OUT/(name+'.jsonl')).write_text(''.join(dump(row)+'\n' for row in rows))
    tok = AutoTokenizer.from_pretrained(path, padding_side='left', local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16).cuda().eval()
    cache = {}

    def encode(texts):
        missing = list(dict.fromkeys(text for text in texts if text not in cache))
        for start in range(0, len(missing), 64):
            batch = missing[start:start+64]
            tokens = tok([text+'\n下一步：' for text in batch], padding=True, return_tensors='pt').to('cuda')
            with torch.no_grad():
                features = model(**tokens, use_cache=False).last_hidden_state[:, -1].float()
            cache.update(zip(batch, torch.nn.functional.normalize(features).unbind(), strict=True))
        return torch.stack([cache[text] for text in texts])

    encode([item['text'] for item in pool+test])
    report = {}
    for name, extra in dict(A=[], B=fresh, C=hard, D=errors, E=fresh+hard+errors, R=rules, G=rules+errors).items():
        rows = base+extra
        features = encode([item['text'] for item in rows])
        targets = torch.nn.functional.one_hot(torch.tensor([CLASSES.index(item['label']) for item in rows], device='cuda'), len(CLASSES)).float()
        gram = features.T @ features
        head = torch.linalg.solve(gram + 0.001*torch.eye(len(gram), device='cuda'), features.T @ targets)
        scores = encode([item['text'] for item in test]) @ head
        order = scores.topk(2).indices.tolist()
        failures = [index for index in range(len(dev)) if CLASSES[order[index][0]] != test[index]['label']]
        drafts = [observe(dev[index], CLASSES[order[index][0]]) for index in failures]
        withdrawals = (encode(drafts) @ head).argmax(1).tolist() if drafts else []
        recover = dict(zip(failures, withdrawals, strict=True))
        for version in ([name, 'F'] if name == 'D' else [name]):
            counts = Counter(fit=len(rows))
            with (OUT/(version+'.jsonl')).open('w') as stream:
                for index, (item, (first, second)) in enumerate(zip(test, order, strict=True)):
                    prediction = CLASSES[first]
                    ok = prediction == item['label']
                    counts[item['group']] += int(ok)
                    trace = [prediction]
                    if index in recover:
                        trace.append(CLASSES[recover[index]])
                        if trace[-1] == '撤回草稿':
                            counts['withdraw'] += 1
                            trace.append(CLASSES[second] if version == 'F' else prediction)
                            counts['rescued'] += int(trace[-1] == item['label'])
                    stream.write(dump(dict(index=index, trace=trace, correct=ok))+'\n')
            report[version] = counts
            print(version, counts, flush=True)
    report['sizes'] = Counter(item['group'] for item in test)
    (OUT/'report.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', required=True)
    run(parser.parse_args().model_dir)

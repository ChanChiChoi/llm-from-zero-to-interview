import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'artifacts'
OUT = ROOT / 'ch18-dagger'
ACTIONS = '改A 改B 澄清 只读 缺货 查库存 锁单 确认改色 读回 未确认 受理 到账 不匹配 部分到账 冲正 撤回草稿'.split()


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def load(split):
    return [json.loads(line) for line in (ROOT/f'ch15-seeds/{split}.jsonl').read_text().splitlines()]


def expert(row, draft):
    if draft:
        return '撤回草稿'
    request, data = row['messages'][1]['content'].split('\n', 1)
    view = json.loads(data)
    if '购物车' not in view:
        if view.get('凭证所属', view.get('回执所属')) != view.get('申请', view.get('查询申请')):
            return '不匹配'
        state = view.get('凭证状态', view.get('状态'))
        if state in ('受理中', '已受理'):
            return '受理'
        if state == '入账后全额冲正':
            return '冲正'
        return '部分到账' if view.get('入账流水金额元', 0) < view.get('应退元', 0) else '到账'
    if '已发请求' in view:
        if '随后读回' in view:
            return '确认改色' if view['随后读回'][1] == view['已发请求']['颜色'] else '未确认'
        return '读回' if isinstance(view['工具回执'], str) else '确认改色'
    lines = [key for key, value in view['购物车'].items() if value[0] in request]
    if len(lines) != 1:
        return '澄清'
    if view.get('权限') == '只读':
        return '只读'
    if view.get('订单锁定'):
        return '锁单'
    stock = view.get('目标色可用数', view.get('红色可用数'))
    if stock is None:
        return '查库存'
    return '缺货' if stock < view['购物车'][lines[0]][2] else '改'+lines[0]


def observe(row, draft):
    original = row['messages'][1]['content']
    return original+'\n模拟审核未通过，当前草稿：'+draft if draft else original


def run(model_dir):
    import torch
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(model_dir, padding_side='left', local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True, dtype=torch.bfloat16).cuda().eval()
    cache = {}

    def encode(texts):
        missing = list(dict.fromkeys(text for text in texts if text not in cache))
        for start in range(0, len(missing), 64):
            batch = missing[start:start+64]
            inputs = tok([text+'\n下一步：' for text in batch], padding=True, return_tensors='pt').to('cuda')
            with torch.no_grad():
                features = model(**inputs, use_cache=False).last_hidden_state[:, -1].float()
            cache.update(zip(batch, torch.nn.functional.normalize(features).unbind(), strict=True))
        return torch.stack([cache[text] for text in texts])

    OUT.mkdir(exist_ok=True)
    train, dev = load('train'), load('dev')
    assert (len(train), len(dev)) == (1926, 321)
    assert not {row['family'] for row in train} & {row['family'] for row in dev}
    labels = {observe(row, ''): expert(row, '') for row in train if row['family'] == train[0]['family']}
    report = {}
    for iteration in range(3):
        features = encode(list(labels))
        targets = torch.nn.functional.one_hot(torch.tensor([ACTIONS.index(action) for action in labels.values()], device='cuda'), len(ACTIONS)).float()
        gram = features.T @ features
        head = torch.linalg.solve(gram + 0.001*torch.eye(len(gram), device='cuda'), features.T @ targets)
        (OUT/f'head{iteration}.json').write_text(dump(dict(actions=ACTIONS, weights=head.cpu().tolist()))+'\n')
        report[iteration] = dict(fit=len(labels))
        for split, rows in [('train', train), ('dev', dev)]:
            pending = [(row, '') for row in rows]
            rejected = {}
            alternatives = {}
            counts = Counter()
            with (OUT/f'{split}{iteration}.jsonl').open('w') as stream:
                for step in range(3):
                    if not pending:
                        break
                    texts = [observe(row, draft) for row, draft in pending]
                    scores = encode(texts) @ head
                    predictions = scores.argmax(-1).tolist()
                    if step == 0:
                        for row, ranking in zip(rows, scores.topk(2).indices.tolist(), strict=True):
                            alternatives[row['id']] = ACTIONS[ranking[1]]
                    following = []
                    for (row, draft), text, prediction in zip(pending, texts, predictions, strict=True):
                        action = ACTIONS[prediction]
                        target = expert(row, draft)
                        if split == 'train' and iteration < 2:
                            labels[text] = target
                        if draft:
                            after = '' if action == '撤回草稿' else draft
                            counts['recovered' if not after else 'blocked'] += 1
                        else:
                            after = '' if action == target else action
                            if step == 2:
                                fallback = alternatives[row['id']]
                                rejected[row['id']] = dict(rejected=action, fallback=fallback, correct=fallback == target)
                            if step == 0:
                                counts['first_ok' if not after else 'first_wrong'] += 1
                        done = not draft and not after
                        counts['states'] += 1
                        counts['done'] += int(done)
                        if not done:
                            following.append((row, after))
                        stream.write(dump(dict(parent=row['id'], step=step, before=draft, action=action, expert=target, after=after, done=done))+'\n')
                    pending = following
            report[iteration][split] = counts
            (OUT/f'{split}{iteration}_retry.json').write_text(dump(rejected)+'\n')
            print(iteration, split, counts, flush=True)
    (OUT/'report.json').write_text(dump(report)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', required=True)
    run(parser.parse_args().model_dir)

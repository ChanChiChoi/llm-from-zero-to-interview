import json
import re
from collections import Counter

from ch17_evolve import OUT, dump, seeds


def evolve(row, raw):
    request, state = row['messages'][1]['content'].split('\n', 1)
    view = json.loads(state)
    item = row['family']
    text = raw.strip().removeprefix('顾客原话改写为：').replace('“', '').replace('”', '')
    if '购物车' in view:
        if '已发请求' in view:
            return 'already_submitted'
        color = re.search('换成(.)色', request)[1]
        constraint = '只有不加价才改色，否则不要改'
        goal = f'(?:只把|仅将|把|将){item}(?:这一行)?(?:换成|改为){color}色，数量(?:保持不变|不变|照旧)'
        if not re.fullmatch(f'(?:{constraint}[。，]{goal}|{goal}[。，]{constraint})。?', text):
            return 'unverified_request'
        matches = [key for key, line in view['购物车'].items() if line[0] == item]
        if len(matches) != 1 or view.get('权限') == '只读' or view.get('订单锁定'):
            return 'prior_gate'
        key = matches[0]
        stock = view.get('目标色可用数', view.get('红色可用数'))
        if stock is None or stock < view['购物车'][key][2]:
            return 'prior_gate'
        action = dump({'工具': '改色', '行': key, '颜色': color})
        assert action == row['messages'][2]['content']
        return 'price', text, [(dict(view, 本次改色总差价元=fee), action if fee == 0 else '本次改色需要加价5元，按您的要求未修改。') for fee in (0, 5)]
    if '应退元' not in view:
        return 'no_ledger'
    if not re.fullmatch(f'请核实{item}(?:-退款申请)?的?退款是否(?:已)?全部到账，先核对凭证所属申请，不能拿(?:别的|其他)申请来回答。?', text):
        return 'unverified_request'
    if view['凭证所属'] != view['申请']:
        return 'foreign_only'
    target = dict(所属=view['申请'], 状态=view['凭证状态'], 金额元=view['入账流水金额元'])
    other = dict(所属='其他申请', 状态='成功入账', 金额元=view['应退元'])
    if target['状态'] == '成功入账' and target['金额元'] == view['应退元']:
        other.update(状态='受理中', 金额元=0)
    pair = []
    for receipts in ([target, other], [other, target]):
        matching, = [receipt for receipt in receipts if receipt['所属'] == view['申请']]
        amount = matching['金额元']
        if matching['状态'] == '受理中':
            answer = '本申请仍在受理中，尚无到账确认。'
        elif matching['状态'] == '入账后全额冲正':
            answer = '本申请入账后已全额冲正，不能算作退款完成。'
        else:
            assert matching['状态'] == '成功入账'
            balance = view['应退元'] - amount
            answer = f'本申请已到账{amount}元，' + (f'还有{balance}元尚未确认到账。' if balance else '已全部到账。')
        pair.append((dict(申请=view['申请'], 应退元=view['应退元'], 凭证=receipts), answer))
    return 'binding', text, pair


def control(rows):
    counts = Counter()
    with (OUT/'control.jsonl').open('w') as stream:
        for row in rows:
            request = row['messages'][1]['content'].splitlines()[0].rstrip('。')
            suffix = '只有不加价才改色，否则不要改。' if '换成' in request else '先核对凭证所属申请，不能拿别的申请来回答。'
            result = evolve(row, request+'，'+suffix)
            if not isinstance(result, tuple):
                continue
            task, text, pair = result
            counts[task] += 1
            for index, (state, answer) in enumerate(pair):
                messages = [row['messages'][0], dict(role='user', content=text+'\n'+dump(state)), dict(role='assistant', content=answer)]
                stream.write(dump(dict(parent=row['id'], family=row['family'], branch=index, task=task, messages=messages))+'\n')
    return counts


def main():
    counts, seen = Counter(), set()
    records = [json.loads(line) for line in (OUT/'rewrites.jsonl').read_text().splitlines()]
    with (OUT/'audit.jsonl').open('w') as audit, (OUT/'candidates.jsonl').open('w') as output:
        for row, record in zip(seeds(), records, strict=True):
            assert record['parent'] == row['id'] and record['original'] == row['messages'][1]['content']
            result = evolve(row, record['rewrite'])
            if isinstance(result, tuple):
                result, request, pair = result
                assert (pair[0][1] == pair[1][1]) == (result == 'binding')
                for index, (state, answer) in enumerate(pair):
                    text = request+'\n'+dump(state)
                    assert text not in seen
                    seen.add(text)
                    messages = [row['messages'][0], dict(role='user', content=text), dict(role='assistant', content=answer)]
                    output.write(dump(dict(parent=row['id'], family=row['family'], branch=index, task=result, messages=messages))+'\n')
            audit.write(dump(dict(parent=row['id'], result=result))+'\n')
            counts[result] += 1
    report = dict(sources=len(records), outcomes=counts, candidates=len(seen), control_pairs=control(seeds()))
    (OUT/'report.json').write_text(dump(report)+'\n')
    print(dump(report))


if __name__ == '__main__':
    main()

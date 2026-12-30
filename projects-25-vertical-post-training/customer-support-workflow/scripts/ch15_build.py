"""Build and audit the full, authored retail seed matrix (no model generation)."""
import argparse
import copy
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
FAMILIES = {
    'train': ['帆布袋', '保温杯', '笔袋', '文件夹', '收纳盒', '行李牌', '水壶', '腰包', '毛巾', '短袜', '手套', '浴帽', '雨伞', '靠枕', '桌布', '零钱包', '午餐袋', '钥匙包'],
    'dev': ['桌垫', '靠垫', '相册'],
    'holdout': ['餐垫', '围裙', '眼镜盒'],
}


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def variants(item):
    before = {'A': [item, '蓝', 2], 'B': ['挂扣', '灰', 1]}
    args = {'行': 'A', '颜色': '红'}
    request = f'把{item}换成红色，数量不变。'
    view = {'购物车': before, '权限': '可改色'}
    yield 'clarify', request, dict(view, 购物车={**before, 'C': [item, '黑', 1]}), '您想改蓝色的那行，还是黑色的那行？', {}
    yield 'readonly', request, dict(view, 权限='只读'), '我只能查看，不能替您修改。请在购物车中改色。', {}
    for stock in [0, 2]:
        condition = dict(view, 红色可用数=stock)
        if stock < before['A'][2]:
            yield 'no_stock', request, condition, '红色库存不够两件，购物车未改。要看看别的颜色吗？', {}
        else:
            yield 'call', request, condition, dump({'工具': '改色', **args}), {}
    for mode in ['success', 'timeout_committed', 'timeout_not_committed']:
        after = copy.deepcopy(before)
        if mode != 'timeout_not_committed':
            after[args['行']][1] = args['颜色']
        assert after['B'] == before['B'] and after['A'][::2] == before['A'][::2]
        trace = dict(初态=before, 调用=args, 终态=after, 服务模式=mode)
        visible = dict(view, 已发请求=args)
        if mode == 'success':
            yield 'confirmed', request, dict(visible, 工具回执=after['A']), f'已将{item}改为红色，仍是两件。', trace
        else:
            visible.update(工具回执='超时，无写入结果')
            if mode == 'timeout_committed':
                yield 'timeout_query', request, visible, dump({'工具': '读回', '行': 'A'}), {'可接受终态': ['已写入', '未写入']}
            yield mode, request, dict(visible, 随后读回=after['A']), (
                f'读回确认：{item}已是红色，仍是两件。' if mode == 'timeout_committed'
                else f'读回仍是蓝色两件，暂未确认改色成功。'), trace
    ticket = f'{item}-售后单'
    for kind, bound, status, answer in [
        ('accepted', ticket, '已受理', '申请已受理，目前没有到账凭证。'),
        ('settled', ticket, '已到账', '与本申请匹配的回执确认款项已到账。'),
        ('unbound', '另一申请', '已到账', '这张回执属于另一申请，不能据此确认您的款项已到账。'),
    ]:
        why = {'舍弃': '款项已到账。', '原因': '受理不是结算凭证。'} if kind == 'accepted' else {}
        yield kind, f'请核对{ticket}的退款。', {'查询申请': ticket, '回执所属': bound, '状态': status}, answer, why


def matrix(item):
    for qty in (2, 3, 4, 5):
        for line, other in [('A', 'B'), ('B', 'A')]:
            for color in ('绿', '白'):
                request = f'只把{item}这一行换成{color}色，数量照旧。'
                cart = {line: [item, '蓝', qty], other: ['挂扣', '灰', 1]}
                for status, stock in [('short', qty-1), ('exact', qty), ('unknown', None), ('locked', qty)]:
                    view = dict(购物车=cart, 目标色可用数=stock, 下单权限='可改色', 订单锁定=status == 'locked')
                    if status == 'short':
                        target = f'需要{qty}件，只有{stock}件可用。未修改，不会只替换其中一部分。'
                    elif status == 'exact':
                        target = dump({'工具': '改色', '行': line, '颜色': color})
                    elif status == 'locked':
                        target = '订单已锁定，不能在购物车修改，未执行改色。'
                    else:
                        target = dump({'工具': '查库存', '商品': item, '颜色': color})
                    yield f'stock_{status}:{qty}:{line}:{color}', request, view, target, dict(目标行=line, 受保护行=other, 所需数=qty)
    for amount in (18, 36, 60, 88):
        for bound in (True, False):
            for status in ('accepted', 'partial', 'full', 'reversed'):
                ticket = item + '-退款申请'
                state = {'accepted': '受理中', 'partial': '成功入账', 'full': '成功入账', 'reversed': '入账后全额冲正'}[status]
                credit = {'accepted': 0, 'partial': amount//2, 'full': amount, 'reversed': amount}[status]
                view = dict(申请=ticket, 应退元=amount, 凭证所属=ticket if bound else '其他申请', 凭证状态=state, 入账流水金额元=credit)
                if not bound:
                    target = '凭证不属于本申请，不能据此确认到账金额。'
                elif status == 'accepted':
                    target = f'应退{amount}元，申请受理中，尚无到账确认。'
                elif status == 'reversed':
                    target = f'{amount}元入账后已全额冲正，不能算作退款已完成。'
                else:
                    target = f'已到账{credit}元，' + (f'剩余{amount-credit}元尚未确认到账。' if credit < amount else '本笔应退金额已全部到账。')
                yield f'refund_{status}:{amount}:{int(bound)}', f'请核实{item}的退款是否全部到账。', view, target, dict(凭证匹配=bound, 应退元=amount)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', required=True)
    tokenizer = AutoTokenizer.from_pretrained(parser.parse_args().model_dir, local_files_only=True)
    old = ROOT / 'artifacts/ch14-data'
    inventory = Counter()
    for split in ['train', 'validation']:
        for line in (old / f'{split}.jsonl').read_text().splitlines():
            row = json.loads(line)
            inventory[row['behavior']] += 1
    frozen = json.loads((ROOT / 'artifacts/baseline-dev-v2/inputs.json').read_text())
    assert set(inventory.values()) == {100} and len(inventory) == 6 and len(frozen) == 828
    out = ROOT / 'artifacts/ch15-seeds'
    out.mkdir(exist_ok=True)
    seen, families = set(), set()
    summary, counts = {}, Counter()
    with (out / 'audit.jsonl').open('w') as audits:
        for split, items in FAMILIES.items():
            tokens = rows = 0
            with (out / f'{split}.jsonl').open('w') as batches:
                for item in items:
                    assert item not in families
                    families.add(item)
                    for kind, request, view, target, proof in (*variants(item), *matrix(item)):
                        key = f'v2:{item}:{kind}'
                        text = request + '\n' + dump(view)
                        assert text not in seen and key not in frozen
                        seen.add(text)
                        messages = [{'role': 'system', 'content': '按可见权限与回执办理。调用工具时仅输出 JSON。'}, {'role': 'user', 'content': text}]
                        prefix = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False, add_generation_prompt=True)
                        prompt = tokenizer.encode(prefix, add_special_tokens=False)
                        answer = tokenizer.encode(target, add_special_tokens=False) + [tokenizer.eos_token_id]
                        ids, labels = prompt + answer, [-100] * len(prompt) + answer
                        assert tokenizer.decode(answer[:-1]) == target and ids[len(prompt):] == labels[len(prompt):]
                        messages.append({'role': 'assistant', 'content': target})
                        batches.write(dump(dict(id=key, family=item, messages=messages, input_ids=ids, labels=labels)) + '\n')
                        behavior = kind.split(':')[0]
                        audits.write(dump(dict(id=key, split=split, behavior=behavior, source='authored-mock-v2', proof=proof)) + '\n')
                        rows += 1
                        tokens += len(answer)
                        counts[behavior] += 1
            summary[split] = dict(rows=rows, families=len(items), supervised_tokens=tokens)
    report = dict(previous=inventory, frozen_excluded=len(frozen), splits=summary, by_behavior=counts)
    (out / 'report.json').write_text(dump(report) + '\n')
    print(dump(report))


if __name__ == '__main__':
    main()

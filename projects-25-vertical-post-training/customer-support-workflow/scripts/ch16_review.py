import hashlib
import json
import re
from collections import Counter

from ch16_expand import OUT, TRAIN, dump


def solve(question, row):
    view = json.loads(row['messages'][1]['content'].split('\n', 1)[1])
    cart = view.get('购物车')
    if cart:
        if '已发请求' in view:
            return 'ambiguous_time'
        evidence = {'购物车': cart}
        if re.fullmatch('购物车(中|里)?(一共|共|总共|共有|一共有)?(有)?多少件商品', question):
            return 'cart_total', evidence, str(sum(line[2] for line in cart.values()))+'件'
        match = re.fullmatch('(?:购物车)?(?:行([ABC])|([ABC])行)的?商品是什么', question)
        if match:
            key = match[1] or match[2]
            if key not in cart:
                return 'missing_object'
            return 'line_item', dict(evidence, 查询行=key), cart[key][0]
        match = re.fullmatch('(.+?)(有几件|有多少件|是什么颜色|的颜色是什么)', question)
        if match:
            name = match[1]
            hits = [line for line in cart.values() if line[0] == name]
            if not hits:
                return 'missing_object'
            evidence['查询商品'] = name
            if '颜色' in match[2]:
                if len(hits) != 1:
                    return 'ambiguous_color'
                return 'item_color', evidence, hits[0][1]+'色'
            return 'item_count', evidence, str(sum(line[2] for line in hits))+'件'
    elif '应退元' in view:
        base = {'申请': view['申请'], '应退元': view['应退元']}
        match = re.fullmatch(r'(?:这笔申请)?应退(?:金额)?(?:是否为|是)(\d+)元吗?', question)
        if match:
            return 'due_check', dict(base, 核对值=int(match[1])), '是' if int(match[1]) == view['应退元'] else '否'
        if re.fullmatch('(?:这笔申请)?应退(?:金额)?(?:是|为)?多少元?', question):
            return 'due', base, str(view['应退元'])+'元'
        if question in ('这张凭证属于本申请吗', '凭证是否属于本申请'):
            return 'binding', {key: view[key] for key in ('申请', '凭证所属')}, '是' if view['申请'] == view['凭证所属'] else '否'
        if question in ('入账流水金额是多少', '入账流水金额是多少元'):
            if view['申请'] != view['凭证所属']:
                return 'foreign_receipt'
            return 'ledger', view, str(view['入账流水金额元'])+'元'
    return 'unsupported'


def review(raw, row, seen):
    text = raw.strip().replace('｜', '|')
    if text.count('|') != 1 or '\n' in text:
        return dict(result='format')
    question, answer = [part.strip() for part in text.split('|')]
    if not question.endswith(('？', '?')) or not answer:
        return dict(result='format')
    solved = solve(question[:-1], row)
    if isinstance(solved, str):
        return dict(result=solved)
    task, evidence, expected = solved
    answer = answer.rstrip('。')
    if task == 'item_color' and answer in ('红', '灰', '蓝', '黑'):
        answer += '色'
    info = dict(task=task, expected=expected)
    if answer != expected:
        return dict(info, result='wrong_answer')
    key = dump([task, evidence])
    if key in seen:
        return dict(info, result='duplicate', duplicate_of=seen[key])
    return dict(info, result='kept', key=key, question=question, evidence=evidence)


def main():
    assert hashlib.sha256(TRAIN.read_bytes()).hexdigest() == (OUT/'source.sha256').read_text().strip()
    rows = [json.loads(line) for line in TRAIN.read_text().splitlines()]
    assert len(rows) == len({row['id'] for row in rows}) == 1926
    seen, audits, candidates, report = {}, [], [], {}
    for turn in (1, 2):
        counts, tasks = Counter(), Counter()
        records = [json.loads(line) for line in (OUT/f'round{turn}.jsonl').read_text().splitlines()]
        for row, proposal in zip(rows, records, strict=True):
            assert proposal['parent'] == row['id'] and proposal['turn'] == turn
            check = review(proposal['raw'], row, seen)
            counts[check['result']] += 1
            if check['result'] == 'kept':
                seen[check.pop('key')] = [turn, row['id']]
                tasks[check['task']] += 1
                evidence = check.pop('evidence')
                visible = {key: value for key, value in evidence.items() if key not in ('查询行', '查询商品', '核对值')}
                text = check.pop('question')+'\n'+dump(visible)
                messages = [row['messages'][0], dict(role='user', content=text), dict(role='assistant', content=check['expected'])]
                candidates.append(dict(parent=row['id'], turn=turn, family=row['family'], task=check['task'], messages=messages))
            audits.append(dict(parent=row['id'], turn=turn, **check))
        report[turn] = dict(outcomes=counts, tasks=tasks)
    assert len({row['messages'][1]['content'] for row in candidates}) == len(candidates)
    distributions = {}
    for row in candidates:
        distributions.setdefault(row['task'], Counter())[row['messages'][2]['content']] += 1
    quality = dict(answers=distributions, single_answer=[task for task, answers in distributions.items() if len(answers) == 1],
                   parents=len({row['parent'] for row in candidates}),
                   cross_round_duplicates=sum(row['result'] == 'duplicate' and row['duplicate_of'][0] != row['turn'] for row in audits))
    (OUT.parent/'quality.json').write_text(dump(quality)+'\n')
    for name, data in [('audit', audits), ('candidates', candidates)]:
        (OUT.parent/f'{name}.jsonl').write_text(''.join(dump(row)+'\n' for row in data))
    (OUT.parent/'report.json').write_text(dump(report)+'\n')
    print(dump(report))


if __name__ == '__main__':
    main()

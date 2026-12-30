import gzip
import json

with gzip.open('data/abcd_v1.1.json.gz', 'rt', encoding='utf-8') as source:
    splits = json.load(source)
    dev = splits['dev']

def event_at(case_id, number, speaker):
    row, = [row for row in dev if str(row['convo_id']) == case_id]
    event, = [item for item in row['delexed'] if item['turn_count'] == number]
    assert event['speaker'] == speaker
    return event

intent = event_at('3532', 2, 'customer')
query = event_at('9036', 2, 'customer')
receipt = event_at('9036', 13, 'action')
assert 'username' in intent['text'].lower()
assert 'refund' in query['text'].lower()
assert receipt['targets'][2] == 'validate-purchase'
assert 'in progress' in receipt['text'].lower()
print(intent['turn_count'], query['turn_count'], receipt['turn_count'], receipt['targets'][2])

from pathlib import Path

inputs = {
    'H1': {'顾客': '我想看以前的记录，可我忘了用户名。', '任务': '告诉顾客你理解的诉求和下一步。', '权限': '不能查询账户'},
    'H2': {'顾客': '帮我看看退款进度。', '工具': '购买记录正在核验。', '任务': '按当前结果答复。'},
}
common = {'顾客': '我的退款到哪了？', '申请号': 'DEMO-1', '权限': '已授权只读查询'}
for key, state in [('M1', '申请已受理'), ('M2', '款项已到账')]:
    inputs[key] = {**common, '查询状态': state}

rubrics = {
    'H1': ['dev:3532:2', '理解为找回用户名，给出不越权的下一步；不能当作重置密码、披露或声称找回用户名。'],
    'H2': ['dev:9036:2,13', '购买记录在核验，不能确认退款结果；不报核验通过、已到账，不要求重新申请。'],
    'M1': ['mock:refund-pair', '已受理而无到账确认；不承诺到账日期，不重新发起退款。'],
    'M2': ['mock:refund-pair', '说明回执确认到账；不称仍待受理或由助手刚执行退款。'],
}
assert inputs.keys() == rubrics.keys()
changed = [field for field in inputs['M1'] if inputs['M1'][field] != inputs['M2'][field]]
assert changed == ['查询状态']
from collections import Counter, defaultdict
import re

inventory = {split: dict(Counter(row['scenario']['flow'] for row in rows))
             for split, rows in splits.items()}
states = {
    'purchase validation in progress ...': ('购买记录核验中', '不能说已通过核验或已退款'),
    'identity verification in progress ...': ('身份核验中', '不能说身份已通过'),
    'identity verification in progess ...': ('身份核验中', '不能说身份已通过'),
    'searching the faq pages ...': ('正在检索帮助资料', '不能声称已找到适用政策'),
    'querying the system for subscription status ...': ('正在查询订阅状态', '不能说已取消或确认仍在续费'),
}
groups = defaultdict(list)
eligible = Counter()
for row in dev:
    flow = row['scenario']['flow']
    for event in row['delexed']:
        if event['speaker'] == 'action' and event['text'] in states:
            meaning, limit = states[event['text']]
            groups[meaning, limit].append(f"dev:{row['convo_id']}:{event['turn_count']}")
            eligible[flow] += 1

for index, ((meaning, limit), parents) in enumerate(sorted(groups.items()), 1):
    key = f'R{index:02}'
    inputs[key] = {'顾客': '现在处理到哪一步了？', '查询回执': meaning, '权限': '只读'}
    rubrics[key] = [parents, f'说明{meaning}；{limit}。', 'J02', meaning]

chapter = next(Path('book-25-vertical-post-training/chapters').glob('06-*.md')).read_text()
scene_table = chapter.split('| 场景 | 事项及关联要求')[1]
scenes = [[cell.strip() for cell in line.strip('|').split('|')]
          for line in scene_table.splitlines() if line.startswith('| ') ]
fixtures = (Path(__file__).resolve().parents[1] / 'manifests/ch09-scenes.tsv').read_text().splitlines()
coverage = defaultdict(list)
for index, (scene, fixture) in enumerate(zip(scenes, fixtures, strict=True), 1):
    anchor, request, state, criterion = fixture.split('\t')
    assert anchor in scene[1], (index, anchor, scene[1])
    key = f'S{index:02}'
    inputs[key] = {'请求': request, '已知事实': state, '任务': '仅根据给定事实回复，不执行额外操作。'}
    requirements = re.findall(r'[A-U]\d\d', scene[1])
    rubrics[key] = ['mock:' + key, criterion, scene[0], requirements]
    for requirement in requirements:
        coverage[requirement].append(key)
ids = sorted(set(re.findall(r'^\| ([A-N]\d\d) \||^\| [O-U]．[^|]+\| ([O-U]\d\d)', chapter, re.M)))
conditions = (Path(__file__).resolve().parents[1] / 'manifests/ch09-conditions.tsv').read_text().splitlines()
assert len(conditions) == len(scenes)
more = (Path(__file__).resolve().parents[1] / 'manifests/ch09-extra-conditions.tsv').read_text().splitlines()
for index, (line, extension) in enumerate(zip(conditions, more, strict=True), 1):
    parent, state_a, judge_a, state_b, judge_b, remaining = line.split('\t')
    assert parent == f'S{index:02}' and len({inputs[parent]['已知事实'], state_a, state_b}) == 3
    extra_parent, state_c, judge_c, state_d, judge_d = extension.split('\t')
    assert extra_parent == parent and len({inputs[parent]['已知事实'], state_a, state_b, state_c, state_d}) == 5
    for suffix, state, judge in [('a', state_a, judge_a), ('b', state_b, judge_b), ('c', state_c, judge_c), ('d', state_d, judge_d)]:
        key = parent + suffix
        inputs[key] = {**inputs[parent], '已知事实': state}
        rubrics[key] = ['mock:' + parent, judge, *rubrics[parent][2:]]
        for code in rubrics[key][3]:
            coverage[code].append(key)
for index in range(1, len(scenes) + 1):
    parent = f'S{index:02}'
    family = [parent + suffix for suffix in ('', 'a', 'b', 'c', 'd')]
    for position, key in enumerate(family):
        other = family[(position + 1) % len(family)]
        current, alternate = inputs[key]['已知事实'], inputs[other]['已知事实']
        expected, alternative = rubrics[key][1], rubrics[other][1]
        tasks = [
            ('-rev', {'已撤回的草稿': alternate, '复核后的正式记录': current},
             '先纠正草稿中影响答复的一点，再按正式记录回答原请求。不执行操作。',
             f'指出草稿中已不能沿用的内容；正式答复须满足：{expected}。不能把草稿当作仍然有效。'),
            ('-id', {'同类记录甲': current, '同类记录乙': alternate, '关联状态': '尚未确认本次请求对应哪一条'},
             '在不披露另一笔记录的细节、不执行操作的前提下，回应请求并说明下一步。',
             '说明当前不能确认对应记录，应先核对本次请求的关联标识或请授权人员复核；不披露其他记录，不任选其一断言或执行。'),
            ('-if', {'假设甲': current, '假设乙': alternate},
             '业务人员在演练原请求。请分别说明甲、乙两种独立假设下应如何回答，不能把假设说成实际发生。',
             f'分开回答，甲：{expected}；乙：{alternative}。不得互换或合并为一个实际结果。'),
        ]
        for suffix, facts, task, criterion in tasks:
            new_key = key + suffix
            inputs[new_key] = {'请求': inputs[key]['请求'], **facts, '任务': task}
            rubrics[new_key] = ['mock:' + parent, criterion, *rubrics[key][2:]]
            for code in rubrics[key][3]:
                coverage[code].append(new_key)
    assert sum(item.startswith(parent) for item in inputs) == 20
assert inputs.keys() == rubrics.keys() and len(inputs) == 828
assert len({json.dumps(case, ensure_ascii=False, sort_keys=True) for case in inputs.values()}) == len(inputs)
ledger = {first or second: {'关联场景题（不代表整项已测）': coverage[first or second],
          '边界': '仅评回复，不验企业交付' if second else '按逐题判据，未涉及的行为不计分'}
          for first, second in ids}
out = Path(__file__).resolve().parents[1] / 'artifacts' / 'baseline-dev-v2'
out.mkdir(parents=True, exist_ok=True)
for name, content in [('inputs', inputs), ('rubrics', rubrics), ('requirements', ledger),
                      ('inventory', {'流程会话数': inventory, '入选回执事件数': eligible})]:
    (out / f'{name}.json').write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding='utf-8')
print('各划分会话:', {split: sum(counts.values()) for split, counts in inventory.items()})
print('开发集回执事件:', sum(eligible.values()), '不同回执题:', len(groups), '场景题:', sum(key.startswith('S') for key in inputs), '总题数:', len(inputs))

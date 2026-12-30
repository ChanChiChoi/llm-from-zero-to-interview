import csv
import hashlib
import json
import re
from pathlib import Path


def write_table(name, header, rows):
    with (out / name).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)


project = Path(__file__).resolve().parents[1]
repo = project.parents[1]
artifacts = project / 'artifacts'
pack = artifacts / 'baseline-dev-v2'
run = artifacts / 'ch10-baselines'
out = artifacts / 'ch11-handoff'
out.mkdir(exist_ok=True)
chapter = next((repo / 'book-25-vertical-post-training/chapters').glob('06-*.md'))
sections = chapter.read_text().split('\n## 6.')


def table(number):
    section, = [text for text in sections if text.startswith(f'{number} ')]
    return [[cell.strip() for cell in line.strip('|').split('|')]
            for line in section.splitlines() if line.startswith('| ')][1:]


inputs = json.loads((pack / 'inputs.json').read_text())
rubrics = json.loads((pack / 'rubrics.json').read_text())
answers = [json.loads(line) for line in (run / 'answers.jsonl').read_text().splitlines()]
with (run / 'review.tsv').open() as stream:
    reviews = list(csv.DictReader(stream, delimiter='\t'))
assert [row['id'] for row in answers] == [row['题号'] for row in reviews] == list(inputs)
assert inputs.keys() == rubrics.keys()
assert hashlib.sha256((pack / 'inputs.json').read_bytes()).hexdigest() == json.loads((run / 'run.json').read_text())['inputs_sha256']
by_id = {row['题号']: row for row in reviews}
links = {key: value['关联场景题（不代表整项已测）'] for key, value in
         json.loads((pack / 'requirements.json').read_text()).items()}
for code, keys in {'A01': ['H1'], 'F01': ['H2', 'M1', 'M2'],
                   'J02': ['R01', 'R02', 'R03', 'R04']}.items():
    links[code].extend(keys)


def marked(keys):
    return '；'.join(f"{key}：{by_id[key]['模型']}" for key in keys) or '无关联题'


capabilities = [(code, name, marked(links[code]), standard) for code, name, standard in table(2)]
enterprise = [(name, work, marked(links[work.split()[0]]), evidence)
              for name, work, evidence in table(3)]
scenes = []
for index, (scene, issue, behavior, owner) in enumerate(table(4), 1):
    family = [key for key in inputs if key.startswith(f'S{index:02}')]
    assert len(family) == 20
    for key in family:
        assert rubrics[key][2] == scene and rubrics[key][3] == re.findall(r'[A-U]\d\d', issue)
        row = by_id[key]
        scenes.append((key, scene, issue, inputs[key]['请求'], behavior, row['规则'], row['模型'],
                       row['模型判定依据'], owner))
assert len(scenes) == sum(key.startswith('S') for key in inputs)
write_table('capabilities.tsv', ['编号', '能力', '关联题整题通过（非能力评分）', '原要求'], capabilities)
write_table('enterprise.tsv', ['职责', '交付', '关联回复题（非企业验收）', '另需验收的证据'], enterprise)
write_table('scenes.tsv', ['题号', '场景', '事项', '请求', '助手职责', '规则通过', '模型通过', '判定依据', '外部依据与职责'], scenes)
files = [chapter, Path(__file__), project / 'scripts/ch10_run_baselines.py', *sorted(pack.glob('*.json')),
         run / 'answers.jsonl', run / 'review.tsv', run / 'run.json']
(out / 'sources.sha256').write_text(''.join(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(repo)}\n' for path in files))
print(f'模型能力 {len(capabilities)} 行；企业职责 {len(enterprise)} 行；业务事项 {len(table(4))} 项，场景题 {len(scenes)} 行')
print(f'场景回复通过 {sum(row[6] == "是" for row in scenes)}/{len(scenes)}；无关联题的能力 {sum(row[2] == "无关联题" for row in capabilities)} 项')

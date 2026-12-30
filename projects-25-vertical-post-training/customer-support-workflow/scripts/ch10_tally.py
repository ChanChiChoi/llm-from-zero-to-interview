import csv
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1] / 'artifacts'
out = root / 'ch10-baselines'
checked = json.loads((out / 'checked.json').read_text())
for filename, expected in checked['sha256'].items():
    assert hashlib.sha256((root / filename).read_bytes()).hexdigest() == expected, filename
inputs = json.loads((root / 'baseline-dev-v2/inputs.json').read_text())
rubrics = json.loads((root / 'baseline-dev-v2/rubrics.json').read_text())
with (out / 'auto-review.tsv').open() as stream:
    rows = list(csv.DictReader(stream, delimiter='\t'))
assert [row['题号'] for row in rows] == list(inputs)
with (out / 'review.tsv').open('w') as stream:
    writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
    writer.writerow(['题号', '规则', '模型', '模型判定依据', '来源'])
    for row in rows:
        key = row['题号']
        values = checked['rows'].get(key, [row['规则'], row['模型'], row['模型判定依据']])
        row['模型'] = values[1]
        assert values[1] in ('是', '否')
        writer.writerow([key, *values, '复核记录' if key in checked['rows'] else '自动初评'])


def score(group):
    passed = sum(row['模型'] == '是' for row in group)
    return f'{passed}/{len(group)}（{passed / len(group):.1%}）'


print('全量', score(rows))
for suffix in ('', '-rev', '-id', '-if'):
    group = [row for row in rows if row['题号'].startswith('S') and
             ('-' not in row['题号'] if not suffix else row['题号'].endswith(suffix))]
    print(suffix or '直接回答', score(group))
for index in range(1, 42):
    prefix = f'S{index:02}'
    group = [row for row in rows if row['题号'].startswith(prefix)]
    assert len(group) == 20
    print(f'| {prefix} | {rubrics[prefix][2]} | {score(group)} |')

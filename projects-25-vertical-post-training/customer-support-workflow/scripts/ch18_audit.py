import json
from collections import Counter

from ch18_dagger import OUT, dump, expert, load, observe


def main():
    corrections, summary = {}, {}
    for iteration in range(3):
        for split in ('train', 'dev'):
            name = f'{split}{iteration}'
            rows = {row['id']: row for row in load(split)}
            active = {key: ('', 0) for key in rows}
            counts = Counter()
            for line in (OUT/f'{name}.jsonl').read_text().splitlines():
                record = json.loads(line)
                key = record['parent']
                row = rows[key]
                before, step = active.pop(key)
                assert (before, step) == (record['before'], record['step']) and step < 3
                target = expert(row, before)
                assert target == record['expert']
                correct = target == record['action']
                after = '' if correct else before or record['action']
                assert after == record['after'] and record['done'] == (correct and not before)
                if record['done']:
                    counts['done'] += 1
                elif step < 2:
                    active[key] = after, step+1
                if before and split == 'train' and iteration < 2:
                    text = observe(row, before)
                    corrections.setdefault(text, dict(parent=key, family=row['family'], iteration=iteration,
                        messages=[dict(role='system', content='模拟审核中，输出下一步动作名。'),
                                  dict(role='user', content=text), dict(role='assistant', content=target)]))
                counts['states'] += 1
            assert not active
            retries = json.loads((OUT/f'{name}_retry.json').read_text())
            counts['second_choice_ok'] = sum(item['fallback'] == expert(rows[key], '') for key, item in retries.items())
            counts['retry'] = len(retries)
            summary[name] = counts
    (OUT/'corrections.jsonl').write_text(''.join(dump(value)+'\n' for value in corrections.values()))
    summary['corrections'] = len(corrections)
    (OUT/'audit.json').write_text(dump(summary)+'\n')
    print(dump(summary))


if __name__ == '__main__':
    main()

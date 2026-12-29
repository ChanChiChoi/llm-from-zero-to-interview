import gzip
import json
from collections import Counter

with gzip.open('data/abcd_v1.1.json.gz', 'rt', encoding='utf-8') as source:
    splits = json.load(source)

record = splits['dev'][0]
print(record['convo_id'], record['scenario']['flow'], record['scenario']['subflow'])
print(len(record['original']), len(record['delexed']))
print(Counter(event['speaker'] for event in record['delexed']))
for event in record['delexed']:
    print(event['turn_count'], event['speaker'])

first_event = record['delexed'][0]
print(first_event['turn_count'], len(first_event['candidates']), first_event['candidates'][:4])

from math import ceil
from statistics import median

lengths = sorted(len(row['delexed']) for rows in splits.values() for row in rows)
print(len(lengths), lengths[0], median(lengths), lengths[ceil(0.9 * len(lengths)) - 1], lengths[-1])

flows = Counter()
for split, conversations in splits.items():
    roles = Counter(event['speaker'] for conversation in conversations
                    for event in conversation['delexed'])
    print(split, len(conversations), roles['customer'], roles['agent'], roles['action'])
    flows.update(conversation['scenario']['flow'] for conversation in conversations)
print(flows.most_common())

import gzip
import json
from collections import Counter

with gzip.open('data/abcd_v1.1.json.gz', 'rt', encoding='utf-8') as stream:
    dev = json.load(stream)['dev']

def cases(label):
    return [row for row in dev if row['scenario']['subflow'] == label]

def actions(row):
    return [event for event in row['delexed'] if event['speaker'] == 'action']

refunds = cases('refund_status')
refund = refunds[0]
print(len(refunds), refund['convo_id'])
for event in actions(refund):
    print(event['turn_count'], event['targets'][2])

seen_in = Counter()
for row in refunds:
    seen_in.update({event['targets'][2] for event in actions(row)})
for name in ('pull-up-account', 'validate-purchase', 'update-order'):
    print(name, seen_in[name])

print('有通知动作的退款会话：', seen_in['notify-team'])
keys = {key for row in dev for event in row['delexed'] for key in event}
print(sorted(keys))

for row in refunds:
    for event in actions(row):
        if event['targets'][2] == 'notify-team':
            print(row['convo_id'], event['turn_count'], event['targets'][2])

carts = cases('shopping_cart')
cart = carts[0]
request, = [event for event in cart['delexed']
            if event['turn_count'] == 3 and event['speaker'] == 'customer']
print(len(carts), cart['convo_id'], request['turn_count'])
print([(event['turn_count'], event['targets'][2]) for event in actions(cart)])

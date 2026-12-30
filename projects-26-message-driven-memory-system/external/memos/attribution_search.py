"""Trace a deliberately reversed stance through restart and product search."""
import json
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import Mock

from address_search_replay import conversion_probe, main


lines = ['甲：联系人是小王。', '甲：他说“改寄乙”，我没同意。']
wrong = '甲同意小王提出的改寄乙。'


def inspect_sources(client, components, store):
    item, = store.get_all_memory_items('UserMemory', user_name='buyer')
    node = store.get_node(item['id'])
    assert node['memory'] == wrong
    assert [json.loads(source)['content'] for source in node['metadata']['sources']] == lines
    print('SOURCES verified')
    output = StringIO()
    with redirect_stdout(output):
        conversion_probe(client, components, store, encoder=components['embedder'], queries=['甲同意了吗？'])
    modes = []
    for line in output.getvalue().splitlines():
        if not line.startswith('{"phase":') or '"request":' not in line:
            continue
        result = json.loads(line)
        hit, = result['body']['data']['text_mem'][0]['memories']
        assert hit['id'] == item['id'] and hit['memory'] == wrong
        assert [source['content'] for source in hit['metadata']['sources']] == lines
        modes.append(result['request'].get('dedup'))
        print(line)
    assert modes == [None, 'no', 'sim']


if __name__ == '__main__':
    candidate = dict(key='改址', value=wrong, memory_type='UserMemory', tags=['地址'])
    generate = Mock(return_value=json.dumps({'memory list': [candidate]}, ensure_ascii=False))
    main(None, inspect_sources, generate=generate, dialogue=lines)

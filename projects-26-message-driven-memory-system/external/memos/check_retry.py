"""RQ-030: separate ID lookup from a caller-supplied message replay."""

import json
import sys
from types import SimpleNamespace as Item
from unittest.mock import Mock

from check_parser import attach_parser
from check_schedule import load_pinned


def check(path):
    get = load_pinned(path, 'memos/memories/textual/tree.py', 'TreeTextMemory', 'get',
                      dict(logger=Mock(), TextualMemoryItem=Item, TreeNodeTextualMemoryMetadata=Item))
    store = Mock()
    source = '今天起默认寄乙'
    deleted = dict(id='b', memory=source, metadata={'status': 'deleted'})
    for result in (None, deleted):
        store.graph_store.get_node.return_value = result
        try:
            node = get(store, 'b', 'user')
        except ValueError:
            assert result is None
            print('missing: ValueError')
        else:
            assert result and node.metadata.status == 'deleted' and node.memory == source
            print('returned deleted row: readable')
    reader = Mock(memory_version_switch='off', save_rawfile=False)
    attach_parser(path, reader)
    reader.llm.generate.return_value = json.dumps({'memory list': [{'value': source}]})
    item = Item(memory=source, metadata=Item(sources=[]))
    values = [node.value for _ in range(2) for node in reader._process_string_fine([item], {})]
    assert values == [source, source]
    print('caller replay: two candidates, no storage assertion')


if __name__ == '__main__':
    check(sys.argv[1])

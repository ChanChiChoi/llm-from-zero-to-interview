"""Compare information retained by five fixed-release input components."""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

from check_components import PINS, load


def turns(sender='甲', stance='没同意', person='小王'):
    return [dict(role='user', sender_id=sender, timestamp=1000 + index, content=text)
            for index, text in enumerate([f'联系人是{person}。', f'他说“改寄乙”，我{stance}。'])]


def compare(name, transform, expected):
    original = transform(turns())
    changed = tuple(transform(case) != original for case in
                    (turns(sender='丙'), turns(stance='同意'), turns(person='小李')))
    print(name, changed)
    assert changed == expected


def run(utils, memos, hindsight, everos, cognee):
    source = Path(utils).read_bytes()
    assert hashlib.sha256(source).hexdigest() == 'f1dcbfcb0261de5717755ef41c0b9db35939d42056a4e06cdfca37650c0eb1f9'
    parse = load(SimpleNamespace(read=lambda _: source), 'mem0/memory/utils.py', ['parse_messages']).parse_messages
    compare('mem0', parse, (False, True, True))
    pins = dict(PINS, memos='afba86729b86fca23010c6f1b467ed28c02948268d37373349baa514654a261a')
    for name, filename in zip(('memos', 'hindsight', 'everos', 'cognee'), (memos, hindsight, everos, cognee)):
        assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == pins[name]
    with ZipFile(memos) as package:
        path = 'memos/mem_reader/simple_struct.py'
        method, = [node for node in ast.walk(ast.parse(package.read(path)))
                   if isinstance(node, ast.FunctionDef) and node.name == '_iter_chat_windows']
        namespace = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), path, 'exec'), namespace)
        def windows(rows, budget=500, overlap=0):
            return list(namespace['_iter_chat_windows'](SimpleNamespace(_count_tokens=len), rows, budget, overlap))
        compare('memos', windows, (False, True, True))
        assert len(windows(turns(), 22)) == 2
        compare('memos-last', lambda rows: windows(rows, 22)[-1], (False, True, False))
        compare('memos-overlap', lambda rows: windows(rows, 22, 16)[-1], (False, True, True))
    with ZipFile(hindsight) as package:
        chunks = load(package, 'hindsight_api/engine/retain/fact_extraction.py',
                      ['_iter_conversation_chunks'], json=json)._iter_conversation_chunks
        compare('hindsight', lambda rows: list(chunks(rows, 500, 500)), (True, True, True))
        assert len(list(chunks(turns(), 120, 120))) == 2
        compare('hindsight-last', lambda rows: list(chunks(rows, 120, 120))[-1], (True, True, False))
    with ZipFile(everos) as package:
        ids = load(package, 'everos/memory/extract/ingest/id_gen.py', None).message_ids
        compare('everos-ids', lambda rows: ids('s', rows), (True, True, True))
        compare('everos-last-id', lambda rows: ids('s', rows)[-1], (True, True, False))
        merge = load(package, 'everos/memory/extract/boundary/messages.py',
                     ['merge_dedupe_sort']).merge_dedupe_sort
        cancel = SimpleNamespace(message_id='cancel', timestamp=2)
        plan = SimpleNamespace(message_id='plan', timestamp=1)
        assert merge([cancel], [plan, plan]) == [plan, cancel]
        plan.timestamp = 2
        assert merge([cancel], [plan]) == [cancel, plan]
        print('everos: late arrival reordered; timestamp tie follows arrival')
    with ZipFile(cognee) as package:
        convert = load(package, 'cognee/api/v1/remember/remember.py', ['_data_to_text'])._data_to_text
        compare('cognee-dicts', convert, (False, False, False))
        compare('cognee-text', lambda rows: convert([row['sender_id'] + '：' + row['content'] for row in rows]),
                (True, True, True))


if __name__ == '__main__':
    if not __debug__ or len(sys.argv) != 6:
        raise SystemExit('python3 check_attribution.py mem0/memory/utils.py MEMOS.whl HINDSIGHT.whl EVEROS.whl COGNEE.whl')
    run(*sys.argv[1:])

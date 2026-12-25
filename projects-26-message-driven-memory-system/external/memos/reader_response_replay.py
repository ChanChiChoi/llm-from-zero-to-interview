"""Replay captured raw answers and two controls at the native Reader boundary."""
import json
import sys
from pathlib import Path
from unittest.mock import Mock

from reader_model import memos, reader_for


def main(capture, output):
    assert memos.__version__ == '2.0.33'
    rows = [json.loads(line) for line in Path(capture).read_text().splitlines()]
    assert [row['text'] for row in rows] == ['默认寄到甲地', '从今天起默认寄到乙地', '这单临时寄到丙地']
    generator = Mock()
    reader = reader_for(generator)
    observations = []
    for row in rows:
        text = row['text']
        positive = dict(key='地址', value=text, memory_type='UserMemory', tags=['地址'])
        for label, raw in [('captured', row['raw']), ('empty', '{"memory list":[]}'),
                           ('positive', json.dumps({'memory list': [positive]}, ensure_ascii=False))]:
            generator.generate.reset_mock()
            generator.generate.return_value = raw
            groups = reader.get_memory([[dict(role='user', content=text)]], type='chat',
                info=dict(user_id='buyer', session_id='case'), mode='fine', user_name='buyer')
            observations.append(dict(text=text, case=label, calls=generator.generate.call_count,
                                     candidates=[node.memory for group in groups for node in group]))
    Path(output).write_text('\n'.join(json.dumps(row, ensure_ascii=False) for row in observations) + '\n')


if __name__ == '__main__':
    main(*sys.argv[1:])

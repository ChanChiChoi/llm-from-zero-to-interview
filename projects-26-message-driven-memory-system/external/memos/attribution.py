"""Check attribution at the native fine Reader boundary, not model accuracy."""
import json
import sys
from unittest.mock import Mock

from reader_model import memos, reader_for


def main():
    assert memos.__version__ == '2.0.33'
    model = Mock()
    reader = reader_for(model)
    for context in ['甲：联系人是小王。', '甲：联系人是小王和小李。', '']:
        for stance in ['没同意', '同意']:
            lines = [line for line in (context, f'甲：他说“改寄乙”，我{stance}。') if line]
            for value in ['用户说“改址”', '甲同意小王提出的改寄乙。']:
                model.reset_mock()
                candidate = dict(key='改址', value=value, memory_type='UserMemory', tags=['地址'])
                model.generate.return_value = json.dumps({'memory list': [candidate]}, ensure_ascii=False)
                groups = reader.get_memory([[dict(role='user', content=line) for line in lines]],
                    type='chat', info=dict(user_id='buyer', session_id='case'), mode='fine', user_name='甲')
                nodes = [node for group in groups for node in group]
                prompt = json.dumps(model.generate.call_args_list[0].args, ensure_ascii=False)
                assert all(line in prompt for line in lines)
                if '--capture' in sys.argv:
                    print(json.dumps(dict(text='\n'.join(lines), messages=model.generate.call_args_list[0].args[0]), ensure_ascii=False))
                    break
                assert [node.memory for node in nodes] == [value]
                assert [source.content for source in nodes[0].metadata.sources] == lines
                print('PASS', lines, value)


if __name__ == '__main__':
    main()

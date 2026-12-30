"""Probe attribution instructions and verbatim collapse in hindsight-api-slim 1.4.1."""
from __future__ import annotations

import ast
import hashlib
import json
import sys
import textwrap
from typing import cast
from pathlib import Path
from types import SimpleNamespace as Row
from zipfile import ZipFile


def main(wheel):
    assert hashlib.sha256(wheel.read_bytes()).hexdigest() == 'adcb80f7d28a234daa027c2b308b9200ad6b665b67d83d2b8600a95692160ebb'
    path = 'hindsight_api/engine/retain/fact_extraction.py'
    with ZipFile(wheel) as package:
        tree = ast.parse(package.read(path))
        engine = package.read('hindsight_api/engine/memory_engine.py').decode().splitlines()
    budget_loop = textwrap.dedent('\n'.join(engine[11668:11691]))
    assert budget_loop.startswith('for chunk_id in chunk_ids_ordered:')
    tree.body = [node for node in tree.body if
                 (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                  and node.targets[0].id == '_SOURCE_SECTION') or
                 (isinstance(node, ast.FunctionDef) and node.name == '_collapse_to_verbatim')]
    env = {'attachment_content': Row(describe_placeholders=str, iter_placeholder_ids=lambda text: [])}
    exec(compile(tree, path, 'exec'), env)
    for stance in ['没同意', '同意']:
        text = f'甲：联系人是小王。\n甲：他说“改寄乙”，我{stance}。'
        chunk = Row(chunk_index=0, chunk_text=text)
        facts = [Row(chunk_index=0, fact_text='提过改寄', entities=[name], attachment_ids=[])
                 for name in ['甲', '小王']]
        collapse = env['_collapse_to_verbatim']
        merged = collapse(facts, [chunk])
        assert len(merged) == 1 and merged[0].fact_text == text and merged[0].entities == ['甲', '小王']
        assert collapse([], [chunk]) == []
        for budget in (0, len(text) - len(stance) - 1, len(text)):
            output = {}
            exec(budget_loop, dict(chunk_ids_ordered=['c'], chunks_lookup={'c': vars(chunk)},
                 chunks_dict=output, cast=cast, count_tokens=len, total_chunk_tokens=0,
                 request=Row(max_chunk_tokens=budget), ChunkInfo=Row,
                 truncate_to_tokens=lambda value, size: Row(text=value[:size])))
            if budget:
                assert output['c'].chunk_text == text[:budget]
                assert output['c'].truncated == (budget < len(text))
            else:
                assert not output
        for mode, rule in [('base', ''), ('source', env['_SOURCE_SECTION'])]:
            messages = [{'role': 'system', 'content': rule + '从对话中提取一条独立的中文事实，只输出一句话。'},
                        {'role': 'user', 'content': 'Context: 用户是甲。\n' + text}]
            print(json.dumps(dict(text=mode + stance, messages=messages), ensure_ascii=False))


if __name__ == '__main__' and __debug__:
    main(Path(sys.argv[1]))

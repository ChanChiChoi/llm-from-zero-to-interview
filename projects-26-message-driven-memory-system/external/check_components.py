"""Run fixed-release component probes without installing the frameworks."""

from __future__ import annotations

import ast
import hashlib
import io
import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import SimpleNamespace as Item
from zipfile import ZipFile


PINS = {
    'hindsight': 'adcb80f7d28a234daa027c2b308b9200ad6b665b67d83d2b8600a95692160ebb',
    'everos': '7dbd6913cb37f40daf897e550daa6f301aabc55c655b4c15cf166e3e8b8c8ad9',
    'cognee': '26d1974e2e7747ae9ce9557a0c1ccc0e9ca793aa5cca9579994b0ad0483119fc',
}
ADDRESS = ['默认寄甲', '今天起默认寄乙', '这单临时寄丙']


def load(package, path, names, **env):
    source = package.read(path).decode()
    if names == ['merge_dedupe_sort']:
        source = source[source.index('def merge_dedupe_sort('):source.index('class Segmentation(')]
    tree = ast.parse(source)
    if names:
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(tree, path, 'exec'), env)
    return Item(**env)


@dataclass
class Hit:
    id: str
    similarity: float | None = None
    bm25_score: float | None = None


def hindsight(package):
    fusion = load(package, 'hindsight_api/engine/search/fusion.py',
                  ['_merge_retrieval', 'reciprocal_rank_fusion', 'cap_per_source'],
                  fields=fields, replace=replace, RetrievalResult=Hit, ArmScores=Item, MergedCandidate=Item)
    old, current, temporary = map(Hit, ADDRESS)
    for cap, expected in [(0, ADDRESS), (1, ADDRESS[:1])]:
        arms = [fusion.cap_per_source(arm, cap) for arm in [[old, current], [old, temporary]]]
        results = fusion.reciprocal_rank_fusion(arms)
        assert [row.retrieval.id for row in results] == expected
        assert results[0].rrf_score == 2 / 61
        print('hindsight', cap, expected)


def everos(package):
    generate = load(package, 'everos/memory/extract/ingest/id_gen.py', None).message_ids
    merge = load(package, 'everos/memory/extract/boundary/messages.py', ['merge_dedupe_sort']).merge_dedupe_sort
    messages = [dict(role='user', sender_id='u', timestamp=1000, content=text) for text in ADDRESS]
    ids = generate('s', messages)
    rows = [Item(message_id=key, timestamp=1000, text=text) for key, text in zip(ids, ADDRESS)]
    assert [row.text for row in merge(rows[:1], rows)] == ADDRESS
    assert generate('s', messages[::-1]) == ids[::-1]
    together = generate('s', messages[:1] * 2)
    split = generate('s', messages[:1]) * 2
    assert len(set(together)) == 2 and len(set(split)) == 1
    print('everos', len(merge(rows, rows)), len(set(together)), len(set(split)))


def cognee(package):
    convert = load(package, 'cognee/api/v1/remember/remember.py', ['_data_to_text'])._data_to_text
    messages = [dict(role='user', content=text) for text in ADDRESS]
    assert convert(messages) == '\n\n'.join(['[dict]'] * 3)
    assert convert(ADDRESS) == '\n\n'.join(ADDRESS)
    print('cognee', convert(messages).split(), convert(ADDRESS).split())


if __name__ == '__main__':
    if not __debug__ or len(sys.argv) != 4:
        raise SystemExit('python3 check_components.py HINDSIGHT.whl EVEROS.whl COGNEE.whl')
    for probe, filename in zip((hindsight, everos, cognee), sys.argv[1:]):
        data = Path(filename).read_bytes()
        if hashlib.sha256(data).hexdigest() != PINS[probe.__name__]:
            raise ValueError(filename)
        with ZipFile(io.BytesIO(data)) as package:
            probe(package)

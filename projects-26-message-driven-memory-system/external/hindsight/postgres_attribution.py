"""Replay fixed Hindsight facts through PostgreSQL in a disposable cluster."""
from __future__ import annotations

import ast
import asyncio
import hashlib
import re
import sys
from contextlib import closing, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import pgserver
import psycopg2
from psycopg2.extras import RealDictCursor


class Connection:
    def __init__(self, db):
        self.db = db

    async def fetch(self, sql, *args):
        params = [args[int(index) - 1] for index in re.findall(r'\$(\d+)', sql)]
        with self.db.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(re.sub(r'\$\d+', '%s', sql), params)
            return cursor.fetchall()


def load(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == 'adcb80f7d28a234daa027c2b308b9200ad6b665b67d83d2b8600a95692160ebb'
    env = dict(get_config=SimpleNamespace, pg_search_vector_expr=lambda config: None,
               acquire_with_retry=nullcontext)
    with ZipFile(path) as wheel:
        for source, names in [('db/ops_postgresql.py', {'bulk_upsert_chunks', 'insert_facts_batch'}),
                              ('memories/pg/documents.py', {'recall_chunks'})]:
            tree = ast.parse(wheel.read('hindsight_api/engine/' + source))
            tree.body = [node for node in ast.walk(tree)
                         if isinstance(node, ast.AsyncFunctionDef) and node.name in names]
            for method in tree.body:
                method.body = [item for item in method.body if not isinstance(item, ast.ImportFrom)]
            exec(compile(tree, source, 'exec'), env)
    return SimpleNamespace(**env)


async def replay(api, uri):
    texts = {key: f'甲：联系人是小王。\n甲：他说“改寄乙”，我{stance}。'
             for key, stance in [('a', '没同意'), ('b', '同意')]}
    fact = '用户说“改址”'
    ops = SimpleNamespace(_get_mu_table=lambda: 'memory_units')
    with closing(psycopg2.connect(uri)) as db, db:
        with db.cursor() as cursor:
            cursor.execute('''CREATE EXTENSION vector;
                CREATE TABLE chunks(chunk_id text PRIMARY KEY, document_id text, bank_id text,
                    chunk_text text, chunk_index int, content_hash text);
                CREATE TABLE memory_units(id uuid DEFAULT gen_random_uuid() PRIMARY KEY,
                    bank_id text, text text, embedding vector(2), event_date timestamptz,
                    occurred_start timestamptz, occurred_end timestamptz, mentioned_at timestamptz,
                    context text, fact_type text, metadata jsonb, chunk_id text, document_id text,
                    tags text[], observation_scopes jsonb, text_signals text, attachment_ids text[])''')
        conn = Connection(db)
        docs = ['doc-a', 'doc-b']
        await api.bulk_upsert_chunks(ops, conn, 'chunks', list(texts), docs, ['bank'] * 2,
                                     list(texts.values()), [0, 0],
                                     [hashlib.sha256(text.encode()).hexdigest() for text in texts.values()])
        ids = await api.insert_facts_batch(ops, conn, 'bank', [fact] * 2, ['[1,0]'] * 2,
                                           *([[None, None]] * 4), ['用户是甲。'] * 2, ['world'] * 2,
                                           ['{}'] * 2, list(texts), docs, ['[]'] * 2,
                                           [None] * 2, [None] * 2, ['[]'] * 2)
    with closing(psycopg2.connect(uri)) as db:
        conn = Connection(db)
        rows = await conn.fetch('''SELECT id::text, text, chunk_id, document_id,
            embedding <=> $1::vector AS distance FROM memory_units WHERE bank_id=$2
            ORDER BY distance, document_id DESC LIMIT 2''', '[1,0]', 'bank')
        assert len(rows) == len(set(ids)) == 2 and {row['id'] for row in rows} == set(ids)
        assert {row['chunk_id'] for row in rows} == set(texts)
        chunks = await api.recall_chunks(backend=conn, fq_table=str,
                                         chunk_ids=[row['chunk_id'] for row in rows] + ['missing'])
        assert set(chunks) == set(texts)
        for row in rows:
            key = row['chunk_id']
            assert row['distance'] == 0 and row['text'] == fact
            assert row['document_id'] == chunks[key]['document_id'] == 'doc-' + key
            assert chunks[key]['chunk_text'] == texts[key]
            print(row, chunks[key]['chunk_text'])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    api = load(Path(sys.argv[1]))
    with TemporaryDirectory() as directory:
        server = pgserver.get_server(directory)
        try:
            asyncio.run(replay(api, server.get_uri()))
        finally:
            server.cleanup()

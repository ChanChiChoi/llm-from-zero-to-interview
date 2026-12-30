"""Replay three writes per database; report storage, not semantic retrieval."""
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from api_response_replay import FastAPI, TestClient, PostgresGraphDB, handlers, memos, open_store, reader_for, tree_for


def snapshot(store):
    return sorted((row['id'], row['memory'], row['metadata']['status'])
                  for scope in ('UserMemory', 'LongTermMemory')
                  for row in store.get_all_memory_items(scope, user_name='buyer'))


def identity(store):
    connection = store.pool.getconn()
    try:
        with connection, connection.cursor() as cursor:
            cursor.execute("""SELECT system_identifier, pg_postmaster_start_time()::text,
                current_setting('server_version'), extversion FROM pg_control_system()
                CROSS JOIN pg_extension WHERE extname='vector'""")
            return cursor.fetchone()
    finally:
        store.pool.putconn(connection)


def probe(store, receipts):
    results = []
    for limit in (3, 1):
        hits = store.search_by_embedding([1., 0., 0.], top_k=limit, user_name='buyer',
                                         scope='UserMemory')
        results.append(dict(limit=limit, hits=hits))
        assert len(hits) == min(limit, len(receipts)), results
        assert all(hit['id'] in receipts and hit['score'] == 1 for hit in hits), results
        if limit == 3:
            assert {hit['id'] for hit in hits} == set(receipts)
    return results


def main(capture, search_probe=None, encoder=None, rephrase=False, generate=None, *, dialogue=None):
    assert __debug__ and os.geteuid() != 0 and memos.__version__ == '2.0.33'
    if dialogue:
        assert generate
        rows = [{'text': '\n'.join(dialogue)}]
    else:
        rows = [json.loads(line) for line in Path(capture).read_text().splitlines()]
        assert [row['text'] for row in rows] == ['默认寄到甲地', '从今天起默认寄到乙地', '这单临时寄到丙地']
    components = {name: Mock() for name in ('llm', 'naive_mem_cube', 'mem_reader', 'mem_scheduler',
        'searcher', 'embedder', 'reranker', 'graph_db', 'memory_manager', 'feedback_server',
        'redis_client', 'deepsearch_agent')}
    generator = Mock()
    generator.generate.side_effect = generate
    components['mem_reader'] = reader_for(generator, encoder)
    dimension = encoder.dimension if encoder else 3
    with patch.object(handlers, 'init_server', return_value=components):
        from memos.api.routers.server_router import router
    app = FastAPI()
    app.include_router(router)
    for case in (('scope-replay' if getattr(generate, 'replay', False) else 'live',)
                 if generate else ('captured', 'positive')):
        with tempfile.TemporaryDirectory() as directory, TestClient(app) as client:
            with open_store(PostgresGraphDB, directory, dimension) as store:
                assert not snapshot(store)
                receipts = []
                for row in rows:
                    text = row['text']
                    if rephrase and case == 'positive' and text == '这单临时寄到丙地':
                        text = '本单临时寄到丙地'
                    candidate = dict(key='地址', value=text, memory_type='UserMemory', tags=['地址'])
                    if not generate:
                        generator.generate.return_value = (row['raw'] if case == 'captured' else
                            json.dumps({'memory list': [candidate]}, ensure_ascii=False))
                    generator.generate.reset_mock()
                    components['naive_mem_cube'].text_mem = tree_for(store)
                    prior_ids = {entry[0] for entry in snapshot(store)}
                    response = client.post('/product/add', json={'user_id': 'buyer', 'async_mode': 'sync',
                        'messages': [{'role': 'user', 'content': line} for line in dialogue or [text]]})
                    body = response.json()
                    print(json.dumps(dict(case=case, text=text, http=response.status_code, body=body,
                        calls=generator.generate.call_count, snapshot=snapshot(store)), ensure_ascii=False), flush=True)
                    generator.generate.assert_called_once()
                    assert response.status_code == body['code'] == 200
                    ids = [item['memory_id'] for item in body['data'] or []]
                    current = {key: (memory, status) for key, memory, status in snapshot(store)}
                    if not generate:
                        assert len(ids) == int(case == 'positive'), (case, text, ids)
                    assert set(current) - prior_ids == set(ids), (text, ids, current)
                    for key in ids:
                        assert current[key][1] == 'activated'
                        if not generate:
                            assert current[key][0] == text
                    receipts.extend(ids)
                before = snapshot(store)
                initial = identity(store)
            with open_store(PostgresGraphDB, directory, dimension) as store:
                after = snapshot(store)
                restarted = identity(store)
                assert initial[0] == restarted[0] and initial[1] != restarted[1]
                assert {entry[0] for entry in after} == set(receipts)
                print(json.dumps(dict(case=case, reopened=after, receipts=receipts,
                    initial=initial, restarted=restarted), ensure_ascii=False), flush=True)
                assert after == before
                for key, text, status in after:
                    node = store.get_node(key)
                    assert (node['memory'], node['metadata']['status']) == (text, status)
                if encoder is None:
                    print(json.dumps(dict(case=case, cluster=restarted, vector=[1, 0, 0],
                        retrieval=probe(store, receipts)), ensure_ascii=False), flush=True)
                if search_probe and receipts:
                    search_probe(client, components, store)


if __name__ == '__main__':
    main(sys.argv[1])

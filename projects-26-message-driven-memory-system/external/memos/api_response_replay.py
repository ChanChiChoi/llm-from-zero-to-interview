"""Compare empty and positive Reader results through the native product route."""
import json
import os
import tempfile
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from native_replay import PostgresGraphDB, open_store, tree_for, memos
from reader_model import reader_for
from memos.api import handlers


def main(capture, output):
    assert memos.__version__ == '2.0.33' and os.geteuid() != 0
    components = {key: Mock() for key in ('llm', 'naive_mem_cube', 'mem_reader', 'mem_scheduler',
        'searcher', 'embedder', 'reranker', 'graph_db', 'memory_manager', 'feedback_server',
        'redis_client', 'deepsearch_agent')}
    generator = Mock()
    components['mem_reader'] = reader_for(generator)
    text = '这单临时寄到丙地'
    with open(capture) as stream:
        captured, = [row['raw'] for row in map(json.loads, stream) if row['text'] == text]
    positive = dict(key='地址', value=text, memory_type='UserMemory', tags=['地址'])
    with patch.object(handlers, 'init_server', return_value=components):
        from memos.api.routers.server_router import router
    app = FastAPI(); app.include_router(router)
    observations = []

    def snapshot(store):
        return sorted(({'id': row['id'], 'memory': row['memory'],
                        'status': row.get('metadata', {}).get('status')}
                       for row in store.get_all_memory_items(
                           'UserMemory', user_name='buyer')), key=lambda row: row['id'])

    for case, raw in [('captured', captured), ('empty', '{"memory list":[]}'),
                      ('positive', json.dumps({'memory list': [positive]}, ensure_ascii=False))]:
        with tempfile.TemporaryDirectory() as directory:
            with TestClient(app) as client, open_store(PostgresGraphDB, directory) as store:
                components['naive_mem_cube'].text_mem = tree_for(store)
                before = snapshot(store)
                generator.generate.reset_mock()
                generator.generate.return_value = raw
                response = client.post('/product/add', json={'user_id': 'buyer', 'async_mode': 'sync',
                    'messages': [{'role': 'user', 'content': '这单临时寄到丙地'}]})
                generator.generate.assert_called_once()
                ids = [row.get('memory_id') for row in (response.json().get('data') or [])]
                after = snapshot(store)
            with open_store(PostgresGraphDB, directory) as store:
                restarted = snapshot(store)
                by_id = {row['id']: store.get_node(row['id']) for row in restarted}
                returned_rows = [by_id[key] for key in ids if key in by_id]
            observations.append({'case': case, 'http': response.status_code,
                'body': response.json(), 'ids': ids, 'before': before, 'after': after,
                'restart': restarted, 'returned_rows': returned_rows})
    with open(output, 'w') as stream:
        for row in observations: stream.write(json.dumps(row, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    import sys
    main(*sys.argv[1:])

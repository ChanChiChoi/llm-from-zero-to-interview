"""PG-08 to PG-10: installed product router with a controlled Reader."""

import os
import tempfile
from unittest.mock import Mock, patch

from native_replay import PostgresGraphDB, item, memos, open_store, tree_for, visible
from fastapi import FastAPI
from fastapi.testclient import TestClient
from memos.api import handlers


def reconcile(client, ids, expected):
    for key in ids:
        result = client.get('/product/get_memory/' + key)
        assert result.status_code == result.json()['code'] == 200
        data = result.json()['data']
        assert (data['id'] if data else None) == (key if key in expected else None), result.text
    batch = client.post('/product/get_memory_by_ids', json=ids)
    assert batch.status_code == batch.json()['code'] == 200
    records = batch.json()['data']['memories']
    assert {row['id'] for row in records} == expected, batch.text[:300]
    print('PG-09', len(records), [row['memory'] for row in records], flush=True)
    return [row['memory'] for row in records]


def main():
    if not __debug__ or os.geteuid() == 0 or memos.__version__ != '2.0.33':
        raise RuntimeError('Use non-root Python without -O and MemoryOS 2.0.33')
    components = {key: Mock() for key in (
        'llm', 'naive_mem_cube', 'mem_reader', 'mem_scheduler', 'searcher', 'embedder',
        'reranker', 'graph_db', 'memory_manager', 'feedback_server', 'redis_client',
        'deepsearch_agent')}
    reader = components['mem_reader']
    reader.save_rawfile = False
    with patch.object(handlers, 'init_server', return_value=components):
        from memos.api.routers.server_router import router
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client, tempfile.TemporaryDirectory() as directory:
        expected = set()
        ids = []
        with open_store(PostgresGraphDB, directory) as store:
            components['naive_mem_cube'].text_mem = tree_for(store)
            add = store.add_node
            for text, fail in [('默认寄甲', False), ('今天起默认寄乙', False),
                               ('本单寄丙', False), ('本单寄丙', True)]:
                rows = [item(text), item('本单不改默认地址')] if '丙' in text else [item(text)]
                reader.get_memory.return_value = [rows]

                def insert(**kwargs):
                    if fail and kwargs['id'] == rows[1].id:
                        raise OSError('PG-08')
                    return add(**kwargs)

                with patch.object(store, 'add_node', side_effect=insert) as writes:
                    response = client.post('/product/add', json={
                        'user_id': 'buyer', 'async_mode': 'sync',
                        'messages': [{'role': 'user', 'content': text}]})
                print(text, fail, response.status_code, response.text[:450], flush=True)
                assert response.status_code == 200 and writes.call_count == len(rows)
                body = response.json()
                assert body['code'] == 200 and body['message'] == 'Memory added successfully'
                assert [entry['memory_id'] for entry in body['data']] == [row.id for row in rows]
                expected.update(row.id for row in (rows[:1] if fail else rows))
                ids.extend(row.id for row in rows)
                for row in rows:
                    assert bool(store.get_node(row.id)) == (row.id in expected)
                assert visible(store) == expected
        with open_store(PostgresGraphDB, directory) as store:
            assert visible(store) == expected
            print('PG-08 restart', len(expected))
            components['naive_mem_cube'].text_mem = tree_for(store)
            assert reconcile(client, ids, expected).count('本单不改默认地址') == 1
            tree = components['naive_mem_cube'].text_mem
            with patch.object(tree, 'get', side_effect=OSError('PG-10')) as read:
                failed = client.get('/product/get_memory/' + ids[3])
                read.assert_called_once_with(ids[3])
            assert store.get_node(ids[3]) and failed.status_code == 200
            with patch.object(tree, 'get_by_ids', side_effect=OSError('PG-10')) as read:
                empty = client.post('/product/get_memory_by_ids', json=ids)
                read.assert_called_once_with(memory_ids=ids)
            assert empty.status_code == 200 and empty.json()['data']['memories'] == []
            deleted = client.post('/product/delete_memory', json={
                'writable_cube_ids': ['buyer'], 'memory_ids': [ids[3]]})
            print(deleted.text, flush=True)
            assert deleted.status_code == deleted.json()['code'] == 200
            expected.remove(ids[3])
            missing = client.get('/product/get_memory/' + ids[3])
            assert missing.status_code == 200 and missing.json() == failed.json()
            print('PG-10', failed.json(), empty.json(), flush=True)
            assert visible(store) == expected
            assert '本单不改默认地址' not in reconcile(client, ids, expected)
        with open_store(PostgresGraphDB, directory) as store:
            components['naive_mem_cube'].text_mem = tree_for(store)
            assert visible(store) == expected
            reconcile(client, ids, expected)


if __name__ == '__main__':
    main()

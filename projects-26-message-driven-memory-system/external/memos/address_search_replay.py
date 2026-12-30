"""Trace fast product searches against the restarted PG-15 positive cluster."""
import json
import sys
from itertools import product
from unittest.mock import Mock, patch

from address_sequence_replay import main, tree_for


def search_probe(client, components, store, phase='baseline', vectors=None, encoder=None, queries=None,
                 budgets=(1,), scopes=('UserMemory',)):
    tree = tree_for(store)
    components['naive_mem_cube'].text_mem = tree
    tree.embedder = components['embedder']
    tree.embedder.embed.side_effect = lambda texts: [[1., 0., 0.] for _ in texts]
    if encoder is not None:
        tree.embedder = encoder
    tree.dispatcher_llm = Mock()
    tree.reranker = tree.bm25_retriever = tree.internet_retriever = tree.tokenizer = None
    tree.search_strategy = {}
    tree.include_embedding = True
    original = store.search_by_embedding
    traces = []
    text_ids = []
    original_search = tree.search

    def text_search(*args, **kwargs):
        items = original_search(*args, **kwargs)
        text_ids.extend(item.id for item in items)
        return items

    def trace(*args, **kwargs):
        hits = original(*args, **kwargs)
        traces.append(dict(limit=kwargs.get('top_k', args[1] if len(args)>1 else 5), hits=hits))
        return hits

    with patch.object(store, 'search_by_embedding', side_effect=trace), \
            patch.object(tree, 'search', side_effect=text_search) as search:
        for query in queries or ('本单寄到哪里？', '下一单默认寄到哪里？'):
            if vectors:
                tree.embedder.embed.side_effect = lambda texts: [vectors[query] for _ in texts]
            for scope, budget, dedup in product(scopes, budgets, (None, 'no', 'sim')):
                traces.clear()
                text_ids.clear()
                search.reset_mock()
                payload = dict(user_id='buyer', readable_cube_ids=['buyer'], query=query,
                               top_k=budget, rerank=False, relativity=0, search_memory_type=scope)
                if dedup:
                    payload['dedup'] = dedup
                response = client.post('/product/search', json=payload)
                limits = [call.kwargs['top_k'] for call in search.call_args_list]
                print(json.dumps(dict(phase=phase, request=payload, limits=limits, traces=traces,
                    text_ids=text_ids, vector=vectors[query] if vectors else None,
                    http=response.status_code, body=response.json()), ensure_ascii=False), flush=True)
                assert response.status_code == response.json()['code'] == 200
                assert limits == [budget if dedup == 'no' else 3 * budget]


def conversion_probe(client, components, store, ranking=False, encoder=None, queries=None, budgets=(1,),
                     scopes=('UserMemory',)):
    from psycopg2.extensions import new_type, register_type

    acquire = store.pool.getconn
    if ranking:
        documents = {'默认寄到甲地': [1, 0, 0], '从今天起默认寄到乙地': [0, 1, 0],
                     '这单临时寄到丙地': [0, 0, 1]}
        for item in store.get_all_memory_items('UserMemory', user_name='buyer'):
            store.update_node(item['id'], {'embedding': documents[item['memory']]})
    for phase in (('list',) if ranking or encoder else ('raw', 'registered', 'list', 'restored')):
        samples = set()

        def checkout(*args, **kwargs):
            connection = acquire(*args, **kwargs)
            with connection, connection.cursor() as cursor:
                cursor.execute("SELECT 'vector'::regtype::oid")
                oid, = cursor.fetchone()
                if phase == 'registered':
                    from pgvector.psycopg2 import register_vector
                    register_vector(connection, arrays=False)
                elif phase == 'list':
                    register_type(new_type((oid,), 'LIST_VECTOR', lambda value, cur:
                                           json.loads(value) if value is not None else None), connection)
                elif phase == 'restored':
                    register_type(new_type((oid,), 'RAW_VECTOR', lambda value, cur: value), connection)
                cursor.execute("SELECT '[1,0,0]'::vector")
                samples.add(type(cursor.fetchone()[0]).__name__)
            return connection

        with patch.object(store.pool, 'getconn', side_effect=checkout):
            if ranking:
                vectors = {'本单寄到哪里？': [1, 2, 3], '下一单默认寄到哪里？': [1, 3, 2]}
                search_probe(client, components, store, 'aligned', vectors)
                search_probe(client, components, store, 'swapped',
                             dict(zip(vectors, reversed(list(vectors.values())))))
            else:
                search_probe(client, components, store, phase, encoder=encoder, queries=queries,
                             budgets=budgets, scopes=scopes)
        print(json.dumps(dict(phase=phase, sample_types=sorted(samples))), flush=True)
        assert samples == {{'registered': 'Vector', 'list': 'list'}.get(phase, 'str')}


if __name__ == '__main__':
    from functools import partial
    probe = conversion_probe if '--conversion' in sys.argv else search_probe
    main(sys.argv[1], partial(conversion_probe, ranking=True) if '--ranking' in sys.argv else probe)

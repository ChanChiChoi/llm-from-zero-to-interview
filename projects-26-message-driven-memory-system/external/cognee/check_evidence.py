"""Controlled retrieval baselines and Cognee 1.6.19 component probes."""
import asyncio
import importlib
import sqlite3
import sys
from types import SimpleNamespace as Row
from unittest.mock import AsyncMock, patch


def retrieval(snapshot):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    docs = ['Order uses Master.', 'Master cites Annex.', 'Order delivery note.',
            'Other cites Appendix.']
    queries = ['Order', 'Master', 'Order uses', 'Master cites']
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModel.from_pretrained(snapshot, local_files_only=True).eval()
    batch = tokenizer(docs + queries, padding=True, return_tensors='pt')
    with torch.inference_mode():
        states = model(**batch).last_hidden_state
        vectors = torch.nn.functional.normalize(states[range(len(states)), batch.attention_mask.sum(1)-1])
        scores = vectors[4:] @ vectors[:4].T
    for query, row in zip(queries, scores):
        print(query, row.tolist(), row.topk(2).indices.tolist())
    for weight in (0, 1):
        path = []
        query = 'Order uses'
        for _ in range(2):
            overlap = torch.tensor([len(set(query.split()) & set(doc.rstrip('.').split()))
                                    for doc in docs])
            best = (scores[queries.index(query)] + weight * overlap).argmax().item()
            path.append(best)
            if not docs[best].startswith(query + ' '):
                break
            query = docs[best].rstrip('.').split()[-1] + ' cites'
        print('keyword weight', weight, path)
    db = sqlite3.connect(':memory:')
    db.execute('create table edges(src, rel, dst, doc)')
    db.executemany('insert into edges values(?,?,?,?)',
                   [(*docs[index].rstrip('.').split(), index) for index in (0, 1, 3)])
    for target, expected in [('Master', [(0, 1)]), ('Other', [(0, 3)]), (None, [])]:
        db.execute('update edges set dst=? where doc=0', (target,))
        rows = db.execute("select a.doc,b.doc from edges a join edges b on a.dst=b.src "
                          "where a.src='Order' and a.rel='uses' and b.rel='cites'").fetchall()
        assert rows == expected
        print(target, rows)


async def components():
    graph = importlib.import_module('cognee.tasks.graph.cascade_extract.utils.extract_edge_triplets')
    nodes = [dict(id=key, name=name, type='entity', description=key)
             for key, name in [('p1', 'Wei'), ('p2', 'Wei'), ('p3', 'Director'), ('a', 'Project')]]
    edges = [dict(source_node_id=key, target_node_id='a', relationship_name=rel, description=note)
             for key, rel, note in [('p1', 'owns', 'temporary'), ('p2', 'owns', 'other'),
                                    ('p3', 'owns', 'alias'), ('p1', 'owns', 'permanent'),
                                    ('p1', 'no_longer_owns', 'ended')]]
    data = graph.KnowledgeGraph(nodes=nodes, edges=edges)
    with patch.object(graph.LLMGateway, 'acreate_structured_output', AsyncMock(return_value=data)):
        result = await graph.extract_edge_triplets('test', [], [])
    assert [node.id for node in result.nodes] == ['p1', 'p3', 'a']
    assert [edge.description for edge in result.edges] == ['temporary', 'alias', 'ended']
    print('graph passed')
    recall = importlib.import_module('cognee.api.v1.recall.recall')
    cache = importlib.import_module('cognee.infrastructure.session.get_session_manager')
    entries = [recall.SessionQAEntry(time=f'2026-12-{day}T00:00:00Z', qa_id=str(day),
                                     question='contract payment', context='', answer=answer)
               for day, answer in [(10, '30 days'), (11, '60 days'), (12, '45 days')]]
    manager = Row(is_available=True, get_session=AsyncMock(return_value=entries))
    with (patch.object(cache, 'get_session_manager', return_value=manager),
          patch.object(recall, '_resolve_user_id', AsyncMock(return_value='u')),
          patch.object(recall, '_resolve_session_cache_user_id', AsyncMock(return_value='u'))):
        for expected in ['30 days', '45 days']:
            hits = await recall._search_session('contract payment', 's', top_k=1)
            assert hits[0].answer == expected
            entries.reverse()
        entries[0].context = 'current'
        hits = await recall._search_session('current contract payment', 's', top_k=1)
        assert hits[0].answer == '30 days'
        manager.is_available = False
        assert not await recall._search_session('contract payment', 's')
    print('session passed')


if __name__ == '__main__':
    if len(sys.argv) > 1:
        retrieval(sys.argv[1])
    else:
        asyncio.run(components())

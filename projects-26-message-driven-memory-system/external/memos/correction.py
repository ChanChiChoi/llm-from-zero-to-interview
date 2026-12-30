"""Controlled post-write decisions, real MemOS 2.0.33 PostgreSQL mutations."""
import json
import os
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from native_replay import PostgresGraphDB, item, memos, open_store, tree_for
from reader_model import reader_for
from memos.mem_feedback.feedback import MemFeedback
from memos.memories.textual.tree_text_memory.organize.handler import NodeHandler


def enhance():
    model = Mock()
    reader = reader_for(model)
    text = '甲：他说“改寄乙”，我没同意。'
    value = '甲同意小王提出的改寄乙。'
    candidate = dict(key='改址', value=value, memory_type='UserMemory', tags=['地址'])
    model.generate.return_value = json.dumps({'memory list': [candidate]}, ensure_ascii=False)
    groups = reader.get_memory([[dict(role='user', content=text)]], type='chat',
        info=dict(user_id='buyer', session_id='case'), mode='fine', user_name='buyer')
    node = groups[0][0]
    assert node.metadata.sources[0].content == text
    for body in (value, text):
        node.memory = body
        model.reset_mock()
        reader.fine_transfer_simple_mem([node], type='chat', user_name='buyer')
        prompt = str(model.generate.call_args_list)
        print('enhance', body in prompt, text in prompt, flush=True)
        assert body in prompt and (text in prompt) == (body == text)


def probe(case):
    wrong = item('甲同意小王提出的改寄乙。')
    right = item('甲没同意小王提出的改寄乙。')
    early, late = '2026-12-01T00:00:00', '2026-12-02T00:00:00'
    wrong.metadata.updated_at, right.metadata.updated_at = (late, early) if case == 'late-error' else (early, late)
    with TemporaryDirectory() as directory:
        with open_store(PostgresGraphDB, directory) as store:
            manager = tree_for(store).memory_manager
            store.add_node(wrong.id, wrong.memory, wrong.metadata.model_dump(exclude_none=True))
            if case == 'feedback':
                feedback = MemFeedback.__new__(MemFeedback)
                feedback.graph_store = store
                feedback.mem_reader = Mock(memory_version_switch='off')
                feedback.memory_manager = manager
                receipt = feedback._single_update_operation(wrong, right, 'buyer', 'buyer')
                assert receipt['archived_id'] == wrong.id
            else:
                store.add_node(right.id, right.memory, right.metadata.model_dump(exclude_none=True))
                model, encoder = Mock(), Mock()
                encoder.embed.return_value = [[1., 0., 0.]]
                handler = NodeHandler(store, model, encoder)
                model.generate.return_value = 'independent' if case == 'miss' else 'contradictory'
                relations = handler.detect(right, scope='UserMemory', user_name='buyer')
                assert len(relations) == int(case != 'miss') and model.generate.called
                answer = {'merge': right.memory, 'bad-merge': wrong.memory}.get(case, 'no')
                model.generate.return_value = f'<answer>{answer}</answer>'
                for _, _, relation in relations:
                    try:
                        handler.resolve(right, wrong, relation, user_name='buyer')
                    except AttributeError as exc:
                        if exc.name != 'get_edges' or exc.obj is not store or 'merge' not in case:
                            raise
                        print('merge blocked at get_edges')
        with open_store(PostgresGraphDB, directory) as store:
            hits = store.search_by_embedding([1., 0., 0.], top_k=5, scope='UserMemory', user_name='buyer')
            nodes = [store.get_node(hit['id']) for hit in hits]
            actual = sorted(node['memory'] for node in nodes)
            expected = [wrong.memory] if case == 'late-error' else [right.memory]
            if case == 'miss' or 'merge' in case:
                expected = sorted([right.memory, wrong.memory])
            print(case, actual, flush=True)
            assert actual == expected
            if case == 'feedback':
                assert store.get_node(wrong.id)['metadata']['status'] == 'archived'
                assert nodes[0]['metadata']['covered_history'] == wrong.id


if __name__ == '__main__':
    if not __debug__ or os.geteuid() == 0 or memos.__version__ != '2.0.33':
        raise RuntimeError('Use non-root MemoryOS 2.0.33 without -O')
    enhance()
    for scenario in ('feedback', 'miss', 'late-error', 'late-correction', 'merge', 'bad-merge'):
        probe(scenario)

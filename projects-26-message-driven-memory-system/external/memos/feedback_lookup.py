"""Probe feedback without supplying previously retrieved IDs."""
import json
import os
import re
import sys
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from native_replay import PostgresGraphDB, TextualMemoryItem, item, memos, open_store, tree_for
from memos.mem_feedback.feedback import MemFeedback

wrong = '甲同意小王提出的改寄乙。'
right = '甲没同意小王提出的改寄乙。'
message = '你记错了，我当时并没有同意改地址。'
history = [dict(role='user', content='我是甲，小王提出改寄乙，我当时同意了吗？'),
           dict(role='assistant', content=wrong)]
stamp = '2026-12-30T10:00:00'


def capture():
    feedback = MemFeedback.__new__(MemFeedback)
    feedback.llm = Mock()
    feedback.llm.generate.side_effect = ['{}', '[]']
    feedback._keyword_replace_judgement(message)
    feedback._feedback_judgement(history, message, stamp)
    for label, call in zip(('keyword', 'judge'), feedback.llm.generate.call_args_list, strict=True):
        print(json.dumps(dict(text=label, messages=call.args[0]), ensure_ascii=False))


def probe(case, raw):
    distractor = '甲希望周五送货。'
    with TemporaryDirectory() as directory:
        with open_store(PostgresGraphDB, directory) as store:
            for text in (wrong, distractor):
                node = item(text)
                store.add_node(node.id, text, node.metadata.model_dump(exclude_none=True))
            feedback = MemFeedback.__new__(MemFeedback)
            feedback.graph_store = store
            feedback.memory_manager = tree_for(store).memory_manager
            feedback.mem_reader = Mock(memory_version_switch='off')
            feedback.pref_feedback = False
            feedback._batch_embed = lambda texts: [[1., 0., 0.] for text in texts]
            feedback.llm = Mock()
            feedback.searcher = Mock(graph_store=store)
            if case == 'no-edges':
                feedback.searcher.graph_store = Mock()
                feedback.searcher.graph_store.get_edges.return_value = []

            def search(**kwargs):
                hits = store.search_by_embedding([1., 0., 0.], top_k=kwargs['top_k'],
                    scope='UserMemory', user_name=kwargs['user_name'])
                assert len(hits) == 2
                return [(TextualMemoryItem(**store.get_node(hit['id'])), hit['score']) for hit in hits]

            def generate(messages, **kwargs):
                prompt = messages[0]['content']
                index = feedback.llm.generate.call_count
                if case == 'model':
                    return raw[index - 1]
                if index == 1:
                    return '{"if_keyword_replace":"false"}'
                if index == 2:
                    return json.dumps([dict(validity='true', corrected_info=right, key='地址', tags=['地址'])])
                target, = re.findall(r'([0-9a-f-]{36}): ' + re.escape(wrong), prompt)
                assert distractor in prompt
                return json.dumps(dict(operations=[dict(operation='UPDATE', id=target, text=right, old_memory=wrong)]))

            feedback.searcher.search.side_effect = search
            feedback.llm.generate.side_effect = generate
            record = feedback.process_feedback_core('buyer', 'buyer', history, message, feedback_time=stamp)['record']
            counts = len(record['add']), len(record['update'])
            print(case, counts, feedback.searcher.search.call_count, feedback.llm.generate.call_count, flush=True)
            assert counts == {'model': (0, 0), 'pg': (1, 0), 'no-edges': (0, 1)}[case]
            assert feedback.searcher.search.call_count == (0 if case == 'model' else 2)
        with open_store(PostgresGraphDB, directory) as store:
            hits = store.search_by_embedding([1., 0., 0.], top_k=10, user_name='buyer')
            texts = sorted(store.get_node(hit['id'])['memory'] for hit in hits)
            print(case, texts, flush=True)
            expected = [distractor] + ([wrong] if case != 'no-edges' else []) + ([right] if case != 'model' else [])
            assert texts == sorted(expected)


if __name__ == '__main__':
    if sys.argv[1] == '--capture':
        capture()
    else:
        if not __debug__ or os.geteuid() == 0 or memos.__version__ != '2.0.33':
            raise RuntimeError('Use non-root MemoryOS 2.0.33 without -O')
        with open(sys.argv[1]) as source:
            raw = [json.loads(line)['raw'] for line in source]
        assert len(raw) == 2
        for case in ('model', 'pg', 'no-edges'):
            probe(case, raw)

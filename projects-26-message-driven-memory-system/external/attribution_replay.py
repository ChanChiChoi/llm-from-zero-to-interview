"""Generate shared extraction probes, then replay them through Mem0 2.2.1."""
import json
import os
import sys
from importlib.metadata import version
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from check_attribution import turns


def prompts(native=False):
    negative = turns()
    for case, rows in [('deny', negative), ('accept', turns(stance='同意')),
                       ('ambiguous', turns(person='小王和小李')),
                       ('last', negative[-1:]), ('role', negative), ('placeholder', negative)]:
        text = '\n'.join(row['sender_id'] + '：' + row['content'] for row in rows)
        if case == 'role':
            text = ''.join('user: ' + row['content'] + '\n' for row in rows)
        if case == 'placeholder':
            text = '[dict]\n\n[dict]'
        messages = [{'role': 'user', 'content': '把下列对话整理成一条独立的中文记忆，保留发言人、被引者和是否同意。'
                     '不确定的身份写不确定。若没有可提取内容，只输出无。只输出一句话。\n' + text}]
        if native:
            from mem0.configs.prompts import ADDITIVE_EXTRACTION_PROMPT, generate_additive_extraction_prompt
            if case not in ('deny', 'accept'):
                continue
            prompt = generate_additive_extraction_prompt(existing_memories=[], new_messages='user: ' + text + '\n',
                                                         last_k_messages=[], current_date='2026-12-30')
            messages = [{'role': 'system', 'content': ADDITIVE_EXTRACTION_PROMPT},
                        {'role': 'user', 'content': prompt}]
        print(json.dumps(dict(text=case, messages=messages, source=text), ensure_ascii=False))


class Constant:
    def embed(self, *args, **kwargs):
        return [1.0, 0.0]

    def embed_batch(self, texts, **kwargs):
        return [self.embed() for _ in texts]


def replay(root, rows, native):
    cases = ['deny', 'accept']
    if not native:
        cases.extend(['ambiguous', 'last', 'role', 'placeholder'])
    assert [row['text'] for row in rows] == cases
    os.environ.update(MEM0_DIR=root, MEM0_TELEMETRY='false')
    from mem0.memory import main
    assert version('mem0ai') == '2.2.1'
    model = Mock()
    expected = {}
    with (patch.object(main.EmbedderFactory, 'create', return_value=Constant()),
          patch.object(main.LlmFactory, 'create', return_value=model),
          patch.object(main, 'extract_entities_batch', side_effect=lambda texts: [[] for _ in texts]),
          patch.object(main, 'extract_entities', return_value=[]),
          patch.object(main, 'lemmatize_for_bm25', side_effect=lambda text: text)):
        for phase in ['write', 'reopen']:
            store = main.Memory.from_config({'history_db_path': root + '/history.db', 'vector_store': {
                'provider': 'qdrant', 'config': {'path': root + '/vectors', 'embedding_model_dims': 2}}})
            try:
                for row in rows:
                    case, raw = row['text'], row['raw'].strip()
                    for mode in ['source', 'fact']:
                        user = case + '-' + mode
                        if phase == 'write':
                            facts = [] if raw in ('', '无', '无。') else [{'text': raw}]
                            model.generate_response.return_value = raw if native else json.dumps({'memory': facts})
                            result = store.add([{'role': 'user', 'content': row['source']}], user_id=user,
                                               infer=mode == 'fact', metadata={'probe_ref': case})['results']
                            expected[user] = [(item['id'], item['memory']) for item in result]
                            if mode == 'source' or not native:
                                assert [item[1] for item in expected[user]] == (
                                    [row['source']] if mode == 'source' else [item['text'] for item in facts])
                        else:
                            hits = store.search('谁同意改址？', filters={'user_id': user}, top_k=3)['results']
                            assert [(hit['id'], hit['memory']) for hit in hits] == expected[user]
                            assert all(hit['metadata']['probe_ref'] == case for hit in hits)
                            print(user, [hit['memory'] for hit in hits])
            finally:
                store.db.close()
                store.vector_store.client.close()


if __name__ == '__main__':
    if len(sys.argv) == 1:
        prompts()
    elif sys.argv[1:] == ['native']:
        with TemporaryDirectory() as root:
            os.environ.update(MEM0_DIR=root, MEM0_TELEMETRY='false')
            prompts(True)
    elif sys.argv[1:] in (['replay'], ['native-replay']) and __debug__:
        with TemporaryDirectory() as root:
            replay(root, [json.loads(line) for line in sys.stdin], sys.argv[1] == 'native-replay')
    else:
        raise SystemExit('python attribution_replay.py [native|replay|native-replay]')

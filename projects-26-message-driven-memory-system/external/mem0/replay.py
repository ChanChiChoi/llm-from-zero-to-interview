"""Replay a controlled text lifecycle through Mem0 and local Qdrant."""
import json
import os
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch


class Vectors:
    def embed(self, text, *args, **kwargs):
        for index, place in enumerate('甲乙丙'):
            if place in text:
                return [float(index == axis) for axis in range(3)]
        return [0.8, 0.6, 0.0]

    def embed_batch(self, texts, *args, **kwargs):
        return [self.embed(text) for text in texts]


def replay(root):
    os.environ.update(MEM0_TELEMETRY='false', MEM0_DIR=root)
    from mem0.memory import main

    model = Mock()
    with (
        patch.object(main.EmbedderFactory, 'create', return_value=Vectors()),
        patch.object(main.LlmFactory, 'create', return_value=model),
        patch.object(main, 'extract_entities_batch', side_effect=lambda texts: [[] for text in texts]),
        patch.object(main, 'extract_entities', return_value=[]),
        patch.object(main, 'lemmatize_for_bm25', side_effect=lambda text: text),
    ):
        store = main.Memory.from_config({
            'history_db_path': root + '/history.db',
            'vector_store': {'provider': 'qdrant', 'config': {
                'path': root + '/vectors', 'embedding_model_dims': 3,
            }},
        })
        scope = {'user_id': 'demo'}

        def add(text):
            return store.add([{'role': 'user', 'content': text}], **scope)['results']

        def recall():
            return [row['memory'] for row in store.search(
                '下一单默认寄到哪里？', filters=scope, threshold=0.1, top_k=3,
            )['results']]

        texts = ['默认寄到甲地', '从今天起默认寄到乙地', '这单临时寄到丙地']
        try:
            ids = []
            for text in texts:
                model.generate_response.return_value = json.dumps({'memory': [{'text': text}]})
                ids.append(add(text)[0]['id'])
            repeated = add(texts[-1])
            print('repeat', repeated)
            assert repeated == [] and len(set(ids)) == 3
            before = recall()
            print('before', before)
            assert before == texts[:2]
            store.delete(ids[0])
            after = recall()
            print('after', after)
            assert after == [texts[1]]
            history = [(row['event'], row['old_memory']) for row in store.history(ids[0])]
            print('history', history)
            assert ('DELETE', texts[0]) in history
            for output in ['{"memory":[]}', 'not-json']:
                model.generate_response.return_value = output
                result = add('你好')
                print(output, result)
                assert result == []
            model.generate_response.side_effect = TimeoutError('synthetic')
            try:
                add('你好')
            except main.LLMError as error:
                print('timeout', type(error).__name__)
            else:
                raise AssertionError('Expected LLMError')
        finally:
            store.db.close()
            store.vector_store.client.close()


if __name__ == '__main__':
    with TemporaryDirectory() as directory:
        replay(directory)

"""Controlled AsyncMemory interleaving and history failure, local stores only."""
import asyncio
import os
from tempfile import TemporaryDirectory
from threading import Barrier, Lock
from unittest.mock import Mock, patch

from replay import Vectors


async def experiment(root):
    os.environ.update(MEM0_DIR=root, MEM0_TELEMETRY='false')
    from mem0.memory import main

    config = {'history_db_path': root + '/history.db', 'vector_store': {
        'provider': 'qdrant', 'config': {'path': root + '/vectors', 'embedding_model_dims': 3}}}
    model = Mock()
    response = '{"memory":[{"text":"甲地"}]}'
    model.generate_response.return_value = response
    gate = Barrier(2, timeout=10)

    def simultaneous(**kwargs):
        gate.wait()
        return response

    async def add(user):
        result = await store.add([{'role': 'user', 'content': '甲地'}], user_id=user)
        return [row['id'] for row in result['results']]

    async def ids(user):
        result = await store.search('甲地', filters={'user_id': user})
        return {row['id'] for row in result['results']}

    with (
        patch.object(main.EmbedderFactory, 'create', return_value=Vectors()),
        patch.object(main.LlmFactory, 'create', return_value=model),
        patch.object(main, 'extract_entities_batch', side_effect=lambda texts: [[] for text in texts]),
        patch.object(main, 'extract_entities', return_value=[]),
        patch.object(main, 'lemmatize_for_bm25', side_effect=lambda text: text),
    ):
        for phase in ('write', 'reopen'):
            store = main.AsyncMemory.from_config(config)
            try:
                if phase == 'write':
                    first, = await add('serial')
                    assert await add('serial') == []
                    model.generate_response.side_effect = simultaneous
                    lock = Lock()
                    insert = store.vector_store.insert

                    def serialized_insert(*args, **kwargs):
                        with lock:
                            return insert(*args, **kwargs)

                    with patch.object(store.vector_store, 'insert', serialized_insert):
                        left, right = await asyncio.gather(add('parallel'), add('parallel'))
                    model.generate_response.side_effect = None
                    both = set(left + right)
                    assert len(left) == len(right) == 1 and len(both) == 2
                    with (
                        patch.object(store.db, 'batch_add_history', side_effect=OSError('batch')),
                        patch.object(store.db, 'add_history', side_effect=OSError('single')),
                    ):
                        orphan, = await add('partial')
                assert await ids('serial') == {first} and await store.history(first)
                assert await ids('parallel') == both
                assert await ids('partial') == {orphan} and not await store.history(orphan)
                assert await add('partial') == [] and not await store.history(orphan)
                print(phase, 'serial=1 parallel=2 partial=1 partial_history=0')
            finally:
                store.db.close()
                store.vector_store.client.close()


if __name__ == '__main__':
    with TemporaryDirectory() as directory:
        asyncio.run(experiment(directory))

"""PG-03: native MemOS consumer and PostgreSQL, deterministic Reader output."""

import os
import tempfile
from unittest.mock import Mock

runtime = tempfile.TemporaryDirectory()
os.environ['MEMOS_BASE_PATH'] = runtime.name

import memos
from memos.graph_dbs.postgres import PostgresGraphDB
from memos.mem_scheduler.task_schedule_modules.handlers.mem_read_handler import MemReadMessageHandler
from memos.memories.textual.item import TextualMemoryItem, TreeNodeTextualMemoryMetadata
from memos.memories.textual.tree import TreeTextMemory
from memos.memories.textual.tree_text_memory.organize.manager import MemoryManager

from postgres_replay import open_store, visible


def item(text):
    return TextualMemoryItem(memory=text, metadata=TreeNodeTextualMemoryMetadata(
        memory_type='UserMemory', status='activated', embedding=[1., 0., 0.], key='address'))


def tree_for(store):
    tree = TreeTextMemory.__new__(TreeTextMemory)
    tree.graph_store = store
    tree.mode = 'async'
    tree.memory_manager = MemoryManager(store, Mock(), Mock(), is_reorganize=False)
    return tree


def main():
    if not __debug__ or os.geteuid() == 0 or memos.__version__ != '2.0.33':
        raise RuntimeError('Use non-root Python without -O and MemoryOS 2.0.33')
    with tempfile.TemporaryDirectory() as directory:
        with open_store(PostgresGraphDB, directory) as store:
            tree = tree_for(store)
            originals = [item(text) for text in ('默认寄甲', '改寄乙', '本单寄丙', '模拟撤回')]
            ids = tree.add(originals, user_name='buyer')
            assert visible(store) == set(ids) and len(ids) == 4
            tree.soft_delete([ids[0]], 'buyer', [ids[1]])
            tree.delete([ids[2]], user_name='buyer')
            tree.soft_delete([ids[3]], 'buyer')
        with open_store(PostgresGraphDB, directory) as store:
            assert visible(store) == {ids[1]}
            tree = tree_for(store)
            context = Mock()
            reader = context.get_mem_reader.return_value
            reader.memory_version_switch = 'on'
            reader.save_rawfile = False
            reader.fine_transfer_simple_mem.side_effect = lambda rows, **kwargs: [[item(rows[0].memory)]]
            handler = MemReadMessageHandler(context)
            handler._try_submit_organize_task = Mock()
            expected = set()
            for index, source in enumerate(originals):
                before = visible(store)
                reader.fine_transfer_simple_mem.reset_mock()
                handler._process_memories_with_reader([source.id], 'buyer', 'cube', tree, 'buyer')
                after = visible(store)
                if index == 2:
                    reader.fine_transfer_simple_mem.assert_not_called()
                    assert before == after
                    continue
                reader.fine_transfer_simple_mem.assert_called_once()
                successor, = after - before
                assert successor not in ids and store.get_node(successor)['memory'] == source.memory
                metadata = store.get_node(source.id)['metadata']
                assert metadata['status'] == 'deleted' and metadata['evolve_to'] == [successor]
                expected.add(successor)
                print('successor', source.memory, source.id, successor)
            assert visible(store) == expected
        with open_store(PostgresGraphDB, directory) as store:
            assert visible(store) == expected
            print('PG-03 restart: 3 successors, hard-deleted input absent')


if __name__ == '__main__':
    main()

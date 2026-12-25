"""PG-04 through PG-07: duplicate consumption and successor persistence."""

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import Mock, patch

from native_replay import MemReadMessageHandler, PostgresGraphDB, item, memos, open_store, tree_for, visible


def probe(case):
    with tempfile.TemporaryDirectory() as directory:
        with open_store(PostgresGraphDB, directory) as store:
            tree = tree_for(store)
            source = item('今天起默认寄乙')
            assert tree.add([source], user_name='buyer') == [source.id]
            assert visible(store) == {source.id}
            barrier = Barrier(2, timeout=15) if case.startswith('parallel') else None
            candidates = [item(source.memory) for _ in range(2)]
            if case.endswith('fixed'):
                candidates[1].id = candidates[0].id
            batch = case in ('batch', 'partial', 'none')
            submissions = []

            def consume(candidate):
                context = Mock()
                reader = context.get_mem_reader.return_value
                reader.memory_version_switch = 'on'
                reader.save_rawfile = False
                handler = MemReadMessageHandler(context)
                handler._try_submit_organize_task = Mock(side_effect=lambda *a, **kw: submissions.append(kw))

                def transfer(rows, **kwargs):
                    assert rows[0].id == source.id
                    if barrier:
                        barrier.wait()
                    return [candidates] if batch else [[candidate]]

                reader.fine_transfer_simple_mem.side_effect = transfer
                handler._process_memories_with_reader([source.id], 'buyer', 'cube', tree, 'buyer')
                reader.fine_transfer_simple_mem.assert_called_once()

            if batch:
                add = store.add_node
                limit = {'batch': 2, 'partial': 1, 'none': 0}[case]

                def insert(**kwargs):
                    if limit < 2 and kwargs['id'] == candidates[limit].id:
                        raise OSError('PG-07')
                    return add(**kwargs)

                with patch.object(store, 'add_node', side_effect=insert) as writes:
                    consume(None)
                    assert writes.call_count == min(limit + 1, 2)
            elif barrier:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    list(pool.map(consume, candidates))
                assert not barrier.broken
            elif case == 'failed':
                with patch.object(store, 'add_nodes_batch', side_effect=OSError('PG-05')) as write:
                    consume(candidates[0])
                    write.assert_called_once()
            else:
                for candidate in candidates:
                    consume(candidate)
            expected = set() if case == 'failed' else {node.id for node in candidates}
            if batch:
                expected = {node.id for node in candidates[:limit]}
            assert visible(store) == expected
        with open_store(PostgresGraphDB, directory) as store:
            assert visible(store) == expected
            original = store.get_node(source.id)
            assert original['metadata']['status'] == 'deleted'
            print(case, 'visible', len(expected), 'links', len(original['metadata']['evolve_to']), 'calls', len(submissions))
            if batch:
                assert set(original['metadata']['evolve_to']) == {node.id for node in candidates}
                assert {node.id for node in candidates if store.get_node(node.id)} == expected
                tree = tree_for(store)
                consume(None)
                assert visible(store) == {node.id for node in candidates}
                return
            assert len(submissions) == (1 if case == 'failed' else 2)
            successor, = original['metadata']['evolve_to']
            if case == 'failed':
                assert successor == candidates[0].id and store.get_node(successor) is None
                assert original['memory'] == source.memory
                print(case, 'missing successor, original readable, zero visible')
            else:
                assert successor in expected
                if case == 'serial':
                    assert successor == candidates[-1].id
                tree = tree_for(store)
                tree.delete([source.id, successor], user_name='buyer')
                assert visible(store) == expected - {successor}


if __name__ == '__main__':
    if not __debug__ or os.geteuid() == 0 or memos.__version__ != '2.0.33':
        raise RuntimeError('Use non-root Python without -O and MemoryOS 2.0.33')
    for scenario in ('serial', 'parallel', 'failed', 'serial-fixed', 'parallel-fixed', 'batch', 'partial', 'none'):
        probe(scenario)

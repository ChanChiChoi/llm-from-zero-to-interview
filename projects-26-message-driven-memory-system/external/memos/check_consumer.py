"""Method-level probes; no MemOS installation or external services required."""

import concurrent.futures
import json
import sqlite3
import sys
import tempfile
import traceback
from contextlib import closing, suppress
from types import SimpleNamespace as Item
from unittest.mock import Mock, patch

from check_parser import attach_parser
from check_schedule import load_pinned


def connect_methods(path, reader, store, case, enhanced):
    log = Mock()
    env = dict(logger=log, concurrent=concurrent, traceback=traceback,
               ContextThreadPoolExecutor=concurrent.futures.ThreadPoolExecutor)
    aggregate = load_pinned(path, 'memos/mem_reader/simple_struct.py',
                            'SimpleStructMemReader', 'fine_transfer_simple_mem', env)

    def worker(item, *args, **kwargs):
        if case == 'all_fail' or (case == 'one_fail' and item.id == 'b'):
            raise TimeoutError(item.id)
        return [enhanced] if case == 'one_fail' else None

    reader._process_transfer_chat_data.side_effect = worker
    reader.fine_transfer_simple_mem.side_effect = aggregate.__get__(reader)
    for method in ('delete', 'soft_delete'):
        original = load_pinned(path, 'memos/memories/textual/tree.py', 'TreeTextMemory', method, env)
        getattr(store, method).side_effect = original.__get__(store)


def multimodal(path, reader, store, case, database):
    env = dict(timed=lambda method: method, logger=Mock(),
               ContextThreadPoolExecutor=concurrent.futures.ThreadPoolExecutor,
               process_skill_memory_fine=Mock(return_value=[]),
               process_preference_fine=Mock(return_value=[]))
    for method in ('fine_transfer_simple_mem', '_process_transfer_multi_modal_data'):
        original = load_pinned(path, 'memos/mem_reader/multi_modal_struct.py',
                               'MultiModalStructMemReader', method, env)
        getattr(reader, method).side_effect = original.__get__(reader)
    reader._is_file_url_only_item.return_value = False
    reader._process_tool_trajectory_fine.return_value = []
    reader._process_string_fine.return_value = []
    if case == 'multi_error':
        reader._process_string_fine.side_effect = TimeoutError('text')
    metadata = Item(user_id='user', session_id='s', info={}, sources=[])
    store.get.side_effect = [Item(id=key, metadata=metadata) for key in ('a', 'b')]
    if case.startswith('parse_'):
        reader.parser_log = attach_parser(path, reader)
        store.get.side_effect = [Item(id=key, memory=key, metadata=metadata) for key in ('a', 'b')]
        responses = {'parse_plain': 'not json', 'parse_broken': '{bad}',
                     'parse_empty': '{"memory list":[]}', 'parse_mixed': '{bad}'}

        def generate(messages):
            if case == 'parse_mixed' and messages[0]['content'] == 'a':
                return '{"memory list":[{"value":"A"}]}'
            return responses[case]

        reader.llm.generate.side_effect = generate
        reader._make_memory_item.side_effect = lambda **args: Item(
            id='new', memory=args['value'], metadata=Item(memory_type='UserMemory', info={}, key='k'))

    def write(sql, params):
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute(sql, params)

    write('CREATE TABLE nodes (id TEXT PRIMARY KEY, status TEXT)', ())
    for key in ('a', 'b', 'w'):
        write('INSERT INTO nodes VALUES (?, ?)', (key, 'activated'))
    store.graph_store.delete_node.side_effect = lambda key, user_name: write(
        'DELETE FROM nodes WHERE id=?', (key,))
    store.graph_store.update_node.side_effect = lambda id, fields, user_name: write(
        'UPDATE nodes SET status=? WHERE id=?', (fields['status'], id))


def cleanup(path, switch, case, database=None):
    log = Mock()
    process = load_pinned(
        path, 'memos/mem_scheduler/task_schedule_modules/handlers/mem_read_handler.py',
        'MemReadMessageHandler', '_process_memories_with_reader',
        dict(logger=log, is_playground_api=lambda: False, USER_INPUT_TYPE='input',
             LONG_TERM_MEMORY_TYPE='long', json=json))
    handler, store = Mock(), Mock()
    reader = handler.scheduler_context.get_mem_reader.return_value
    reader.memory_version_switch = switch
    reader.save_rawfile = False
    reader.graph_db = None
    store.get.side_effect = [Item(id='a'), IOError('read b') if case == 'partial' else Item(id='b')]
    enhanced = Item(id='new', memory='test', metadata=Item(memory_type='UserMemory', info={}, key='k'))
    transfer = reader.fine_transfer_simple_mem
    transfer.return_value = {'empty': [], 'nested': [[]]}.get(case, [[enhanced]])
    if case == 'error':
        transfer.side_effect = RuntimeError('transfer')
    store.add.return_value = ['new']
    linked = case in ('all_fail', 'one_fail', 'none')
    if database:
        connect_methods(path, reader, store, case, enhanced)
        multimodal(path, reader, store, case, database)
    elif linked:
        connect_methods(path, reader, store, case, enhanced)
    manager = 'memos.memories.textual.tree_text_memory.organize.manager'
    with patch.dict(sys.modules, {manager: Item(extract_working_binding_ids=lambda items: ['w'])}):
        process(handler, ['a', 'b'], 'user', 'cube', store, 'name')
    log.error.assert_not_called()
    transfer.assert_called_once()
    inputs = [item.id for item in transfer.call_args.args[0]]
    assert inputs == (['a'] if case == 'partial' else ['a', 'b'])
    outputs = ['new'] if case in ('success', 'partial', 'one_fail', 'parse_mixed') else []
    assert store.add.call_count == len(outputs)
    if database:
        if case.startswith('parse_'):
            reader.parser_log.error.assert_not_called()
            assert sorted(call.args[0][0]['content'] for call in reader.llm.generate.call_args_list) == ['a', 'b']
            if outputs:
                assert [node.memory for node in store.add.call_args.args[0]] == ['A']
            if switch == 'on':
                store.soft_delete.assert_called_once_with(['a', 'b', 'w'], 'name', outputs)
        else:
            reader._process_string_fine.assert_called_once()
        with closing(sqlite3.connect(database)) as connection:
            rows = connection.execute('SELECT id,status FROM nodes ORDER BY id').fetchall()
        status = 'activated' if case == 'multi_error' else 'deleted'
        expected = [(key, status) for key in ('a', 'b', 'w')]
        assert rows == ([] if status == 'deleted' and switch == 'off' else expected)
        print(switch, case, rows)
        return
    if linked:
        assert reader._process_transfer_chat_data.call_count == 2
        graph = store.graph_store
        if switch == 'on':
            fields = {'status': 'deleted'}
            if outputs:
                fields['evolve_to'] = outputs
            updates = graph.update_node.call_args_list
            assert len(updates) == 3
            assert {entry.kwargs['id'] for entry in updates} == {'a', 'b', 'w'}
            assert all(entry.kwargs['fields'] == fields for entry in updates)
            graph.delete_node.assert_not_called()
        else:
            assert [entry.args[0] for entry in graph.delete_node.call_args_list] == ['a', 'b', 'w']
            graph.update_node.assert_not_called()
    if case == 'error' or switch == 'on':
        store.delete.assert_not_called()
    else:
        store.delete.assert_called_once_with(['a', 'b', 'w'], user_name='name')
    if case == 'error' or switch == 'off':
        store.soft_delete.assert_not_called()
    else:
        store.soft_delete.assert_called_once_with(['a', 'b', 'w'], 'name', outputs)
    print(switch, case, inputs, store.delete.call_args, store.soft_delete.call_args)


def dispatch(path, disabled):
    submit = load_pinned(
        path, 'memos/mem_scheduler/base_mixins/queue_ops.py', 'BaseSchedulerQueueMixin',
        'submit_messages', dict(logger=Mock(), ScheduleMessageItem=Item, suppress=suppress,
                                get_current_trace_id=lambda: None, get_current_api_path=lambda: None,
                                TaskPriorityLevel=Item(LEVEL_1=1)))
    scheduler = Mock(disabled_handlers={'read'} if disabled else set(), use_redis_queue=False)
    scheduler.orchestrator.get_task_priority.return_value = 2
    message = Item(label='read', timestamp=1, user_id='u', mem_cube_id='c', item_id='i', task_id='t')
    submit(scheduler, [message])
    scheduler.metrics.task_enqueued.assert_called_once()
    scheduler.status_tracker.task_submitted.assert_called_once()
    queue = scheduler.memos_message_queue.submit_messages
    if disabled:
        queue.assert_not_called()
        scheduler.orchestrator.get_task_priority.assert_not_called()
    else:
        queue.assert_called_once_with(messages=[message])
    print('disabled', disabled, 'queue calls', queue.call_count)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    for version in ('off', 'on'):
        for scenario in ('empty', 'nested', 'error', 'success', 'partial', 'all_fail', 'one_fail', 'none'):
            cleanup(sys.argv[1], version, scenario)
        for scenario in ('multi_error', 'multi_empty', 'parse_plain', 'parse_broken', 'parse_empty', 'parse_mixed'):
            with tempfile.TemporaryDirectory() as directory:
                cleanup(sys.argv[1], version, scenario, directory + '/nodes.db')
    for disabled in (False, True):
        dispatch(sys.argv[1], disabled)

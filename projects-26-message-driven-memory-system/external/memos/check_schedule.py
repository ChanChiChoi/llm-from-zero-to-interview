"""Run the pinned SingleCubeView scheduling method with a fake scheduler."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile


def load_pinned(path, name, owner, method, env):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != 'afba86729b86fca23010c6f1b467ed28c02948268d37373349baa514654a261a':
        raise ValueError('Expected MemoryOS 2.0.33 wheel')
    with ZipFile(io.BytesIO(data)) as archive:
        tree = ast.parse(archive.read(name))
    cube = tree
    if owner:
        cube, = [node for node in tree.body if getattr(node, 'name', '') == owner]
    tree.body = [node for node in cube.body if getattr(node, 'name', '') == method]
    exec(compile(tree, name, 'exec'), env)
    return env[method]


def load_method(path):
    env = dict(json=json, datetime=datetime, ScheduleMessageItem=SimpleNamespace,
               MEM_READ_TASK_LABEL='read', ADD_TASK_LABEL='add')
    return load_pinned(path, 'memos/multi_mem_cube/single_cube.py', 'SingleCubeView',
                       '_schedule_memory_tasks', env)


def check(schedule, mode, fail):
    view = Mock(cube_id='cube')
    request = SimpleNamespace(user_id='u', task_id='t', session_id='s', info={}, chat_history=[])
    submit = view.mem_scheduler.submit_messages
    fault = RuntimeError('submission failed')
    if fail:
        submit.side_effect = fault
    propagated = False
    try:
        schedule(view, request, object(), ['initial'], mode)
    except RuntimeError as error:
        if error is not fault:
            raise
        propagated = True
    submit.assert_called_once()
    message, = submit.call_args.kwargs['messages']
    actual = (message.label, json.loads(message.content), propagated, view.logger.error.call_count)
    expected = ('read' if mode == 'async' else 'add', ['initial'],
                fail and mode == 'sync', int(fail and mode == 'async'))
    if actual != expected:
        raise AssertionError((actual, expected))
    print(mode, 'fault' if fail else 'normal', actual)


if __name__ == '__main__':
    method = load_method(sys.argv[1])
    for mode in ('async', 'sync'):
        for fail in (False, True):
            check(method, mode, fail)

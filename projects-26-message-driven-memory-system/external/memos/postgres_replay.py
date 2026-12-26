"""Exercise the pinned PostgreSQL adapter against a disposable pgvector cluster."""

from __future__ import annotations

import ast
import hashlib
import io
import logging
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

import subprocess
from psycopg2.extensions import parse_dsn
from check_schedule import load_pinned


def delayed_read(path, store):
    log = Mock()
    get = load_pinned(path, 'memos/memories/textual/tree.py', 'TreeTextMemory', 'get',
                      dict(logger=log, TextualMemoryItem=SimpleNamespace,
                           TreeNodeTextualMemoryMetadata=SimpleNamespace))
    process = load_pinned(path, 'memos/mem_scheduler/task_schedule_modules/handlers/mem_read_handler.py',
                          'MemReadMessageHandler', '_process_memories_with_reader', dict(logger=log))
    tree = SimpleNamespace(graph_store=store)
    tree.get = get.__get__(tree)
    handler = Mock()
    transfer = handler.scheduler_context.get_mem_reader.return_value.fine_transfer_simple_mem
    transfer.side_effect = RuntimeError('stop at reader boundary')
    manager = 'memos.memories.textual.tree_text_memory.organize.manager'
    with patch.dict(sys.modules, {manager: SimpleNamespace(extract_working_binding_ids=lambda items: [])}):
        for key in ('a', 'b', 'c', 'd'):
            transfer.reset_mock()
            process(handler, [key], 'buyer', 'cube', tree, 'buyer')
            if key == 'c':
                transfer.assert_not_called()
            else:
                transfer.assert_called_once()
                node, = transfer.call_args.args[0]
                assert node.id == key and node.metadata.status == ('activated' if key == 'b' else 'deleted')
            print('delayed', key, 'reader calls', transfer.call_count)
    log.error.assert_not_called()


def adapter(path):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != 'afba86729b86fca23010c6f1b467ed28c02948268d37373349baa514654a261a':
        raise ValueError('Expected MemoryOS 2.0.33')
    name = 'memos/graph_dbs/postgres.py'
    with ZipFile(io.BytesIO(data)) as archive:
        tree = ast.parse(archive.read(name))
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.ImportFrom) and node.module.startswith('memos.'))]
    env = dict(BaseGraphDB=object, get_logger=logging.getLogger, __name__='pg_probe',
               require_python_package=lambda **kwargs: lambda method: method)
    exec(compile(tree, name, 'exec'), env)
    return env['PostgresGraphDB']


@contextmanager
def cluster(directory):
    if not os.getenv('MEMOS_PG_BIN'):
        import pgserver
        server = pgserver.get_server(directory)
        try:
            yield parse_dsn(server.get_uri())
        finally:
            server.cleanup()
        return
    binaries = Path(os.environ['MEMOS_PG_BIN']).resolve()
    data = Path(directory).resolve() / 'data'
    if not data.exists():
        subprocess.run([binaries / 'initdb', '-D', data, '-U', 'probe', '--no-locale',
                        '-E', 'UTF8', '-A', 'trust'], check=True, stdout=subprocess.DEVNULL)
    with tempfile.TemporaryDirectory(dir='/tmp', prefix='pg26-') as socket:
        command = [binaries / 'pg_ctl', '-D', data, '-w', '-s']
        subprocess.run([*command, 'start', '-l', data.parent / 'server.log', '-o',
                        f"-c listen_addresses='' -k {socket} -p 25432"], check=True)
        try:
            yield dict(host=socket, port=25432, dbname='postgres', user='probe')
        finally:
            subprocess.run([*command, 'stop', '-m', 'fast'], check=True)


@contextmanager
def open_store(cls, directory, dimension=3):
    with cluster(directory) as params:
        store = cls(SimpleNamespace(schema_name='probe', user_name='buyer', maxconn=6,
                                    host=params['host'], port=params.get('port', 5432),
                                    db_name=params['dbname'], user=params['user'],
                                    password='', embedding_dimension=dimension))
        try:
            yield store
        finally:
            store.close()


def visible(store):
    return {hit['id'] for hit in store.search_by_embedding([1., 0., 0.])}


def main(path):
    if not __debug__ or os.geteuid() == 0:
        raise RuntimeError('Run as a non-root user without -O')
    cls = adapter(path)
    with tempfile.TemporaryDirectory() as directory:
        with open_store(cls, directory) as store:
            for key, text, vector in [('a', '默认寄甲', [1., 0., 0.]),
                                      ('b', '改寄乙', [0.9, 0.1, 0.]),
                                      ('c', '本单寄丙', [0.8, 0., 0.2])]:
                store.add_node(key, text, {'status': 'activated', 'embedding': vector})
            assert visible(store) == {'a', 'b', 'c'}
            store.update_node('a', {'status': 'deleted', 'evolve_to': ['b']})
            assert visible(store) == {'b', 'c'}
            store.delete_node('c')
            store.add_node('d', '模拟撤回', {'status': 'activated', 'embedding': [1., 0., 0.]})
            store.update_node('d', {'status': 'deleted'})
            assert visible(store) == {'b'}
        with open_store(cls, directory) as store:
            assert visible(store) == {'b'}
            old = store.get_node('a')
            assert old['metadata']['status'] == 'deleted' and old['metadata']['evolve_to'] == ['b']
            assert store.get_node('b')['memory'] == '改寄乙'
            assert store.get_node('c') is None
            delayed_read(path, store)
            print('restart: default search=b, direct a=deleted -> b, c=absent')


if __name__ == '__main__':
    main(sys.argv[1])

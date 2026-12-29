"""Run Cognee 1.6.19's source-ref planner against recording adapters."""
from __future__ import annotations

import ast
import asyncio
import hashlib
import sys
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zipfile import ZipFile


async def main(path):
    expected = '26d1974e2e7747ae9ce9557a0c1ccc0e9ca793aa5cca9579994b0ad0483119fc'
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('wrong wheel')
    module = 'cognee/infrastructure/databases/unified/provenance_delete_planner.py'
    with ZipFile(path) as release:
        tree = ast.parse(release.read(module))
    names = {'_is_unowned', '_delete_vector_points', 'execute_source_ref_removal'}
    tree.body = [node for node in tree.body if getattr(node, 'name', None) in names]
    env = dict(SourceRefRemovalResult=SimpleNamespace, generate_node_id=str,
               _cleanup_orphaned_edge_types=AsyncMock(), _cleanup_orphaned_nodeset_tags=AsyncMock())
    exec(compile(tree, module, 'exec'), env)
    edge = namedtuple('Edge', 'source_id relationship_name target_id')('O', '适用', 'S1')
    for owners in (['旧版'], ['旧版', '附件']):
        graph, vector = AsyncMock(), AsyncMock()
        vector.has_collection.return_value = False
        result = await env['execute_source_ref_removal'](
            graph, vector, node_data={}, edge_data={edge: SimpleNamespace(source_ref_keys=owners)},
            refs_by_node={}, refs_by_edge={edge: ['旧版']})
        if len(owners) == 1:
            graph.delete_edge_triples.assert_awaited_once_with([edge])
            graph.remove_edge_source_refs.assert_not_awaited()
            assert result.deleted_edges == [edge]
        else:
            graph.remove_edge_source_refs.assert_awaited_once_with([edge], ['旧版'])
            graph.delete_edge_triples.assert_not_awaited()
            assert result.deleted_edges == []
        print(owners, graph.method_calls)


if __name__ == '__main__':
    asyncio.run(main(Path(sys.argv[1])))

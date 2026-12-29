"""Run explicitly with pytest and the Cognee 1.6.19 wheel."""
from collections import Counter
from math import hypot
import re

import pytest
from cognee.tests.e2e.incremental_update import test_chunk_ownership_semantics as backend

ownership_env = backend.ownership_env


@pytest.mark.asyncio
async def test_contract_revision(ownership_env):
    import cognee

    await backend.reset_backend_state()
    user, dataset, (document,) = await backend._ingest(
        'contract_revision', 'Order uses Alpha.\n\nVendor retains Archive.'
    )
    before = await backend._view(user, dataset)
    assert ('order', 'alpha') in before.precedes
    assert await backend._vector_has(user, dataset, 'Entity_name', before.entities['alpha'])
    result = await cognee.update(
        document, 'Order uses Bravo.\n\nVendor retains Archive.', dataset.id, user=user
    )
    assert result['status'] == 'incremental', result
    after = await backend._view(user, dataset)
    assert ('order', 'bravo') in after.precedes
    assert ('order', 'alpha') not in after.precedes
    assert ('vendor', 'archive') in after.precedes
    assert 'alpha' not in after.entities
    assert not await backend._vector_has(user, dataset, 'Entity_name', before.entities['alpha'])
    assert await backend._vector_has(user, dataset, 'Entity_name', after.entities['bravo'])


def ranked(view, query):
    def vector(text):
        return Counter(re.findall('[a-z]+', text.lower()))

    target = vector(query)

    def score(text):
        words = vector(text)
        dot = sum(words[word] * count for word, count in target.items())
        return dot / (hypot(*words.values()) * hypot(*target.values()))

    return sorted(view.chunks.values(), key=lambda text: (-score(text), text))[:2]


def walk(view, seed):
    evidence = []
    for _ in range(2):
        targets = [end for start, end in view.precedes if start == seed]
        if not targets:
            break
        end, = targets
        chunk, = view.edge_owners[seed, end]
        evidence.append(view.chunks[chunk])
        seed = end
    return evidence


@pytest.mark.asyncio
async def test_relation_budget(ownership_env):
    import cognee

    await backend.reset_backend_state()
    user, dataset, documents = await backend._ingest(
        'relation_budget', 'Order uses Master.', 'Master cites Annex.', 'Order delivery note.'
    )
    before = await backend._view(user, dataset)
    for query, seed in [('Master', 'master'), ('Order', 'order')]:
        vector, graph = ranked(before, query), walk(before, seed)
        print(query, vector, graph)
        assert any('Annex' in text for text in vector) == (seed == 'master')
        assert any('Annex' in text for text in graph)
    result = await cognee.update(documents[0], 'Order closed.', dataset.id, user=user)
    assert result['status'] == 'incremental'
    after = await backend._view(user, dataset)
    assert ('master', 'annex') in after.precedes
    assert not walk(after, 'order')
    print('withdrawn', ranked(after, 'Order'), walk(after, 'order'))

"""Replay PG-26 raw responses and vary only search scope within each pair."""
import json
import sys
from unittest.mock import patch
from functools import partial
from pathlib import Path

import torch
from address_bert_replay import Encoder, conversion_probe, main


def run(bert):
    rows = list(map(json.loads, Path('address-live-results.jsonl').read_text().splitlines()))
    answers = [row['raw'] for row in rows if 'messages' in row]
    texts = [row['text'] for row in rows if 'text' in row]
    assert len(answers) == len(texts) == 3
    pairs = iter(zip(texts, answers, strict=True))

    def generate(messages, **kwargs):
        text, answer = next(pairs)
        assert text in json.dumps(messages, ensure_ascii=False)
        return answer

    generate.replay = True
    encoder = Encoder(bert)
    probe = partial(conversion_probe, encoder=encoder, budgets=(1, 3),
                    scopes=('UserMemory', 'LongTermMemory', 'All'))
    from memos.api.handlers.search_handler import SearchHandler
    dedup = SearchHandler._dedup_text_memories

    def observe(handler, results, target_top_k):
        ids = [item['id'] for bucket in results['text_mem'] for item in bucket['memories']]
        decisions = []
        original = handler._is_unrelated

        def compare(index, selected, matrix, threshold):
            keep = original(index, selected, matrix, threshold)
            decisions.append(dict(candidate=ids[index], threshold=threshold, keep=bool(keep),
                                  scores={ids[prior]: float(matrix[index][prior]) for prior in selected}))
            return keep

        with patch.object(handler, '_is_unrelated', side_effect=compare):
            output = dedup(handler, results, target_top_k)
        print(json.dumps(dict(decisions=decisions, budget=target_top_k, ids=ids)), flush=True)
        return output

    with patch.object(SearchHandler, '_dedup_text_memories', observe):
        main('cpu-address-capture.jsonl', probe, encoder, generate=generate)
    assert next(pairs, None) is None


if __name__ == '__main__':
    torch.set_num_threads(4)
    run(sys.argv[1])

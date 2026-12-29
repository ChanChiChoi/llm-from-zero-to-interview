"""Separate trailing generation from schema errors without changing official scores."""

import argparse
import json
from collections import Counter
from pathlib import Path


def diagnose(directory: Path) -> dict:
    decoder = json.JSONDecoder()
    counts = Counter()
    seen = set()
    with (directory / 'dev-action-predictions.jsonl').open(encoding='utf-8') as predictions, (
        directory / 'verifier-predictions.jsonl'
    ).open(encoding='utf-8') as completions:
        for prediction, output in zip(map(json.loads, predictions), map(json.loads, completions), strict=True):
            key = prediction['sample_id']
            if key in seen or key != output['sample_id']:
                raise ValueError('Duplicate or misaligned prediction ID')
            seen.add(key)
            text = output['completion'].strip()
            action = None
            try:
                value, end = decoder.raw_decode(text)
            except json.JSONDecodeError:
                category = 'no_leading_json'
            else:
                category = 'wrong_schema'
                if isinstance(value, dict) and set(value) == {'action_name'}:
                    candidate = value['action_name']
                    if isinstance(candidate, str) and candidate:
                        action = candidate
                        category = 'strict' if end == len(text) else 'trailing_text'
            strict_action = action if category == 'strict' else None
            if strict_action != prediction['predicted_action_name']:
                raise ValueError('Recomputed action disagrees with saved prediction')
            counts[category] += 1
            if action is not None and action == prediction['gold_action_name']:
                counts[category + '_matching_action'] += 1
    if not seen:
        raise ValueError('No predictions')
    return {'rows': len(seen), **counts}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    print(json.dumps(diagnose(parser.parse_args().directory), sort_keys=True))

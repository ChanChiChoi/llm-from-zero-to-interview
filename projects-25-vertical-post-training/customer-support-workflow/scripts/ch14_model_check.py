import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / 'artifacts/ch14-data'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True, dtype=torch.bfloat16).to(device).eval()
    assert model.config.model_type == 'qwen3' and model.config.hidden_size == 2048
    sizes = {}
    for split in ('train', 'validation'):
        path = root / f'{split}.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        families = {row['family'] for row in rows}
        if split == 'train':
            training = families
        else:
            assert training.isdisjoint(families)
        total = 0
        weighted = 0.0
        with torch.inference_mode():
            for start in range(0, len(rows), 8):
                batch = rows[start:start + 8]
                length = max(len(row['labels']) for row in batch)
                ids = torch.zeros((len(batch), length), dtype=torch.long)
                mask = torch.zeros_like(ids)
                labels = torch.full_like(ids, -100)
                for index, row in enumerate(batch):
                    size = len(row['labels'])
                    ids[index, :size] = torch.tensor(row['input_ids'])
                    mask[index, :size] = 1
                    labels[index, :size] = torch.tensor(row['labels'])
                loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device), use_cache=False).loss.item()
                assert math.isfinite(loss)
                tokens = (labels[:, 1:] != -100).sum().item()
                total += tokens
                weighted += loss * tokens
        sizes[split] = dict(rows=len(rows), tokens=total, loss=round(weighted / total, 5), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(split, sizes[split], flush=True)
    result = dict(device=device, parameters=sum(param.numel() for param in model.parameters()), splits=sizes)
    (root / 'model-check.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()

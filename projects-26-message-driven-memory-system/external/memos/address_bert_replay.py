"""Offline Chinese BERT mean pooling for both add and search."""
import hashlib
import json
import sys
from functools import partial
from pathlib import Path

import torch
from transformers import BertModel, BertTokenizerFast

from address_search_replay import conversion_probe, main


class Encoder:
    def __init__(self, path):
        self.tokenizer = BertTokenizerFast.from_pretrained(path, local_files_only=True)
        self.model = BertModel.from_pretrained(path, local_files_only=True, use_safetensors=True,
                                               add_pooling_layer=False).eval()
        self.dimension = self.model.config.hidden_size
        hashes = {}
        for name in ('model.safetensors', 'vocab.txt', 'config.json'):
            with (Path(path) / name).open('rb') as source:
                hashes[name] = hashlib.file_digest(source, 'sha256').hexdigest()
        print(json.dumps(dict(hashes=hashes, dimension=self.dimension)), flush=True)

    @torch.inference_mode()
    def embed(self, texts, **kwargs):
        assert not isinstance(texts, str)
        batch = self.tokenizer(texts, padding=True, return_tensors='pt', return_special_tokens_mask=True)
        mask = (batch['attention_mask'] - batch.pop('special_tokens_mask')).unsqueeze(-1)
        hidden = self.model(**batch).last_hidden_state
        vectors = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1))
        assert torch.isfinite(vectors).all()
        print(json.dumps(dict(encoded=texts), ensure_ascii=False), flush=True)
        return vectors.tolist()


if __name__ == '__main__':
    torch.set_num_threads(4)
    encoder = Encoder(sys.argv[2])
    queries = None
    if '--paraphrases' in sys.argv:
        queries = ('本单寄到哪里？', '下一单默认寄到哪里？',
                   '这单寄到哪里？', '下一单寄到哪里？',
                   '这次订单的收货地址是什么？', '下次订单的收货地址是什么？',
                   '这单应该发往何处？', '下单时若无新指示，下一单应该发往何处？',
                   '本次订单送到哪儿？', '下次订单送到哪儿？',
                   '请确认当前订单的配送地点。', '请确认下一笔订单的默认配送地点。')
    budgets = (1, 2, 3) if '--budgets' in sys.argv else (1,)
    main(sys.argv[1], partial(conversion_probe, encoder=encoder, queries=queries, budgets=budgets), encoder,
         rephrase='--rephrase-write' in sys.argv)

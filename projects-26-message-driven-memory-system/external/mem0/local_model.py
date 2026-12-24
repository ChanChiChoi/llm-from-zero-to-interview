"""Compare verbatim and generated facts with the same local model vectors."""
import json
import os
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MESSAGES = ['默认寄到甲地', '从今天起默认寄到乙地', '这单临时寄到丙地']
QUESTIONS = ['修改前默认寄到哪里？', '这单寄到哪里？', '下一单默认寄到哪里？',
             '原先的常用收货地址是什么？', '本次包裹该送往何处？', '以后照常发货用哪个地址？']


class Local:
    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.float32).eval()

    def tokens(self, text):
        return self.tokenizer(text, return_tensors='pt').input_ids

    def embed(self, text, *args, **kwargs):
        return self.model.model(self.tokens(text)).last_hidden_state[0].mean(0).tolist()

    def embed_batch(self, texts, *args, **kwargs):
        return [self.embed(text) for text in texts]

    def generate_response(self, **kwargs):
        prompt = ('将用户的话改成一条独立事实，保留时间和范围。\n用户：我喜欢咖啡\n事实：用户喜欢咖啡。'
                  '\n用户：这次送到东门\n事实：用户这次要求送到东门。\n用户：' + self.message + '\n事实：')
        tokens = self.tokens(prompt)
        output = self.model.generate(tokens, attention_mask=torch.ones_like(tokens), do_sample=False,
                                     max_new_tokens=32, pad_token_id=self.tokenizer.eos_token_id,
                                     stop_strings=['\n'], tokenizer=self.tokenizer)
        fact = self.tokenizer.decode(output[0, tokens.size(1):], skip_special_tokens=True).partition('\n')[0].strip()
        print('extracted', repr(fact))
        return json.dumps({'memory': [{'text': fact}] if fact else []})


def run(local, infer, root):
    from mem0.memory import main
    with (
        patch.object(main.EmbedderFactory, 'create', return_value=local),
        patch.object(main.LlmFactory, 'create', return_value=local),
        patch.object(main, 'extract_entities_batch', side_effect=lambda texts: [[] for text in texts]),
        patch.object(main, 'extract_entities', return_value=[]),
        patch.object(main, 'lemmatize_for_bm25', side_effect=lambda text: text),
    ):
        store = main.Memory.from_config({'history_db_path': root + '/history.db', 'vector_store': {
            'provider': 'qdrant', 'config': {'path': root + '/vectors', 'embedding_model_dims': local.model.config.hidden_size}}})
        try:
            for text in MESSAGES:
                local.message = text
                result = store.add([{'role': 'user', 'content': text}], user_id='demo', infer=infer)
                print('added', [row['memory'] for row in result['results']])
            for query in QUESTIONS:
                rows = store.search(query, filters={'user_id': 'demo'}, top_k=3, threshold=0.1)['results']
                print(query, [(row['memory'], round(row['score'], 4)) for row in rows])
        finally:
            store.db.close()
            store.vector_store.client.close()


if __name__ == '__main__':
    torch.set_num_threads(8)
    with torch.inference_mode(), TemporaryDirectory() as home:
        os.environ.update(MEM0_DIR=home, MEM0_TELEMETRY='false')
        local = Local(sys.argv[1])
        for infer in [False, True]:
            with TemporaryDirectory() as root:
                run(local, infer, root)

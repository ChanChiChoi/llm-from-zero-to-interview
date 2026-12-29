"""Live CPU generation from native MemOS prompts, without response repair."""
import hashlib
import json
import sys
from functools import partial
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from address_bert_replay import Encoder, conversion_probe, main


def run(capture, bert, path):
    encoder = Encoder(bert)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
        use_safetensors=True, dtype=torch.float32).eval()
    with (Path(path) / 'model.safetensors').open('rb') as source:
        print(json.dumps(dict(weights=hashlib.file_digest(source, 'sha256').hexdigest())), flush=True)

    @torch.inference_mode()
    def generate(messages, **kwargs):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors='pt')
        generated = model.generate(**inputs, max_new_tokens=384, do_sample=False)
        tokens = generated[0, inputs.input_ids.shape[1]:]
        raw = tokenizer.decode(tokens, skip_special_tokens=True)
        print(json.dumps(dict(messages=messages, raw=raw, tokens=len(tokens)),
                         ensure_ascii=False), flush=True)
        return raw

    main(capture, partial(conversion_probe, encoder=encoder, budgets=(1, 3)), encoder,
         generate=generate)


if __name__ == '__main__':
    torch.set_num_threads(6)
    run(*sys.argv[1:])

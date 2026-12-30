"""Generate offline answers to captured Reader prompts, without JSON repair."""
import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    path = sys.argv[1]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float32 if '--fp32' in sys.argv else torch.float16,
        attn_implementation='eager'
    ).to('cpu').eval()
    for line in sys.stdin:
        if not line.startswith('{"text":'):
            continue
        row = json.loads(line)
        batch = tokenizer.apply_chat_template(row['messages'], add_generation_prompt=True,
                                              return_tensors='pt', return_dict=True).to('cpu')
        with torch.inference_mode():
            output = model.generate(**batch, do_sample=False, max_new_tokens=128,
                                repetition_penalty=1.08, no_repeat_ngram_size=3,
                                eos_token_id=tokenizer.eos_token_id,
                                pad_token_id=tokenizer.pad_token_id)
        tokens = output[0, batch.input_ids.shape[1]:]
        row['raw'] = tokenizer.decode(tokens, skip_special_tokens=True)
        row['tokens'] = len(tokens)
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

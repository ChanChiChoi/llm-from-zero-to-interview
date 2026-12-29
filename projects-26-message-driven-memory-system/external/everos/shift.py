"""Run the three-message shift case with EverOS's pinned extraction operators."""
import asyncio
import sys

import torch
from everalgo.llm import LLMOutputError
from everalgo.types.memories import Episode
from everalgo.types.chat import ChatMessage
from everalgo.user_memory import BoundaryDetector, Cuts, EpisodeExtractor, ProfileExtractor, to_memcells
from transformers import AutoModelForCausalLM, AutoTokenizer


class Local:
    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.float32
        ).eval()

    async def achat(self, messages, **options):
        chat = [message.model_dump(mode='json', exclude_none=True) for message in messages]
        batch = self.tokenizer.apply_chat_template(
            chat, add_generation_prompt=True, return_tensors='pt', return_dict=True
        )
        with torch.inference_mode():
            output = self.model.generate(**batch, max_new_tokens=getattr(self, 'budget', 96), do_sample=False)
        text = self.tokenizer.decode(output[0, batch.input_ids.shape[1]:], skip_special_tokens=True)
        print('raw', repr(text), flush=True)
        return text


async def main():
    llm = Local(sys.argv[1])
    if len(sys.argv) == 3:
        llm.budget = int(sys.argv[2])
        episode = Episode(owner_id=None, episode='今天甲替乙值班', subject='甲的值班时间',
                          summary='今天甲替乙值班', timestamp=1798531202000)
        return await profiles(llm, [episode])
    rows = [('甲', '今天我替乙值班'), ('乙', '收到'), ('甲', '仅今天')]
    items = [ChatMessage(id=str(index), role='user', sender_name=name, sender_id=name,
                         timestamp=1798531200000 + index * 1000, content=text)
             for index, (name, text) in enumerate(rows)]
    try:
        cuts = await BoundaryDetector(llm=llm).adetect_batch(items, is_final=True)
        print('cuts', cuts)
    except LLMOutputError as error:
        print('controlled single segment after boundary error:', repr(error))
        cuts = Cuts([3], 3)
    episodes = []
    for cell in to_memcells(items, cuts):
        try:
            episode = await EpisodeExtractor(llm=llm).aextract(cell, sender_id=None, output_language='Chinese')
        except LLMOutputError as error:
            print('controlled episode after error:', repr(error))
            episodes = [Episode(owner_id=None, episode='甲今天替乙值班，乙回复收到。甲强调仅今天。',
                                summary='甲仅今天替乙值班', timestamp=items[0].timestamp)]
            break
        print('episode', episode, flush=True)
        episodes.append(episode)
    await profiles(llm, episodes)


async def profiles(llm, episodes):
    for owner in ('甲', '乙'):
        print('owner', owner, 'before=None', flush=True)
        try:
            result = await ProfileExtractor(llm=llm).aextract_from_episodes(
                episodes, owner_id=owner, owner_name=owner, output_language='Chinese'
            )
            print('profile', result)
        except LLMOutputError as error:
            print('profile error', repr(error))


if __name__ == '__main__':
    asyncio.run(main())

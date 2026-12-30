"""Controlled speaker context and profile correction probes."""
import asyncio
import json
from importlib.metadata import version

from everalgo.types.chat import ChatMessage
from everalgo.types.memories import Episode, Profile
from everalgo.user_memory import Cuts, EpisodeExtractor, ProfileExtractor, to_memcells


class Replay:
    def __init__(self, reply):
        self.reply = reply
        self.requests = []

    async def achat(self, messages, **options):
        self.requests.append('\n'.join(message.content for message in messages))
        return json.dumps(self.reply, ensure_ascii=False)


async def main():
    assert version('everalgo-user-memory') == '0.10.1'
    stamp = 1798531200000
    wrong = '甲同意小王提出的改寄乙。'
    for context, split in [('联系人是小王。', False), ('联系人是小王和小李。', False), ('联系人是小王。', True)]:
        for stance in ('没同意', '同意'):
            quote = f'他说“改寄乙”，我{stance}。'
            rows = [ChatMessage(id=str(index), sender_id='甲', sender_name='甲', role='user',
                                content=text, timestamp=stamp + index * 1000)
                    for index, text in enumerate((context, quote))]
            cell = list(to_memcells(rows, Cuts([1, 2] if split else [2], 2)))[-1]
            model = Replay(dict(title='改址', content=wrong))
            result = await EpisodeExtractor(llm=model).aextract(cell, sender_id=None, output_language='Chinese')
            prompt, = model.requests
            assert quote in prompt and (context in prompt) == (not split)
            assert result.episode == result.summary == wrong
            print(context, split, stance, result.episode)

    correction = '甲澄清：你记错了，我当时并没有同意改地址。'
    other = '甲希望周五送货。'
    episode = Episode(owner_id=None, episode=correction, summary=correction, timestamp=stamp + 1000)
    for delete in (False, True):
        old = Profile(owner_id='甲', summary='', timestamp=stamp,
                      explicit_info=[dict(description=text, category='配送') for text in (wrong, other)])
        operation = dict(action='delete', type='explicit_info', index=0, reason='甲明确否认')
        model = Replay(dict(operations=[operation] if delete else []))
        updated = await ProfileExtractor(llm=model).aextract_from_episodes(
            [episode], owner_id='甲', owner_name='甲', old_profile=old, output_language='Chinese')
        assert any(correction in prompt and wrong in prompt for prompt in model.requests)
        texts = [entry.description for entry in updated.explicit_info]
        print('delete', delete, texts)
        assert texts == ([other] if delete else [wrong, other])


if __name__ == '__main__':
    asyncio.run(main())

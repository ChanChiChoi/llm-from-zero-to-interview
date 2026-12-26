"""Native fine extraction, with either literal JSON or offline generation."""
import json
import sys
from unittest.mock import Mock, patch

from transformers import AutoTokenizer
from chonkie.tokenizer import AutoTokenizer as ChonkieTokenizer

import memos
from memos.configs.mem_reader import MultiModalStructMemReaderConfig
from memos.mem_reader.multi_modal_struct import MultiModalStructMemReader
from memos.mem_reader.simple_struct import EmbedderFactory, LLMFactory


def reader_for(model, encoder=None):
    config = MultiModalStructMemReaderConfig(
        llm={'backend': 'ollama', 'config': {'model_name_or_path': 'local'}},
        embedder={'backend': 'ollama', 'config': {'model_name_or_path': 'local'}},
        chunker={'backend': 'sentence', 'config': {
            'save_rawfile': False}})
    if encoder is None:
        encoder = Mock()
        encoder.embed.side_effect = lambda texts: [[1., 0., 0.] for text in texts]
    tokenizer = AutoTokenizer.from_pretrained('/tmp/26snap', local_files_only=True)
    chonkie_tokenizer = ChonkieTokenizer(tokenizer)
    with patch('chonkie.chunker.base.AutoTokenizer', return_value=chonkie_tokenizer), \
            patch.object(LLMFactory, 'from_config', return_value=model), \
            patch.object(EmbedderFactory, 'from_config', return_value=encoder):
        return MultiModalStructMemReader(config)


def main():
    assert memos.__version__ == '2.0.33'
    model = Mock()
    reader = reader_for(model)
    for text in ['默认寄到甲地', '从今天起默认寄到乙地', '这单临时寄到丙地']:
        def generate(messages, **kwargs):
            response = json.dumps({'memory list': [{'key': '地址', 'value': text,
                'memory_type': 'UserMemory', 'tags': ['地址']}]}, ensure_ascii=False)
            print(json.dumps({'text': text, 'messages': messages, 'raw': response},
                             ensure_ascii=False), flush=True)
            return response

        model.generate.side_effect = generate
        model.generate.reset_mock()
        groups = reader.get_memory([[{'role': 'user', 'content': text}]], type='chat',
            info={'user_id': 'buyer', 'session_id': 'case'}, mode='fine', user_name='buyer')
        print('RESULT', text, model.generate.call_count,
              [node.memory for group in groups for node in group], file=sys.stderr)
        assert model.generate.called


if __name__ == '__main__':
    main()

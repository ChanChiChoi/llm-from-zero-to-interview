"""Probe the pinned chat parser with controlled model responses."""

import concurrent.futures
import json
import re
import sys
import traceback
from types import SimpleNamespace as Item
from unittest.mock import Mock

from check_schedule import load_pinned


def attach_parser(path, reader):
    log = Mock()
    parser = load_pinned(path, 'memos/mem_reader/utils.py', None, 'parse_json_result',
                         dict(json=json, re=re, logger=log))
    env = dict(timed=lambda method: method, logger=log, concurrent=concurrent,
               traceback=traceback, TextualMemoryItem=Item,
               ContextThreadPoolExecutor=concurrent.futures.ThreadPoolExecutor,
               PROMPT_DICT={'chat': {'en': '${conversation}', 'en_example': ''}},
               detect_lang=lambda text: 'en', parse_json_result=parser,
               trigger_hook=Mock(return_value=None), trigger_single_hook=Mock(return_value=False), H=Mock())
    reader.config.remove_prompt_example = False
    reader._get_maybe_merged_memory.side_effect = lambda **args: args['extracted_memory_dict']
    reader._make_memory_item.side_effect = lambda **args: Item(**args)
    reader._relate_preceding_following_rawfile_memories.side_effect = lambda items: items
    for name in ('_get_llm_response', '_process_string_fine', '_determine_prompt_type'):
        method = load_pinned(path, 'memos/mem_reader/multi_modal_struct.py',
                             'MultiModalStructMemReader', name, env)
        setattr(reader, name, method.__get__(reader))
    return log


def check(path):
    reader = Mock(memory_version_switch='off', save_rawfile=False)
    log = attach_parser(path, reader)
    raw = 'Only for this order: B'
    item = Item(memory=raw, metadata=Item(sources=[]))
    for label, response, expected in [
        ('timeout', TimeoutError(), [raw]), ('plain', 'not json', []),
        ('broken', '{bad}', []), ('empty', '{"memory list":[]}', []),
        ('valid', '{"memory list":[{"value":"B"}]}', ['B']),
    ]:
        reader.llm.generate = Mock(side_effect=[response])
        log.reset_mock()
        nodes = reader._process_string_fine([item], {})
        reader.llm.generate.assert_called_once()
        values = [node.value for node in nodes]
        if values != expected or log.error.call_count != int(label == 'timeout'):
            raise AssertionError((label, values, log.error.call_args_list))
        print(label, values)


if __name__ == '__main__':
    check(sys.argv[1])

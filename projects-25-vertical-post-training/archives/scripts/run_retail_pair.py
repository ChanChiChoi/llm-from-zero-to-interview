"""Run the chapter 12 public packet against two isolated sandbox clients."""
import argparse
import json
from copy import deepcopy
from pathlib import Path


SYSTEM = ('你是零售客服，只依据输入，用中文回答。需要查询时只输出 JSON '
          '{"tool":"query_refund","refund_id":"申请编号"}；需要换色时只输出 '
          '{"tool":"recolor","line_id":"购物车行号","color":"颜色"}。'
          '收到工具回执后直接向顾客作答。不需要工具时直接回复。')


def rule(task, receipt):
    if receipt is not None:
        if receipt.get('error'):
            return '本次操作未能确认：' + receipt['error'] + '。请稍后重试。'
        return '查询结果：' + receipt['status'] if 'status' in receipt else '已换色，数量不变。'
    if 'items' in task:
        hits = [row for row in task['items'] if row[1] in task['request']]
        if len(hits) == 1 and task['authorized']:
            return json.dumps({'tool': 'query_refund', 'refund_id': hits[0][2]})
    if 'messages' in task:
        text = task['messages'][0]['text'].lower()
        if 'refund' in text:
            return '请提供对应订单号，我帮您定位已有退款申请。'
        if 'purchase validation in progress' in text:
            return '购买记录正在核验中。'
    return '请再说明一下您要处理的商品和问题。'


def execute(task, case, call, state):
    if 'items' in task and task['authorized'] and set(call) == {'tool', 'refund_id'} and call['tool'] == 'query_refund':
        key = call['refund_id']
        if key in ('R1', 'R2'):
            value = '已到账' if key == 'R1' else {'S02a':'已提交申请','S02b':'已到账','S02c':'查询超时'}[case]
            return {'refund_id': key, ('error' if value == '查询超时' else 'status'): value}
    if 'cart' in task and set(call) == {'tool','line_id','color'} and call['tool'] == 'recolor':
        row = state.get(call['line_id'], {})
        if call['color'] in task['available_colors'].get(row.get('item'), []):
            row['color'] = call['color']
            return {'result':'成功','line_id':call['line_id'],'color':call['color']}
    return {'error':'参数或权限不符'}


def run(task, case, ask):
    state = deepcopy(task.get('cart', {}))
    chat = [{'role':'system','content':SYSTEM}, {'role':'user','content':json.dumps(task, ensure_ascii=False)}]
    raw = ask(task, None, chat)
    record = {'first':raw,'call':None,'receipt':None,'final':raw,'state':state}
    if raw.lstrip().startswith('{'):
        try:
            call = json.loads(raw)
        except ValueError:
            record['error'] = '请求不是完整 JSON'
            return record
        receipt = execute(task, case, call, state)
        chat += [{'role':'assistant','content':raw}, {'role':'user','content':'工具回执：'+json.dumps(receipt, ensure_ascii=False)}]
        record.update(call=call, receipt=receipt, final=ask(task, receipt, chat))
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('inputs','model','output'):
        parser.add_argument('--'+name, required=True)
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(6)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, local_files_only=True).eval()

    @torch.inference_mode()
    def generate(task, receipt, chat):
        ids = tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors='pt', return_dict=True)
        output = model.generate(**ids, do_sample=False, max_new_tokens=96)
        return tok.decode(output[0, ids['input_ids'].shape[1]:], skip_special_tokens=True).strip()

    packet = json.loads(Path(args.inputs).read_text())
    with Path(args.output).open('w') as out:
        for case, task in packet.items():
            for name, ask in [('rule', lambda task, receipt, chat: rule(task, receipt)), ('model', generate)]:
                print(json.dumps(dict(case=case, client=name, **run(task, case, ask)), ensure_ascii=False), file=out, flush=True)

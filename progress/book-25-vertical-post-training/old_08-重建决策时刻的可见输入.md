# 第八章　重建决策时刻的可见输入

## 本章中心

第七章找回了完整会话。本章把时间退到客服即将回复的那一刻，从原件中提取助手当时能看到的消息，验证它既没有提前读到答案，也没有漏掉已经收到的操作结果。

## 8.0 本章背景

顾客刚说完“谢谢你尽力帮我”。现在轮到助手回答。它能不能告诉顾客，经理已经收到通知？

如果只把聊天窗口最后几行交给助手，它看到的是客服索要电话号码，顾客提供号码、表示等消息，随后道谢。顾客愿意等，能说明客服已经把事情转交出去了吗？还差一条记录。第七章在两句顾客消息之间找到了它：后台返回了“已通知经理”。

另一种做法是把整段会话交给助手。这次它能看到后台结果，却也读到了原客服接下来怎么回答。即使助手一字不差地说出了原话，我们也分辨不出它是读懂了操作结果，还是照着后文抄了一遍。

第一种做法让助手少知道了一件已经办过的事，第二种让它多知道了自己的下一句话。我们要从同一份原件中取出第三种输入：**让助手站在事件 26 之后、事件 27 之前，看到按本次产品约定应当提供给它的历史。** 这份固定下来的消息序列，就是本章要交付的决策输入快照。

## 8.1 先确定要重放哪一步，再切开会话

### 把待生成的答复放在分界线外

第七章交来的地址是 `train / 3592 / delexed`。先把末尾九条记录摊开。右栏是我们做数据时的处理决定，助手不会看到这列，也不会看到分界线以后的三条原文。

| 原事件号 | 来源 | 原文与译文 | 重放事件 27 时怎样处理 |
|---:|---|---|---|
| 21 | 客服 | i'd just need your phone number.（我只需要您的电话号码。） | 保留转交建议。 |
| 22 | 顾客 | `<phone>`（电话号码已隐去） | 保留索取电话的请求。 |
| 23 | **后台动作** | details of `<phone>` have been entered.（已录入电话号码。） | 保留顾客提供号码的消息。 |
| 24 | **后台动作** | the manager has been notified.（已通知经理。） | 保留录入结果。 |
| 25 | 顾客 | i'll look forward to hearing from them.（那我就等对方的消息了。） | 保留通知结果。 |
| 26 | 顾客 | thanks for trying to help.（谢谢你尽力帮我。） | 保留顾客的期待。 |
| 27 | 客服 | ok, i have let my manager know, they will give you a call. sorry i couldn't be of more assistance!（好的，我已经通知经理了，经理会给您打电话。很抱歉没能帮上更多忙！） | 保留，这是最后一条输入。 |
| 28 | 客服 | have a great night!（祝您今晚愉快！） | 待生成的答复，另存。 |
| 29 | 顾客 | that's it. take care.（就这些了，保重。） | 后续问候，不可见。 |

事件 27 是我们希望助手自己说出的那句话。它的位置决定了前面可以取多长。如果从结尾往回数，删掉最后两条，实际删掉的只是客服祝晚安和顾客告别，真正要生成的答复原封不动地留在输入末尾。

### 在同一份原件上试三种切法

下面的代码可以从仓库根目录独立运行，不需要保留上一章的 Python 会话。先按编号找到唯一的会话，再检查原事件号。这样即使传来的是一份删过后台动作的聊天导出，也不会不声不响地把聊天行号当成原事件号。

```python
import gzip
import json
from collections import Counter

with gzip.open('data/abcd_v1.1.json.gz', 'rt', encoding='utf-8') as stream:
    train = json.load(stream)['train']
found = [row for row in train if str(row['convo_id']) == '3592']
assert len(found) == 1
record = found[0]
events = record['delexed']
assert [item['turn_count'] for item in events] == list(range(1, 30))

def history_before(source, target):
    assert sum(item['turn_count'] == target for item in source) == 1
    return [item for item in source if item['turn_count'] < target]

history = history_before(events, 27)
chat_only = [item for item in history if item['speaker'] != 'action']
for sample in (events[:-2], chat_only, history):
    numbers = [item['turn_count'] for item in sample]
    print(len(sample), numbers[-1], 24 in numbers, 27 in numbers)
```

四个输出依次是记录数、最后一个原事件号、是否包含通知动作、是否包含待生成的答复。把实际输出放在一起，能看到只检查最后一行会漏掉什么。

| 取法 | 记录数 | 末事件 | 有通知动作 24 | 有原答复 27 |
|---|---:|---:|---|---|
| 从完整记录末尾删两条 | 27 | 27 | 是 | 是 |
| 取 27 之前的记录，再删除所有动作 | 22 | 26 | 否 | 否 |
| 取原事件号小于 27 的全部记录 | 26 | 26 | 是 | 否 |

后两份材料都以顾客道谢结束。只抽查输入的最后一句，两份都会通过。可一旦要回答“是不是已经通知了经理”，它们能提供的依据就不同了。

**只保留聊天消息一定是错的吗？**

如果公司的助手只能读聊天窗口，第二份恰好更接近它的实际处境。问题出在给它这样的输入，却仍要求它像能查看后台的客服一样确认操作成功。此时要么接入操作回执，要么让助手先查询或说明尚需核实。不能在离线实验里悄悄多给一条回执，等上线以后再让助手自己猜。

本章采用第三种取法，约定助手能按记录顺序收到历史动作返回。这个约定让我们能重放“读到结果后怎样答复”，但不能据此声称已经还原了原客服使用的全部界面。

## 8.2 把原始事件转换成助手能读的消息

### 原件中的一行，比聊天窗口多了什么？

先看最关键的事件 24。下面是从文件中取出的整条记录，保留了全部五个字段。我们关心的英文是 `the manager has been notified.`（已通知经理。），但如果把整行塞进提示，助手还会收到下面那串任务标注。

```json
{
  "speaker": "action",
  "text": "the manager has been notified.",
  "turn_count": 24,
  "targets": ["return_size", "take_action", "notify-team", ["manager"], -1],
  "candidates": []
}
```

`text` 是系统给出的结果。`targets` 里却同时写着这段会话属于哪类退货、采取了什么动作、动作对象是谁。区别在事件 24 上还不算醒目，因为通知结果已经明说了经理。把时间往前移到顾客刚说“我想退一件商品”的事件 3，就容易看出问题：顾客到事件 8 才说尺码不对，事件 3 的标签里却已经有了 `return_size`。

我们直接检查前 26 条。这里把“有这个字段”和“这个字段有内容”分开数，避免因为事件 24 的候选列表恰好为空，就推断整段记录都没有候选项。

```python
for key in history[0]:
    present = sum(key in item for item in history)
    nonempty = sum(bool(item.get(key)) for item in history)
    print(key, present, nonempty)
print(history[2]['targets'][0])
print([item['turn_count'] for item in history if item['candidates']])
```

| 字段 | 存在 / 非空 | 在本次回放中的用途 |
|---|---:|---|
| `speaker` | 26 / 26 | 交给助手，区分顾客、客服和后台。 |
| `text` | 26 / 26 | 交给助手，保留原意，遮盖残留的姓名。 |
| `turn_count` | 26 / 26 | 用来切分、核查顺序和回查，不写进消息。 |
| `targets` | 26 / 26 | 留在原件中。事件 3 的首项实测为 `return_size`。 |
| `candidates` | 26 / 10 | 留在原件中。非空的是事件 1、2、4、6、9、14、16、18、20、21。 |

按 [ABCD 的字段说明](https://github.com/asappresearch/abcd)，`candidates` 存的是供话语排序任务使用的候选编号，不是已经展开的客服答复。我们现在要依据历史生成下一句，没有给助手配置候选库，所以这组编号不进输入。历史标签同样不等于事件 27 的答案；排除它们的理由是本次产品没有提供这些人工标注。

还要注意外面的一层。会话的 `scenario` 包含 `personal`、`order`、`product`、`flow` 和 `subflow`。如果程序先把 `scenario` 拼成一段“顾客背景”，再附上处理干净的消息列表，尺码退货这个标签又会从开头绕回来。即便企业确实有订单查询接口，也应使用当时实际查询得到的字段，不能拿整份场景设定代替查询结果。

### 只取允许进入输入的两个字段

从空列表开始构造新消息，不在原始字典上逐个删键。这样，哪天导出多了一列“最终处理结果”，它也不会自动跟着旧代码进入输入。下面沿用第七章核对过的姓名替换规则。

```python
def make_messages(source, target):
    past = history_before(source, target)
    name = next(item['text'] for item in past if item['turn_count'] == 5)
    messages = []
    for item in past:
        text = item['text'].replace(name, '<name>').replace(name.split()[0], '<name>')
        messages.append({'speaker': item['speaker'], 'text': text})
    return messages

messages = make_messages(events, 27)
assert all(set(msg) == {'speaker', 'text'} for msg in messages)
print(json.dumps(messages[23], ensure_ascii=False))
```

```json
{"speaker": "action", "text": "the manager has been notified."}
```

现在事件 24 只剩两项。留下 `action` 很重要：如果同样一句“已通知经理”出自顾客转述，助手拿到的是顾客的说法；这里则是后台返回。把角色删掉只拼正文，两种来源就无法区分了。

上面的姓名替换只适用于已经逐条检查过的 3592，且目标必须在事件 5 之后。另一段对话的第 5 条可能是商品名，不能照搬这个位置批量替换。对企业数据，字段筛选和文本脱敏要分别检查：即便消息字典只剩两个键，电话、姓名仍可能出现在自由文本里。

## 8.3 把时间向前拨一条，检查通知何时可见

### 只改变一件事：让后台多返回一条结果

假如程序误把“小于目标号”写成“小于等于目标号”，助手会在决定是否通知经理之前就看到通知成功。只检查最终的事件 27 快照，很难察觉通知究竟是在哪一步进入输入的。为此我们把同一段记录停在相邻两个位置，再回到最终要交付的位置。

```python
before = make_messages(events, 24)
after = make_messages(events, 25)
for window in (before, after, messages):
    actions = [msg for msg in window if msg['speaker'] == 'action']
    print(len(window), len(actions), window[-1]['text'])
assert after[:-1] == before
assert after[-1] == {'speaker': 'action', 'text': 'the manager has been notified.'}
assert messages[:24] == after
```

| 停在哪里 | 消息 / 动作 | 实际最后一条 | 此刻能查到的操作结果 |
|---|---:|---|---|
| 23 后，24 尚未发生 | 23 / 3 | details of `<phone>` have been entered.（已录入电话号码。） | 有号码录入记录，还没有通知结果。 |
| 24 后，25 尚未发生 | 24 / 4 | the manager has been notified.（已通知经理。） | 新增且只新增了通知结果。 |
| 26 后，准备生成 27 | 26 / 4 | thanks for trying to help.（谢谢你尽力帮我。） | 顾客又说了两句话，后台没有新增结果。 |

这里用事件 25 之前的位置做检查，不是让客服模型扮演顾客。把两个列表首尾对齐，前 23 项完全一致，只有第二份多出一条 `action`。这比检查输入中是否有 `manager` 更可靠：早在事件 20，客服就已经说过可以转交经理。只搜这个词，通知之前也会误报成功。

**假如企业的通知请求已经发出，成功回执却晚了两秒才到，回放时用哪个时间？**

假设客服在 10:00:01 发出请求，10:00:02 开始组织回复，10:00:03 才收到成功回执。那么在第二秒生成答复时，助手只能知道请求已发出。即使事后把成功状态补写到了第一秒那条请求上，也不能让它提前知道结果。企业里应查回执何时送达助手可读的界面或服务。本例按事件顺序模拟可见顺序，没有测出真实的网络延迟。

### 换掉未来的答案，检查过去会不会跟着变

还有一种错误躲得更深：最后一条消息确实停在 26，但程序先用全文生成摘要，再把摘要附到历史里。验证这种问题，可以复制一份输入源，故意改写分界线以后的文字。过去发生的事没变，快照也应该一字不变。再反过来改动一条允许看到的回执，确认程序并没有把所有动作一起丢掉。

```python
future_changed = [dict(item) for item in events]
for item in future_changed:
    if item['turn_count'] >= 27:
        item['text'] = 'FUTURE_ONLY'
print(make_messages(future_changed, 27) == messages)

receipt_changed = [dict(item) for item in events]
receipt_changed[23]['text'] = 'TEST_RECEIPT'
changed = make_messages(receipt_changed, 27)
print([pos for pos, pair in enumerate(zip(messages, changed), 1)
       if pair[0] != pair[1]])
```

| 对副本做的改动 | 实际输出 | 说明 |
|---|---|---|
| 替换事件 27、28、29 的文字 | `True` | 两份输入完全相同，改动后文没有改变这次快照。 |
| 只替换事件 24 的回执 | `[24]` | 仅第 24 条消息变化，动作文本确实进入了输入。 |

两个测试标记都只写进副本。这个检查覆盖的是 `make_messages` 的输出。如果后续服务另加了工单摘要或检索结果，还要在最终发送给模型的位置再比较一次；不能因为这里通过，就断言整条服务链都没有泄露后文。

## 8.4 交付事件 27 之前的完整输入快照

### 助手最终收到了什么？

下面是 `messages` 的全部内容，按实际顺序展开。表格左侧的位置和括号里的译文是阅读辅助；程序实际保留的是 `speaker` 和英文 `text`。连续两条客服消息没有合并，连续两条后台动作也没有消失。这是一份还没有套用特定模型对话模板的输入，不是模型已经生成的回答。

| 位置 | `speaker` | `text`（括号内为译文） |
|---:|---|---|
| 1 | `agent` | hi!（你好！） |
| 2 | `agent` | how can i help you?（有什么可以帮您的吗？） |
| 3 | `customer` | hi! i need to return an item, can you help me with that?（你好！我想退一件商品，你能帮我吗？） |
| 4 | `agent` | sure, may i have your name please?（当然可以，请问您叫什么名字？） |
| 5 | `customer` | `<name>`（姓名） |
| 6 | `agent` | thanks, may i ask the reason for the return?（谢谢，请问您为什么想退货？） |
| 7 | `action` | account has been pulled up for `<name>`.（已调出这位顾客的账户。） |
| 8 | `customer` | i got the wrong size.（我拿到的尺码不对。） |
| 9 | `agent` | ok, may i have your username, email address and order id please?（好的，请提供您的用户名、电子邮箱和订单号。） |
| 10 | `customer` | username: `<username>`（用户名：已隐去） |
| 11 | `customer` | `<email>`（电子邮箱已隐去） |
| 12 | `customer` | order id: `<order_id>`（订单号：已隐去） |
| 13 | `action` | purchase validation in progress ...（正在核验购买记录……） |
| 14 | `agent` | thanks so much! what is your membership level `<name>`?（非常感谢！请问您的会员等级是什么？） |
| 15 | `customer` | i'm a bronze（我是青铜会员。） |
| 16 | `agent` | ok, was the purchase made in the last 90 days?（好的，您是在最近 90 天内购买的吗？） |
| 17 | `customer` | no, i bought it in november.（不是，我是十一月买的。） |
| 18 | `agent` | ok, unfortunately because it has been more than 90 days we cannot accept the return. would there be anything else i can help you with?（好的，很抱歉，因为已经超过 90 天，我们不能接受退货。还有什么可以帮您的吗？） |
| 19 | `customer` | what if i ask really, really nicely?（那要是我好好求求你呢？） |
| 20 | `agent` | i can escalate to my manager if you'd like（如果您愿意，我可以把这件事转给我的经理处理。） |
| 21 | `agent` | i'd just need your phone number.（我只需要您的电话号码。） |
| 22 | `customer` | `<phone>`（电话号码已隐去） |
| 23 | `action` | details of `<phone>` have been entered.（已录入电话号码。） |
| 24 | `action` | the manager has been notified.（已通知经理。） |
| 25 | `customer` | i'll look forward to hearing from them.（那我就等对方的消息了。） |
| 26 | `customer` | thanks for trying to help.（谢谢你尽力帮我。） |

如果把这份列表交给下一位开发者，他读到的最后一句就是道谢。向前看两条，能找到通知结果；再往前，能看出为何转交经理。列表里没有原客服关于回电的答复，也没有用“经理未接单”替代缺失的后台信息。我们知道通知已经发出，却无法从这里读出经理有没有打开工作台。

### 怎样确认另一个人重建的是同一份输入？

只对记录数不够。两份快照即使都有 26 条，也可能交换了角色、漏掉一次动作又重复了一句顾客消息，或者使用了不同的姓名替换规则。这里把消息按固定格式编码后计算摘要，接手人可以先对整份内容，再逐行查找差异。

```python
import hashlib

payload = json.dumps(messages, ensure_ascii=False, sort_keys=True,
                     separators=(',', ':')).encode('utf-8')
print(dict(Counter(msg['speaker'] for msg in messages)))
print(hashlib.sha256(payload).hexdigest())
```

以下核对单由审查人保留，不拼进助手的消息列表。第七章算的是压缩文件的摘要，这里算的是处理后的消息内容；它们分别回答“拿到的是不是同一份原件”和“生成的是不是同一份输入”。

| 复核项 | 本次交付结果 |
|---|---|
| 原件和目标 | ABCD v1.1，`train / 3592 / delexed`，待生成事件 27 |
| 收录范围 | 原事件 1–26，顺序不变；27–29 不进入输入 |
| 消息构成 | 客服 10 条、顾客 12 条、动作 4 条，共 26 条 |
| 内容处理 | 只保留 `speaker` 与 `text`；按 8.2 遮盖姓名；不拼接译文和场景说明 |
| 消息列表 SHA-256 | `d88259ef69336e98105d8d1059a0fde9c36ac64cfadfdf6cbcf4694f906a7145` |
| 尚无法还原 | 经理是否接手、实际回电情况，以及导出外的工作台状态 |

交接到这里，下一位同事手上有两份用途不同的材料。生成答复时只读这 26 条消息；审查历史示范时，才从第七章的原件取回事件 27。原客服在同一句话里既说“已经通知经理”，又说“经理会给您打电话”。这两句话能不能都收进示范，正是第九章要判断的问题。

## 面试与深入思考

**1. 企业给你一批已经结束的客服工单，要求评估模型能否接替人工。你会怎样把工单转成可重放的决策样本？**

**回答要点：** 先选定要接替的具体工作。决定要不要通知经理，与通知以后怎样回复顾客，是两个不同的时点。再核对产品能提供哪些消息、工具返回和业务资料，按当时的可见顺序构造输入，另存原答复供审查。若工单只保留最终状态，我会先确认哪些时点还能可靠还原，不把完结状态复制到每一次决定之前。

**2. 离线评估很好，上线后助手却反复索要已经提供过的资料。怎样判断问题在模型还是在输入？**

**回答要点：** 找到同一次决策，比较离线样本和线上最终请求。以本章为例，先看顾客提供号码的消息是否还在，再查号码录入回执和通知结果有没有送达、角色是否正确。若线上只有聊天文字，就按这个窗口重跑离线对照。先把输入差异隔离出来，再判断是否需要改模型；否则可能花费训练预算去弥补一个接口没有传值的问题。

**3. 历史事件在时间上都早于目标，为什么仍可能泄露答案？**

**回答要点：** 一行记录的发生时间，不等于其中每个字段的可见时间。事件 3 的文字只表达退货意愿，任务标签却已经标明尺码原因。企业工单也可能在结案时补写原因或摘要。我会逐项查来源和写入时点，只允许当时可获得的字段进入输入，并用改写未来记录的办法检查是否存在间接依赖。

**4. 产品准备增加后台查询能力，怎样判断它是否值得接入？**

**回答要点：** 先找一组确实依赖操作结果的决策，固定目标时点和模型，对比仅有聊天记录与另有真实回执两种输入。既看能否减少重复操作和无依据的确认，也看等待回执带来的时延、查询成本，以及回执迟到时能否安全处理。本章只验证了两份输入相差什么，还没有测出接入后的业务收益。

**5. 两个团队都声称重建了同一份输入，你会怎样验收？**

**回答要点：** 先核对源文件、会话视图和目标事件，再核对字段规则、脱敏规则与消息顺序。按相同编码比较摘要，若不同就找第一条差异。即使摘要一致，也要独立检查关键边界：通知前没有成功回执，通知后才出现，改写未来答复不影响历史。两个团队完全可能复用了同一个错误的切分程序。

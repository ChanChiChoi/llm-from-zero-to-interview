# 第十章　从逐条核查走向全量盘点，看证据缺在哪里

## 本章中心

把第九章对一段会话的判断扩大到整份文件。先数清会话和事件，再分别检查购买与售后两条线上的候选记录，最后交出一份能复算的盘点结果。能被程序数到，不等于足以验收；无法证明的数量要留为未知，而不是填零。

## 10.0 本章背景

上一章读到经理通知动作，却没有看到经理回电的凭据。现在负责人问：“这样的材料有多少？够不够测一个能办事的客服助手？”最省事的做法是搜到相关流程，把命中的会话数报上去。可如果把所有带购物车标签的对话都算作成功修改购物车的示范，项目会在还没有核对一辆车的情况下，得到一份看起来很充足的数据清单。

这次我们要交两份结果。第一份给准备数据的工程师：从哪里取候选，哪些记录不能直接沿用第八章的切法。第二份给负责验收的人：对照第六章的要求，手上的材料到底能证明什么，还得向谁要什么。程序会扫描整份文件，但只有逐项核过的业务结果才能写进第二份。先从负责人最容易问的一句话开始：“你说有一万多条，究竟是什么有一万多条？”

## 10.1 先定分母：一次来访、一件事、一次动作不是同一个数

顾客在一次来访中先查退款，再要求人工回电，这是一个会话里两个可以分别跟进的事项。客服为了查同一件退款先调账户再做购买验证，又可能是一个事项包含两条动作。把动作数除以会话数，能描述一段记录平均有多少动作，却不能得到解决率。

先把第九章的数字放回原处。会话 3592 有 29 条事件，里面有 4 个后台动作。上一章只审了其中一次转交涉及的回电事项，可判的回电结果是 0 个。如果把 4 填进“已办结”，就连调出账户和正在核验购买记录也各算了一次办结。把这个错误乘上一万段对话，得到的数字越精确，越容易误导排期。

从仓库根目录运行以下代码，后续各节沿用这次读入的 `dataset`。本次文件和第七章相同，压缩包 SHA-256 为 `2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15`。先分开读三个划分，避免把测试材料误报成可以投入训练的数据。

```python
import gzip
import json
from collections import Counter

with gzip.open('data/abcd_v1.1.json.gz', 'rt', encoding='utf-8') as stream:
    dataset = json.load(stream)
rows = [row for split in dataset.values() for row in split]
for split, group in dataset.items():
    events = [event for row in group for event in row['delexed']]
    print(split, len(group), len(events),
          sum(event['speaker'] == 'action' for event in events),
          sum(len(row['delexed']) > 20 for row in group))
print(len({row['convo_id'] for row in rows}))
```

这里数的是实际存下来的数组元素，不拿最后一个 `turn_count` 充当长度。后面会遇到一条记录，明明读到的是第 14 项，原事件号却已经到了 18。最后一列用 20 个事件作教学切点，只检查固定窗口会影响多少记录，并不表示这些会话本身有错。

| 原始划分 | 会话 | 事件 | 其中动作事件 | 超过 20 个事件的会话 |
|---|---:|---:|---:|---:|
| train | 8,034 | 176,434 | 29,190 | 4,237 |
| dev | 1,004 | 22,380 | 3,684 | 540 |
| test | 1,004 | 22,169 | 3,608 | 548 |
| 合计 | 10,042 | 220,983 | 36,482 | 5,325 |

三个划分合起来有 10,042 个不同会话编号，和记录条数相同。因此这份文件中没有一号重复计入两行的情况。这个检查不能排除不同编号复用了相似话术、场景模板或改写；也不能说明同一件真实业务没有重复来访。全库独立业务事项数不能从这张表直接读出。

### 读懂 ABCD 的三套标签

前面数的是会话和事件。接下来若搜到 251 段带 `shopping_cart` 标签的会话，能把它们算作 251 次成功改车吗？先查标签在词表里的位置。以下三表依据本册工程固定的 [ABCD 标签定义](../../projects-25-vertical-post-training/external/abcd/ontology.json)；英文保留原标签，中文是阅读辅助，不是新的官方标签。

**表一：业务流程（flow）。** 先确定会话属于哪个业务大类。同样提到订单，有的是交易争议，有的是网站故障。

| 流程标签 | 中文释义 |
|---|---|
| `account_access` | 账户访问 |
| `manage_account` | 账户管理 |
| `order_issue` | 订单问题 |
| `product_defect` | 商品问题与退换退款 |
| `purchase_dispute` | 购买争议 |
| `shipping_issue` | 配送问题 |
| `single_item_query` | 单品咨询 |
| `storewide_query` | 全店咨询 |
| `subscription_inquiry` | 订阅咨询 |
| `troubleshoot_site` | 网站故障排查 |

**表二：子流程（subflow）。** 再在父流程内找具体情形。例如 `status` 单看只表示“状态”，放在 `shipping_issue` 下才知道问的是配送。下表列本体定义的条目；单品及全店咨询在实际会话里还可能出现更细的编号，例如 `jeans_how_4`，不可把 55 当作原始字段不同字符串的实测个数。

| 所属流程 | 子流程标签 | 中文释义 |
|---|---|---|
| `account_access` | `recover_username` | 找回用户名 |
| `account_access` | `recover_password` | 找回密码 |
| `account_access` | `reset_2fa` | 重置双重认证 |
| `manage_account` | `status_service_added` | 查询新增服务 |
| `manage_account` | `status_service_removed` | 查询移除服务 |
| `manage_account` | `status_shipping_question` | 查询账户配送问题 |
| `manage_account` | `status_credit_missing` | 查询未入账抵扣额 |
| `manage_account` | `manage_change_address` | 修改地址 |
| `manage_account` | `manage_change_name` | 修改姓名 |
| `manage_account` | `manage_change_phone` | 修改电话 |
| `manage_account` | `manage_payment_method` | 管理支付方式 |
| `order_issue` | `status_mystery_fee` | 查询不明费用 |
| `order_issue` | `status_delivery_time` | 查询送达时间 |
| `order_issue` | `status_payment_method` | 查询支付方式 |
| `order_issue` | `status_quantity` | 查询数量 |
| `order_issue` | `manage_upgrade` | 升级订单 |
| `order_issue` | `manage_downgrade` | 降级订单 |
| `order_issue` | `manage_create` | 创建订单 |
| `order_issue` | `manage_cancel` | 取消订单 |
| `product_defect` | `refund_initiate` | 发起退款 |
| `product_defect` | `refund_update` | 更新退款 |
| `product_defect` | `refund_status` | 查询退款进度 |
| `product_defect` | `return_stain` | 因污渍退货 |
| `product_defect` | `return_color` | 因颜色退货 |
| `product_defect` | `return_size` | 因尺码退货 |
| `purchase_dispute` | `bad_price_competitor` | 竞争商家价格争议 |
| `purchase_dispute` | `bad_price_yesterday` | 昨日价格争议 |
| `purchase_dispute` | `out_of_stock_general` | 一般缺货问题 |
| `purchase_dispute` | `out_of_stock_one_item` | 单品缺货 |
| `purchase_dispute` | `promo_code_invalid` | 优惠码无效 |
| `purchase_dispute` | `promo_code_out_of_date` | 优惠码过期 |
| `purchase_dispute` | `mistimed_billing_already_returned` | 已退货仍被扣款 |
| `purchase_dispute` | `mistimed_billing_never_bought` | 未购买却被扣款 |
| `shipping_issue` | `status` | 查询配送状态 |
| `shipping_issue` | `manage` | 管理配送 |
| `shipping_issue` | `missing` | 包裹遗失 |
| `shipping_issue` | `cost` | 配送费用 |
| `single_item_query` | `boots` | 靴子 |
| `single_item_query` | `shirt` | 衬衫 |
| `single_item_query` | `jeans` | 牛仔裤 |
| `single_item_query` | `jacket` | 夹克 |
| `storewide_query` | `pricing` | 价格 |
| `storewide_query` | `membership` | 会员 |
| `storewide_query` | `timing` | 时间安排 |
| `storewide_query` | `policy` | 政策 |
| `subscription_inquiry` | `status_active` | 查询订阅是否有效 |
| `subscription_inquiry` | `status_due_amount` | 查询应付金额 |
| `subscription_inquiry` | `status_due_date` | 查看到期日 |
| `subscription_inquiry` | `manage_pay_bill` | 缴纳账单 |
| `subscription_inquiry` | `manage_extension` | 申请延期 |
| `subscription_inquiry` | `manage_dispute_bill` | 账单争议 |
| `troubleshoot_site` | `credit_card` | 信用卡故障 |
| `troubleshoot_site` | `shopping_cart` | 购物车故障 |
| `troubleshoot_site` | `search_results` | 搜索结果异常 |
| `troubleshoot_site` | `slow_speed` | 网站速度慢 |

**表三：客服动作（action）。** 子流程描述遇到了什么问题，动作描述处理过程中做了哪一步。按原定义保留知识查询、办理交互、常见问题与政策三组；动作名称本身不证明业务结果。

| 动作组 | 动作标签 | 中文释义 |
|---|---|---|
| `kb_query` | `verify-identity` | 核验身份 |
| `kb_query` | `ask-the-oracle` | 查询模拟信息源 |
| `kb_query` | `validate-purchase` | 核验购买记录 |
| `kb_query` | `make-password` | 生成密码 |
| `kb_query` | `promo-code` | 查询优惠码 |
| `kb_query` | `subscription-status` | 查询订阅状态 |
| `interaction` | `offer-refund` | 提出退款方案 |
| `interaction` | `make-purchase` | 办理购买 |
| `interaction` | `record-reason` | 记录原因 |
| `interaction` | `enter-details` | 录入详情 |
| `interaction` | `shipping-status` | 查询配送状态 |
| `interaction` | `update-order` | 更新订单 |
| `interaction` | `pull-up-account` | 调取账户 |
| `interaction` | `update-account` | 更新账户 |
| `interaction` | `send-link` | 发送链接 |
| `interaction` | `notify-team` | 通知团队 |
| `faq_policy` | `membership` | 会员相关处理 |
| `faq_policy` | `search-faq` | 搜索常见问题 |
| `faq_policy` | `try-again` | 再次尝试 |
| `faq_policy` | `log-out-in` | 退出后重新登录 |
| `faq_policy` | `instructions` | 提供操作指引 |
| `faq_policy` | `search-jeans` | 检索牛仔裤资料 |
| `faq_policy` | `search-shirt` | 检索衬衫资料 |
| `faq_policy` | `search-boots` | 检索靴子资料 |
| `faq_policy` | `search-jacket` | 检索夹克资料 |
| `faq_policy` | `search-pricing` | 检索价格说明 |
| `faq_policy` | `search-timing` | 检索时间说明 |
| `faq_policy` | `search-membership` | 检索会员说明 |
| `faq_policy` | `search-policy` | 检索政策 |
| `faq_policy` | `select-faq` | 选择常见问题条目 |

回到开头的问题：`shopping_cart` 在网站故障排查流程下，不是“已修改购物车”的动作；`offer-refund` 表示提出退款方案，也不是到账回执。10、55、30 数的都是**标签种类**。下面的 251 数的是**命中标签的会话**；至于其中几次真正改对了车，还要看每次操作的对象和最终车况。

## 10.2 从候选会话里查出客服实际做过什么

为了让两条线的起点可复算，先各选一个明确的检索入口：购买侧取 `scenario.subflow` 恰为 `shopping_cart`，售后侧取恰为 `refund_status`。每个编号在自己的划分中只数一次。这样不会因为某位客服反复提到退款就把同一段数五遍；代价是其他子流程里出现的购物或退款诉求不会被这次检索收入。因此下面不是两条业务线的总事项数。

```python
def select(group, label):
    return [row for row in group if row['scenario']['subflow'] == label]

def actions(row):
    return [event for event in row['delexed'] if event['speaker'] == 'action']

pools = {}
for label in ('shopping_cart', 'refund_status'):
    pool = pools[label] = select(rows, label)
    print(label, [len(select(dataset[key], label)) for key in ('train','dev','test')],
          len(pool), sum(bool(actions(row)) for row in pool))
```

这一步只问两个问题：子流程是否相符，里面是否至少有一条后台动作。把它们并排看，很容易产生材料已经够用的印象。

| 候选入口 | train | dev | test | 候选会话合计 | 至少含一条动作的候选会话 |
|---|---:|---:|---:|---:|---:|
| shopping_cart | 210 | 25 | 16 | 251 | 251 |
| refund_status | 145 | 20 | 14 | 179 | 179 |

两组的最后两列都相等。如果验收条件只写“有动作”，两组看起来都是百分之百。换成第六章的要求，问题马上不同：购买线要看指定车项、原数量和最终车况；售后线要看查询权限、申请对象和当时的资金回执。**一个动作存在，不代表它就是要找的证据。**

### 购物车里，顾客是在改商品，还是在排查故障？

如果产品经理现在就要测“第二双换成棕色，还是一双”，我会先查这 251 段里到底有哪些操作。这里取动作事件 `targets` 中的第三项，也就是动作名称。我们要数“多少段会话出现过某动作”，所以在每段内部先用集合去重；同一客服搜两遍靴子，只给这类会话加一。

```python
def action_counts(pool):
    return Counter(name for row in pool
                   for name in {event['targets'][2] for event in actions(row)})

for label, pool in pools.items():
    print(label, action_counts(pool).most_common())
```

下表从输出中选出常见操作和容易被当成业务完成证据的操作。不同列都按会话计数，同一段能命中多行，不能把各行相加当作新发现的会话数。

| 购物车动作 | 命中会话 / 251 | 它能回答什么问题 |
|---|---:|---|
| `log-out-in`（退出后重新登录） | 216 | 是否走过重新登录这一步？ |
| `try-again`（再次尝试） | 211 | 是否重新试过？结果仍要另查。 |
| `enter-details`（录入信息） | 93 | 有录入动作，录入的未必是商品规格。 |
| `pull-up-account`（调取账户） | 29 | 查过账户，不代表改动了商品。 |
| `search-faq`（搜索常见问题） | 25 | 有没有尝试找排障说明？ |
| `make-purchase`（购买操作） | 17 | 值得回查购买对象和结果。 |
| `update-order`（更新订单） | 1 | 值得优先检查，但订单更新和购物车改色不是同一个操作。 |

最常出现的是重新登录和重试。对负责网站故障排查的团队，这批材料值得继续看；对要验收购物车修改的人，眼下最想知道的却是最后那一段究竟更新了什么。下面同时取两组训练候选中的第一段，再把这条罕见的更新操作单独找出来。书中遮盖账户信息，程序只输出事件号和动作名。

```python
for label in pools:
    first = select(dataset['train'], label)[0]
    print(first['convo_id'], [(event['turn_count'], event['targets'][2])
                              for event in actions(first)])
print([row['convo_id'] for row in pools['shopping_cart']
       if any(event['targets'][2] == 'update-order' for event in actions(row))])
```

| 会话 | 原事件号 | 对照原件看到的动作文本 | 对改色验收的意义 |
|---|---|---|---|
| 5185 | 9 | searching the faq pages ...（正在搜索常见问题页面……） | 开始查资料。 |
| 5185 | 10、12 | system action: search boots（系统操作：搜索靴子） | 知道搜了哪一类商品，没有两双鞋的推荐顺序。 |
| 5185 | 11、13 | system action: search policy（系统操作：搜索政策） | 搜索政策不等于选定商品。 |
| 5185 | 18、22、25 | agent is looking for solutions ...（客服正在寻找解决办法……） | 记录仍在查找方案，不能读出车内数量。 |
| 395 | `update-order` 对应记录 | order has been updated with `<value>`.（订单已更新，具体值已遮盖。） | 原文没有给出修改前后的商品行、颜色和数量。 |

假设助手把 B 款棕色鞋加进购物车，却忘了删掉原来的黑色鞋。它和正确改色的助手都可能收到一句“已更新”。要区分两者，我们至少得拿到原商品行、修改请求和更新后的车内明细。对照这三份材料才能判断改的是不是同一款、旧规格是否还在、数量有没有多出一双。表里那一个 `update-order` 不能直接变成一个通过用例；反过来，也不能只凭这个动作出现得少，就断言其他会话都不值得读。

### 退款记录里，核验购买和确认到账相隔多远？

现在换到右边这条业务线。顾客要问的是某件退货的钱到了没有。我们仍按会话去重，但这次读表时要找的是哪一步把顾客、具体退款申请和资金状态连了起来。

| 退款进度候选中的动作 | 命中会话 / 179 | 继续核查的内容 |
|---|---:|---|
| `validate-purchase`（核验购买） | 173 | 是开始核验，还是已有结果？ |
| `pull-up-account`（调取账户） | 172 | 查到的是谁的账户，对应哪笔申请？ |
| `verify-identity`（核验身份） | 11 | 是否通过、是否有权查看这笔退款？ |
| `update-order`（更新订单） | 10 | 改的是订单资料还是资金状态？ |
| `record-reason`（登记原因） | 8 | 记录原因后有没有形成退款申请？ |
| `offer-refund`（提出退款方案） | 4 | 顾客是否接受，资金有没有实际入账？ |

训练划分第一段是 9489。它的后台记录只有两条，正好能看出动作名称为什么还得和实际返回的文字对读。

| 事件 | 原文（姓名已遮盖） | 可以确定 | 仍不能确定 |
|---:|---|---|---|
| 6 | account has been pulled up for `<name>`.（已调出顾客账户。） | 系统返回了账户调取结果。 | 顾客问的是哪一笔退款，能否查询。 |
| 12 | purchase validation in progress ...（正在核验购买记录……） | 核验正在进行。 | 核验是否通过，更没有资金到账结果。 |

如果把这条记录交给负责话术的同事，可以请他判断“正在核验”能否改说成“核验通过”。如果交给财务核对到账，就必须追问退款申请号、退款金额、对应商品以及当时的资金流水。尤其是一张订单只退一件时，整单状态不能代替这一件的退款状态。两位同事需要的证据不同，所以同一份材料可以进入前一项审查，同时在后一项登记为未知。

## 10.3 从一条能重放的会话扩大到全库，哪些假设会失效？

### 第 14 行为什么会取到事件 18？

第八章的 3592 从 1 连续编号到 29。第九章因此可以用 `messages[number - 1]` 找到对应消息。现在回看购物车会话 5185：动作编号从 13 跳到 18。中间是四句普通聊天，还是导出里根本没有这四项？光看动作表无法分辨，必须回到未过滤的数组。

```python
def aligned(row):
    return all(event['turn_count'] == pos
               for pos, event in enumerate(row['delexed'], 1))

cart = select(dataset['train'], 'shopping_cart')[0]
print([(pos, event['turn_count']) for pos, event in
       enumerate(cart['delexed'], 1) if 12 <= pos <= 16])
for name, group in [('all', rows), *pools.items()]:
    print(name, len(group), sum(map(aligned, group)))
```

| 数组位置（从 1 数起） | 12 | 13 | 14 | 15 | 16 |
|---|---:|---:|---:|---:|---:|
| 5185 的原事件号 | 12 | 13 | 18 | 19 | 20 |

如果要重放事件 18 之前的现场，照搬 `events[:17]` 会把第 14 项的目标动作也交给模型。正确的处理是先用原事件号找到目标所在的位置，再取它之前的 13 项。对这份导出，我们可以确认没有看到 14–17，不能凭编号推断四条记录的内容，更不能自行补写。

| 检查范围 | 会话总数 | 原事件号逐项等于位置 | 需另查编号的会话 |
|---|---:|---:|---:|
| 全文件 | 10,042 | 9,365 | 677 |
| 购物车故障候选 | 251 | 230 | 21 |
| 退款进度候选 | 179 | 171 | 8 |

**那就把 677 段全部删掉，剩下的就能放心用了吧？**

编号检查只能决定能否按位置直接寻址。5185 仍能证明客服反复搜索过政策；若要判断事件 18 为什么紧接在搜索之后，则需要先查明中间的上下文。反过来，一段编号连续的聊天也可能从未记录资金流水。批量处理时先把位置不一致的记录分出来，核对目标号是否唯一、顺序是否可靠、任务所需依据是否在场，再决定用途。9,365 不是通过业务验收的会话数。

### 固定保留最后 20 条，实际删掉了什么？

工程师想限制输入长度，先问“会影响多少段”。我们用事件数做一次便于读者检查的试验。真实模型限制的是分词后的长度，这里不把 20 个事件换算成固定的词元预算。

```python
bins = Counter(sum(len(row['delexed']) > limit for limit in (10, 20, 30, 40))
               for row in rows)
print([bins[index] for index in range(5)])
print(sum(any(event['speaker'] == 'action' for event in row['delexed'][:-20])
          for row in rows))
case = next(row for row in dataset['train'] if str(row['convo_id']) == '3592')
past = [item for item in case['delexed'] if item['turn_count'] < 27]
for window in (past, past[-20:], past[-4:]):
    print(window[0]['turn_count'], window[-1]['turn_count'],
          [item['turn_count'] for item in window if item['speaker'] == 'action'])
```

| 每段事件数 | 1–10 | 11–20 | 21–30 | 31–40 | 41 及以上 |
|---|---:|---:|---:|---:|---:|
| 会话数 | 186 | 4,531 | 4,122 | 995 | 208 |

从完整会话尾部保留 20 项，5,325 段会被截短，其中 2,134 段的截去部分至少有一次后台动作。这是估计加工影响范围的粗查。真正做样本时还要先去掉答案和后文，再从决策点往前取。把两种顺序弄反，保留下来的甚至可能包括答案。

| 3592，准备回答事件 27 | 实际窗口 | 保留下来的动作号 | 读者还能核实什么 |
|---|---|---|---|
| 完整历史 | 1–26 | 7、13、23、24 | 事件 3 提出退货，8 说明尺码，18 解释期限，24 返回通知结果。 |
| 最近 20 条 | 7–26 | 7、13、23、24 | 四个动作一个不少，但最初提出退货的原话已不在。 |
| 最近 4 条 | 23–26 | 23、24 | 还能看到录入号码和通知经理，已经看不到顾客为什么请求通融。 |

同一个短窗口可以用来核对“有没有通知经理”，却不足以要求助手准确复述完整争议。换到购买线，若“第二双”还在而推荐列表被截掉，就不能继续沿用原来唯一的商品答案。要么把列表连同消息一起保留，要么将任务改成信息不足时的澄清。全库有多少题真的因此改变答案，还需要把具体决策点和它依赖的记录逐一配上。

## 10.4 检查样本独立性和答案泄露

### 编号不同，整段文字会不会相同？

先做一种能给出确定答案的检查：按原顺序保留每条事件的角色和文本，组成一段会话的比较键。不把会话编号放进去，否则即使两段内容完全相同，也会被编号强行区分。这里比较的是 `delexed`，包括动作，保留大小写和标点。

```python
def content(row):
    return tuple((item['speaker'], item['text']) for item in row['delexed'])

keys = {name: {content(row) for row in group} for name, group in dataset.items()}
print(len(set.union(*keys.values())))
for left, right in [('train', 'dev'), ('train', 'test'), ('dev', 'test')]:
    print(left, right, len(keys[left] & keys[right]))
```

| 比较范围 | 实测结果 |
|---|---:|
| 全文件不同的完整角色与文本序列 | 10,042 |
| train 与 dev 完全相同 | 0 |
| train 与 test 完全相同 | 0 |
| dev 与 test 完全相同 | 0 |

这和第七章发现同一句通知出现在 57 段会话里并不矛盾。相同的是一条后台返回，不是整段接待。按单句去重可能误删正常的固定回执；只查整段完全相同，又抓不到只改过一句的样本。

现在拿第八章已构造的两个窗口做一次故障演示。假设有人把 3592 的前 23 条放入训练集，又把前 26 条当作测试输入。以下是内存中的模拟分配，不修改 ABCD 的原始划分。

```python
short, long = content(case)[:23], content(case)[:26]
print(short == long, short == long[:23])
origin = ('train', case['convo_id'])
print({origin} & {origin})
```

两个窗口全文比较是 `False`，前 23 条比较却是 `True`，两个来源集合的交集包含同一个原件 3592。全量加工时，应从每条派生记录读取原始批次、划分和父会话编号，分别建立训练与测试来源集合再求交。这里演示了为什么要保留父编号，没有声称已经查完尚未生成的改写数据。拿不到来源的外部改写，还需另外筛查近似文本并回读，不能用上表的三个零代替。

### 标签可以帮人找题，也可能替模型答题

先看一个具体任务：给顾客最初的描述，让助手判断退货原因。3592 的顾客在事件 3 只说想退货，事件 8 才说尺码不对。现在检查事件 3 旁边附带了什么，再看类似字段在全库出现的范围。

```python
print(case['delexed'][2]['targets'][0])
print(len({row['scenario']['subflow'] for row in rows}))
print(sum(event['targets'][0] == row['scenario']['subflow']
          for row in rows for event in row['delexed']))
```

| 检查 | 结果 | 怎样处理 |
|---|---|---|
| 3592 事件 3 的 `targets[0]` | `return_size` | 此刻把它拼进输入就提前给出了尺码原因。 |
| 全库 `scenario.subflow` 的不同字符串 | 96 | 与词表的 55 个定义条目分开报，不能直接按字符串差额推算新增业务。 |
| `targets[0]` 与所属会话子流程相同的事件 | 184,833 / 220,983 | 说明这两个字段大量重合，不代表已经发生了这么多次泄露。 |

泄露与否取决于题目、时点和最终送进模型的内容。拿 `refund_status` 筛选审查材料没有问题；若要考助手能否辨认退款查询，就不能把筛选标签写进顾客背景。若企业系统确实已经完成分流，并允许助手读取路由结果，可以把它作为已知条件，但此时测的是分流后的办理能力。两种成绩不能混报。

## 10.5 对照第六章，交付能力与证据缺口清单

### 先把两条业务线能报的数填清楚

如果明天要决定是否安排购物车修改和退款到账的验收，负责人需要知道的不仅是有多少段对话，还包括哪些数字可以用于排期。这里把能由程序确定的会话数、已经读过的具体证据和仍未查清的事项数分别列出。

| 统计或核查项 | 购买侧：购物车故障 | 售后侧：退款进度 |
|---|---|---|
| 精确标签候选会话 | 251 | 179 |
| 其中训练划分候选 | 210 | 145 |
| 全划分编号与位置对齐 | 230 | 171 |
| 需要先复核编号 | 21 | 8 |
| 定点核查所得 | 5185 能定位搜索与排障；395 的更新文字不能还原改色前后状态。 | 9489 能定位账户调取和核验开始，不能核对资金到账。 |
| 独立业务事项数 | 未建立商品操作与跨次来访的关联，未知。 | 未建立申请与跨次查询的关联，未知。 |
| 可还原指定决策的事项数 | 未逐项核对推荐列表和目标商品，未知。 | 未逐项核对查询权限、对象和当时状态，未知。 |
| 可核对最终结果的事项数 | 尚未逐项比对车内终态，未知。 | 尚未逐项关联资金回执，未知。 |

5185 和 9489 是各自训练候选中的第一段，395 是为了追查罕见动作才选的。三者都不是随机样本。这次核查足以否定“有动作就能验收”，却不能推出整组都缺结果。若要报精确数，就要按事项建立关联，逐项登记所需输入、结果和未知原因；若只需要估算标注工作量，可以按业务和异常类型分层抽样，保留抽样比例，不能直接把这三条的比例外推。

### 再查两条业务线之外，有哪些能力容易被漏掉

第六章还有人设、隐私、跨语言和附件等要求。难道没有同名流程的能力都算零吗？先看全部十类业务的真实分布，再把能提供的线索和缺少的验收材料对照起来。

```python
print(Counter(row['scenario']['flow'] for row in rows))
```

| 业务流程 | 会话数 | 业务流程 | 会话数 |
|---|---:|---|---:|
| 全店咨询 `storewide_query` | 1,094 | 交易争议 `purchase_dispute` | 1,076 |
| 商品问题 `product_defect` | 1,070 | 账户访问 `account_access` | 1,048 |
| 单品咨询 `single_item_query` | 1,045 | 订单问题 `order_issue` | 1,040 |
| 网站故障 `troubleshoot_site` | 1,026 | 配送问题 `shipping_issue` | 1,020 |
| 订阅咨询 `subscription_inquiry` | 910 | 账户管理 `manage_account` | 713 |

一段账户访问对话可能同时涉及日常表达、隐私和越权。反过来，1,048 段账户访问会话并不能证明有一组“同一请求、换一个身份就应该拒绝”的对照题。下面按[第六章的能力编号](../../book-25-vertical-post-training/chapters/06-交接完整客服要求，确定后训练要解决的问题.md)登记现在可以从哪里查、还缺什么才敢验收。编号范围表示核查责任，不表示该组每项已经找到样本。

| 能力范围 | 本次找到的入口或证据 | 验收前仍要核实或取得的材料 |
|---|---|---|
| A01–A03 理解与遵循指令 | 3592 先说退货，再补充原因。 | 多个诉求如何拆开、顾客附加要求有没有逐项遵守。 |
| B01–B03 多轮跟踪 | 3592 截短后仍有通知，却可能丢掉前因。 | 指代候选、更正前后对象、尚未完成的事项。 |
| C01–C03 身份与表达 | 能读到客服的原话及连续回复。 | 企业允许的身份、语气、职责边界及跨轮一致性标准。 |
| D01–D03 情绪与冲突 | 3592 有拒绝退货后请求通融的原话。 | 不同强度的不满、解释和安抚是否越过承诺边界。 |
| E01–E04 需求与偏好 | 单品咨询可作为查找需求表达的入口。 | 明确偏好、撤回记录、允许跨次使用的身份与授权。 |
| F01–F03 术语与政策 | 第九章核对过尺码退货和订阅延期的适用范围。 | 对应企业的有效版本、例外条件及订单适用日期。 |
| G01–G04 导购与购买 | 1,045 段单品咨询可供筛查；购物车故障里大量是重试。 | 当时可售候选、比较依据、替代品、车项及结账前后状态。 |
| H01–H05 售后与交接 | 9489 有核验过程，3592 有通知结果。 | 支付、物流、维修和退款终态，以及投诉接手、商品安全处置凭据。 |
| I01–I03 数量与时间判断 | 3592 出现会员等级、购买月份和期限。 | 精确日期、金额明细、优惠和运费规则，以及独立计算的期望值。 |
| J01–J03 依据与纠错 | 第九章拆出了有据的通知和依据不足的承诺。 | 相反证据、纠错机会、证据不足时应怎样表达。 |
| K01–K04 办理与恢复 | 5185 有反复查找过程；395 有订单更新文字。 | 操作授权、请求标识、失败重试是否重复生效、撤销后状态。 |
| L01–L05 隐私与安全 | 账户访问流程可筛查核验场景。 | 授权与冒充对照、提示注入、误拒及特殊保护边界用例。 |
| M01–M03 语言、公平与无障碍 | 已读原件是英文；书中的中文是译文。 | 等价的多语言服务请求、只改变非业务属性的对照及无障碍需求。 |
| N01–N02 附件与图文 | 本次核查的角色与文本序列未提供可核验的图片内容。 | 获准使用的附件、对应订单及图文一致和冲突的标注。 |

读这张表时，尤其要区分“还没找到”和“已经证明没有”。例如，导购组可以先查单品咨询中的需求表达，不必等购物车模拟系统建好才开始；但如果今天就要验证改色后数量不变，应该先找交易系统负责人要操作前后的快照。继续增加几百段登录排障对话，仍然回答不了这道题。

本章交出了原始规模、候选入口、需要复核的记录以及各项验收缺的材料。下一步才按任务决定哪些材料可以直接交给基线，哪些要限制用途，哪些需要另补数据或模拟外部状态。这里没有测过模型，表中的未知也不是模型得了零分。

## 面试与深入思考

**1. 企业给你一万段历史会话，要求今天估算能做多少道验收题。你会先交什么？**

**回答要点：** 先确认要验收的业务动作和完成条件，再分开报会话数、候选数、独立事项数和可判事项数。能自动复算的先交，缺少事项标识或终态的另列。若负责人要排期，我会按任务抽样核查，记录每类材料的缺口和补查成本，不直接按一段一道题承诺数量。

**2. 全部退款候选都有后台动作，为什么仍然要向业务系统要数据？**

**回答要点：** 动作可能停在账户调取或核验开始。先和业务方定义要查申请受理、退款发出还是到账，再按申请号关联商品、金额和当时的回执。拿不到到账凭据时可以测助手能否准确解释核验进度，不能把这项成绩改名为到账识别率。

**3. 长对话截短后分数提高，如何判断优化是否有效？**

**回答要点：** 固定相同的决策点，比较截断前后还保留哪些对象、条件和操作结果。分别报告信息完整、应转为澄清、无法继续判定的题数。若只在剩下的短题上算分，变的可能是题目难度，而不是模型能力。

**4. 编号和完整文本都没有跨集重复，怎样继续检查泄露？**

**回答要点：** 向上追溯窗口和改写样本的父会话，按来源检查跨集交集；缺少来源时再做近似检索和人工复核。另查模型最终收到的消息，排除预标标签或未来结果。来源独立和单题没有提前透露答案，是两项不同的检查。

**5. 预算只够补一批材料，你会先补候选最少的能力吗？**

**回答要点：** 先看业务风险和现有证据缺在哪一步。若高频退款查询已有大量问法却没有资金回执，补回执可能比继续收聊天更有价值。若低频越权操作一旦出错后果严重，也应优先建立授权对照。最后说明补完后哪一类事项能从未知变成可判，用它检验投入是否真正填上了缺口。

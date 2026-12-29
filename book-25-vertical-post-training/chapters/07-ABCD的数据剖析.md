# 第七章　ABCD 的数据剖析

## 本章中心

读懂 ABCD 的一段会话、一条事件和三套标签，再分清会话数、发言数和动作数分别统计什么。

## 7.0 本章背景

ABCD（Action-Based Conversations Dataset）收录的是人与人之间的客服对话。采集时，扮演顾客的人拿到具体诉求，扮演客服的人按照给定的业务指引办理。因此记录中既有顾客用自己的话提出的问题，又有查询、核验等动作及其标签。它不是从零售企业的线上支付或订单系统导出的流水。先读完一段会话，再问每个数字和标签对应这段会话的哪一层。

## 7.1 打开一段完整会话：一件找回用户名的事，为什么有 15 个事件？

在仓库根目录，用 Python 标准库打开按[数据清单](../../projects-25-vertical-post-training/customer-support-workflow/manifests/abcd-v1.1.json)准备的本地 v1.1 文件。文件把会话分成训练、开发、测试三个列表，我们先取开发列表的第一段。先不要抽取“问题—答案”对：顾客的资料不是在一句话里给齐的，客服也不只是聊天，中间还夹着两条动作记录。下面是这条记录的结构简图，省略了姓名、联系方式和账户值。

```text
dev（开发划分）→ 第一条会话
├─ convo_id = 3532                         这段会话的编号
├─ scenario                               采集时设定的业务背景
│  ├─ flow / subflow                      账户访问 / 找回用户名
│  └─ personal / order / product          人员、订单、商品背景字段
├─ original                               15 项，每项是 [角色, 内容]
└─ delexed                                同一会话的结构化视图，也是 15 项
   └─ 每项：turn_count / speaker / text / targets / candidates
```

`scenario` 属于整段会话；`speaker` 属于某个事件，取值可以是顾客、客服，**也可以是动作**。`turn_count` 在这里标的是事件序号，不是“一问一答算一轮”。`targets`、`candidates` 是任务标注，不是顾客当时说的话。比如要考助手能否从顾客来意判断下一步，就不能先把 `subflow` 的“找回用户名”或目标动作塞进输入。

```python
import gzip
import json
from collections import Counter

with gzip.open('data/abcd_v1.1.json.gz', 'rt', encoding='utf-8') as source:
    splits = json.load(source)

record = splits['dev'][0]
print(record['convo_id'], record['scenario']['flow'], record['scenario']['subflow'])
print(len(record['original']), len(record['delexed']))
print(Counter(event['speaker'] for event in record['delexed']))
for event in record['delexed']:
    print(event['turn_count'], event['speaker'])
```

前三行实际结果如下；循环则按顺序给出下表涉及的全部事件。两份视图各有 15 项，不是 30 个事件，也不是 15 笔业务。

```text
3532 account_access recover_username
15 15
Counter({'agent': 7, 'customer': 6, 'action': 2})
```

先从头读到尾。下表按连续步骤合并展示，序号不跳过；内容为中文说明，不是逐字转录。

| 事件序号 | 记录中的角色与内容 | 这一步能支持什么判断 |
|---|---|---|
| 1–2 | 客服问候；顾客说明想看历史记录，但忘了用户名 | 目标是找回用户名，而不是修改密码 |
| 3–5 | 客服询问姓名和邮箱；顾客分两次提供 | 从客服追问能读出本次收集哪些资料；两次回复不算两项新业务 |
| 6 | 动作事件显示已调出账户 | “找到记录”发生在进一步核验之前，不能视为已获披露权限 |
| 7–9 | 客服再问邮编和电话；顾客分别回应 | 可检查助手是否重复索要已给字段；不能据此判定这些字段足以授权 |
| 10–11 | 客服致谢并请顾客稍候；动作文字显示身份核验进行中 | 客服的话与动作状态不是同一来源；进行中不等于通过 |
| 12 | 客服告知用户名 | 证明历史客服给出了答案；不能用这句话反向证明上一步核验成功 |
| 13–15 | 客服询问是否还需帮助；顾客表示不需要了；客服道别 | 可以确认本次交流结束，不能据此确认顾客后来成功登录 |

如果要登记“顾客后来是否登录”，这一栏应填“未知”，而不是“否”。顾客道谢不是登录成功的凭据；记录停在道别，也不是登录失败的凭据。

## 7.2 同一位置，在两份视图里各是什么样？

回到第 5、6 个事件：前一个是顾客提供邮箱，后一个是调出账户。下面并排展示两份视图的字段形状；邮箱、姓名和动作文字用占位说明代替，编号和动作标签保留。`original` 靠列表位置标明先后，没有单独的事件号；`delexed` 把事件号写进了对象。

| 位置 | `original`：角色与内容 | `delexed`：结构化事件 |
|---|---|---|
| 5 | `["customer", "〈邮箱值〉"]` | `{"turn_count":5,"speaker":"customer","text":"<email>","targets":["recover_username",null,null,[],-1],"candidates":[]}` |
| 6 | `["action", "〈调出账户的结果文字〉"]` | `{"turn_count":6,"speaker":"action","text":"〈调出账户的结果文字〉","targets":["recover_username","take_action","pull-up-account",["〈姓名〉"],-1],"candidates":[]}` |

只看 `text`，第 6 条也像一句话；读 `speaker` 才知道这不是客服在对顾客说话。再看 `targets`，两行都有会话的子流程，只有后一行标出了实际动作 `pull-up-account`。这就是为什么不能把整个对象原样当作助手看见的对话：它连事后用来判动作的标签也一起带进去了。邮箱在这里变成了占位符，并不意味着整份结构化记录都已匿名。

两行里的 `candidates` 都是空列表。它不为空时装的又是什么？不用换会话，回到事件 1：

```python
first_event = record['delexed'][0]
print(first_event['turn_count'], len(first_event['candidates']), first_event['candidates'][:4])
```

实际输出是 `1 100 [698, 32947, 39930, 29708]`。这是供话语排序任务选择的 100 条候选话语的编号，这里只显示前四个；编号指向话语库里的文本。它们不是客服连续说出的 100 句话，也不是会话的事件号。要读客服当时实际说的那一句，仍然看这条事件的 `text`。

读完再按角色拆一次，就知道各自回答哪一类问题：

| 抽取对象 | 这段会话中的全部事件序号 | 单看这一组会漏掉什么 |
|---|---|---|
| 顾客（6 条） | 2、4、5、8、9、14 | 第 4、5 条是对同一个追问的分开作答；去掉第 3 条，就不知道为什么连续提供两项资料 |
| 客服（7 条） | 1、3、7、10、12、13、15 | 能还原问过什么、告知过什么，但客服说“稍候”不能代替后台状态 |
| 动作（2 条） | 6、11 | 能区分调出账户与进入核验，却不能从动作数推出核验成功次数 |

这也解释了为什么保留原事件号有用。只导出聊天文本会剩下 13 条消息：原事件 12 的客服答复成了消息列表的第 10 条。如果工程同事让你复核“第 10 条”，先问清他数的是消息还是事件。用“开发划分、会话 3532、`delexed` 的事件 12”定位，两个人才能查到同一处。

即使保留了全部动作，数组位置也不一定等于原事件号。下面是会话 5185 中连续存放的五项：

| 数组位置（从 1 数起） | 12 | 13 | 14 | 15 | 16 |
|---|---:|---:|---:|---:|---:|
| 原事件号 `turn_count` | 12 | 13 | 18 | 19 | 20 |

要找事件 18，应按 `turn_count == 18` 查，在这段里找到的是第 14 项。导出记录从 13 跳到 18，不能凭缺号猜测中间发生过什么。逐段检查全部 10,042 段会话，有 677 段至少一项的位置与原事件号不一致。这提醒我们换一种查找方式，不表示要删掉这 677 段。

现在回到会话 3532，把它倒回事件 10，暂时遮住后面的行。每往下读一行，只问：和刚才相比，我多知道了什么？

| 读到哪里 | 刚读到的记录 | 此刻能说什么 |
|---|---|---|
| 事件 10 后 | 客服请顾客稍候 | 这是客服的发言；此刻还没读到下一条后台状态。 |
| 事件 11 后 | 后台显示身份核验进行中 | 比刚才多了一条核验状态，但“进行中”不是“已通过”。 |
| 事件 12 后 | 客服告知用户名 | 新增的是一句答复，不是一张核验通过的回执。不能用这句话倒推客服在上一步已经看到了通过结果。 |

**面试官反问：既然记录提供了下一步动作，为什么不直接把它当标准答案？**

要看题目问什么。如果问“历史客服接下来做了什么”，下一事件就是可核对的答案。如果问“按本公司的授权规则，现在应不应该披露用户名”，需要当时生效的规则和核验结果。两个问题的输入前缀可以完全相同，答案的裁判却不是同一个。换到退款也是如此：“客服接着查进度”可以从会话判定，“资金已到账”必须另找资金记录。

## 7.3 把这 15 个事件放回全库：这样的会话算长吗？

把每段会话的 `delexed` 长度取一次，再从短到长排序。这里数的是事件，不是字数，也不是顾客与客服一来一回的次数。

```python
from math import ceil
from statistics import median

lengths = sorted(len(row['delexed']) for rows in splits.values() for row in rows)
print(len(lengths), lengths[0], median(lengths), lengths[ceil(0.9 * len(lengths)) - 1], lengths[-1])
```

| 会话总数 | 最短 | 中位数 | 第 90 百分位（向上取整定位） | 最长 |
|---:|---:|---:|---:|---:|
| 10,042 | 6 | 21 | 32 | 75 |

刚读的 15 个事件比中位数短。至少九成会话不超过 32 个事件，但最长的一段有 75 个；如果读数据时固定只看前 32 项，就不能声称自己看到了每段会话怎样结束。现在换个问题：这些会话分在哪些划分，各有多少发言和动作？

假设有人告诉你“我们有七万多条顾客数据”，先不要据此估算训练规模。在下面的训练划分里，71,259 是顾客发言的条数，8,034 才是会话数。一个人先给姓名、再补联系方式，可以占两条发言，却仍在办同一件事。反过来，同一段会话也可能中途改变诉求，不能宣称有多少会话就办成了多少事项。

继续使用上面读入的 `splits`，只沿 `delexed` 计数。

```python
flows = Counter()
for split, conversations in splits.items():
    roles = Counter(event['speaker'] for conversation in conversations
                    for event in conversation['delexed'])
    print(split, len(conversations), roles['customer'], roles['agent'], roles['action'])
    flows.update(conversation['scenario']['flow'] for conversation in conversations)
print(flows.most_common())
```

前四个数字依次回答“有多少段服务记录、多少条顾客发言、多少条客服发言、多少条动作记录”。本地文件的实际结果如下。

| 划分 | 会话 | 顾客发言 | 客服发言 | 动作记录 |
|---|---:|---:|---:|---:|
| train（训练） | 8,034 | 71,259 | 75,985 | 29,190 |
| dev（开发） | 1,004 | 9,096 | 9,600 | 3,684 |
| test（测试） | 1,004 | 9,017 | 9,544 | 3,608 |

这里对测试划分只做汇总盘点，不拿它的答复挑方法。往后如果从一段会话剪出多个前缀，要保留同一个会话来源；若把前半段留作训练、后半段留作独立验收，模型可能已经见过验收对象。到了企业，还得看同一订单是否跨会话重开：原表的一行是什么，由文件格式决定；哪些行不能分开，由你的业务问题决定。

### 分业务流程看，会话落在哪里？

上面代码的最后一行按 `scenario.flow` 分组，每段会话只计一次。三个划分共 10,042 段，全部流程列在下面。中文是便于阅读的释义，不是新增标签。

| 业务流程 | 会话数 | 业务流程 | 会话数 |
|---|---:|---|---:|
| storewide_query（店铺综合咨询） | 1,094 | order_issue（订单问题） | 1,040 |
| purchase_dispute（购买争议） | 1,076 | troubleshoot_site（网站问题排查） | 1,026 |
| product_defect（商品缺陷） | 1,070 | shipping_issue（配送问题） | 1,020 |
| account_access（账户访问） | 1,048 | subscription_inquiry（订阅咨询） | 910 |
| single_item_query（单品咨询） | 1,045 | manage_account（账户管理） | 713 |

这张表最适合当**找材料的索引**。要研究顾客怎么描述包裹问题，优先打开配送流程，比在十万条发言里搜索“包裹”更容易保留上下文。但 1,020 不能填进“成功签收”一栏：流程名既没说包裹最后到了哪里，也没说这一千多段覆盖了多少种失败状态。更不能拿这些比例预测企业明天会来多少配送投诉；做容量估算，应当去取这家企业按时间记录的实际请求。

这 10,042 段会话里有没有重复？先约定比什么：不看会话编号，按原顺序比较 `delexed` 中每个事件的 `(speaker, text)`，动作也算，大小写和标点原样保留。按这个口径，全库得到 10,042 个不同的完整序列。两段会话里出现同一句后台通知，并不是整段会话重复；反过来，从同一会话分别截取前 5 项和前 6 项，两个序列虽然不相等，却共享前 5 项，不能因此当成独立样本。

## 7.4 从流程查到子流程和动作：ABCD 三张标签表

上面的分布表回答“每个流程有多少段会话”；下面三表依据本册固定的 [ABCD 标签定义](../../projects-25-vertical-post-training/external/abcd/ontology.json)，回答“打开一段会话，该怎样读它的标签”。以 3532 为例：它属于什么业务？`account_access`（账户访问）。顾客来办什么？`recover_username`（找回用户名）。第 6 个事件做了哪一步？`pull-up-account`（调出账户）。下面三张表分别查这三个问题，不必把词表背下来。英文是原标签，中文是释义。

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

这三张表数的是标签种类，不是办理次数。例如 `shopping_cart` 是网站故障排查下的子流程，不代表客服修改过购物车；`offer-refund` 是提出退款方案的动作，也不是资金已到账的回执。

**换一段会话自查。** 任选开发集中的另一段，先记下划分和会话编号；不看 `scenario`，顺着事件读一遍，分别数顾客、客服和动作，核对三数之和是否等于事件总数。再打开场景字段，查明流程和子流程，挑一个动作按原事件号找回来。如果能把原件交给另一位同事，让他找到同一处并解释同一组数字，本章的任务就完成了。第八章才把这些材料拿去对照企业需求。

本章可运行代码：[完整脚本](../../projects-25-vertical-post-training/customer-support-workflow/scripts/ch07_inspect_abcd.py)（从仓库根目录运行）。

## 章末面试题

**1．为什么不能用事件总数回答“有多少段服务记录”？**

**回答要点：** 同一段会话会产生多次发言和动作。要数会话就数各划分中的会话记录，要数动作才进入事件列表筛选角色，两种统计不能互换。

**2．`original` 和 `delexed` 各有 15 项，合起来有多少次互动？**

**回答要点：** 示例中仍是 15 个事件。两份视图描述同一段互动，区别是表示方式，不是又发生了一遍。

**3．为什么只保留聊天文本后，事件号会和消息行号对不上？**

**回答要点：** 动作也占一个事件号。会话 3532 的事件 6 和 11 都是动作，去掉它们，原事件 12 就成了第 10 条消息。摘录时应保留划分、会话编号和原事件号。

**4．`shopping_cart` 指的是一次加购动作吗？**

**回答要点：** 先查它属于哪张表。这里它是网站故障排查下面的子流程，说明顾客遇到哪类问题；要知道客服随后做了什么，应查具体会话的事件流。

**5．文件里的场景标签能直接当成顾客输入吗？**

**回答要点：** 不能默认如此。标签是采集时的场景说明，顾客发言才是对话中可见的内容。若要观察客服何时才听明白诉求，应按当时的会话前缀阅读，而不是事先告诉它子流程名。

数据来源与复核：[ABCD 项目说明](https://github.com/asappresearch/abcd)、[原始论文](https://aclanthology.org/2021.naacl-main.239/)。本章数量来自本册本地 v1.1 文件；未分发原始对话。

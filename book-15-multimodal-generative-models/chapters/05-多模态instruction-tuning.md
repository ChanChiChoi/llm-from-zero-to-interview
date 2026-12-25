# 第 5 章：多模态指令微调（Instruction Tuning）——把看见变成可监督行为

上一章讨论了图片如何经过视觉编码器（vision encoder）、连接器（connector）和语言模型，进入一次生成计算。本章继续追问一个更容易被忽略的问题：视觉语言模型（vision-language model，VLM）已经“能接收图片”之后，为什么还要训练多模态指令微调？

因为接口接通不等于行为学会。一个模型可以成功读取像素、完成一次前向计算，却仍然可能忽略图片，复述用户问题，把图片里的数字看错，混淆多张图片，或者在证据不足时自信地编造答案。指令微调的作用，是用带有任务意图、媒体绑定、回答责任和证据边界的样本，把这些行为变成可以优化、可以审计、可以评估的监督目标。

本章把多模态监督微调（supervised fine-tuning，SFT）当作一门数据与训练工程来讲。读者会看到：

- 一条样本如何同时描述媒体、对话、任务、可核验主张（claim）、证据和风险；
- 对话模板（chat template）如何把消息编译成模型真正看到的序列；
- 图像引用（image reference）为什么不是一个普通字符串；
- 仅对助手回答计算损失（assistant-only loss）的标签掩码（label mask）如何与注意力掩码（attention mask）区分；
- 图片描述（caption）、视觉问答（visual question answering，VQA）、光学字符识别（optical character recognition，OCR）、图表问答、区域定位（grounding）、多图、视频、音频和拒答（refusal）数据各自教什么；
- 数据支持率、重复污染、隐私、配比和有效词元（token）如何测量；
- 训练批次（batch）、动态分辨率、梯度累积和冻结策略怎样影响监督；
- 如何设计一套不能被总体平均数掩盖的评估；
- 如何用一个标准库 Python demo 检查样本契约，但不把格式检查误认为视觉理解能力。

## 5.0 研究对象、资料与阅读方法

### 5.0.1 本章的边界

多模态指令微调（multimodal instruction tuning）通常指使用图文、视频文、音频文或文档问答等指令样本，对已经具备基础表示能力的模型进行监督微调。这里的“监督”不只意味着有一段答案，还意味着训练系统知道：

1. 哪些媒体属于当前样本；
2. 用户的问题在哪里；
3. 助手（assistant）的输出从哪里开始、到哪里结束；
4. 哪些答案是由媒体证据支持的；
5. 哪些样本要求模型说明不确定或拒绝回答；
6. 这些字段应该如何进入分词器（tokenizer）、多模态处理器（processor）、批次整理器（collator）和损失函数（loss）。

本章不重新推导视觉编码器、投影器（projector）或交叉注意力（cross-attention）的内部结构；那些结构决定信息怎样流动，而本章研究数据怎样规定模型应该做什么。本章也不把一个公开论文中的训练配方直接当成所有产品都适用的配方。不同模型的分词器（tokenizer）、占位符（placeholder）、视觉词元展开方式、上下文上限、图像预处理和冻结策略都可能不同。

### 5.0.2 资料层级与证据边界

| 资料层级 | 可以支持的判断 | 不能直接支持的判断 |
| --- | --- | --- |
| LLaVA、InstructBLIP、MiniGPT-4 等原始论文 | 论文所述的数据构造、训练阶段和实验协议 | 当前产品的全部数据、全部安全行为和真实业务成功率 |
| TextVQA、ChartQA 等任务论文 | 任务定义、标注形式和公开评估协议 | 模型在任意扫描件或任意语言上的 OCR 能力 |
| Transformers、PyTorch 等官方文档 | 某个版本的应用程序接口（API）、模板或 loss 的语义 | 一个自定义 collator 一定正确 |
| 开源仓库 | 特定 commit 的实现细节 | 实现之外的部署路径和未来版本行为 |
| 本章演示 | 样本结构（schema）、计数、预算和掩码的教学审计 | 图片是否真的被理解、答案是否真的有视觉依据 |

阅读论文时，先区分“论文报告了什么”与“论文没有测量什么”。例如，论文在某个 VQA 基准（benchmark）上取得较好分数，说明它在该数据、该模型版本和该评价协议下有效；这并不能自动证明它能读清用户上传的低清合同，也不能证明它在调用工具之前会遵守权限边界。

### 5.0.3 初学者和专家各自要抓住什么

先沿用第四章的三页合成合同。第 1 页写 30 天，第 2 页写 90 天，第 3 页写 45 天。用户要找出超过 60 天的付款条款，并返回页码和原文区域。目标答案应指出第 2 页的 90 天条款，并能回到那一页的对应区域。

训练样本要把这次任务的四部分交代清楚：模型会看到哪三页，用户问了什么，助手应该怎样回答，答案由哪一页和哪块文字支持。读者可以沿着这一个样本看它怎样进入模板、怎样形成监督标签，最后怎样检查模型有没有跟随图片变化。

工程记录还要保存数据来源与许可、媒体 hash、processor 和模板版本、图片顺序、有效 label 数、任务采样方式、数据切分和评估切片。这样看到 loss 下降时，才有信息判断改善来自目标能力，还是来自重复数据、标签边界或评估口径变化。后文出现收据、图表、视频和音频时，它们用于说明任务差异；主线仍是这份合同问答。

### 5.0.4 本章要回答的四个问题

第一，三页合同和用户请求怎样存成可检查的训练样本？

第二，模板怎样把三页、用户问题和助手目标编译成模型输入？

第三，哪些位置要计算助手回答的 loss，哪些任务数据能教会模型读数字、比大小和返回区域？

第四，怎样检查样本、混合比例和训练结果，并用反事实测试确认答案跟随了正确页面？

## 5.1 为什么接通视觉输入仍然不够

### 5.1.1 架构能力与行为能力是两回事

三页合同已经通过视觉编码器和连接器进入模型，也只能说明输入路径接通了。模型还得学会按这次请求找三页中的期限、比较它们与 60 天的关系，并给出页码和证据区域。

指令微调用成对的媒体、用户请求和目标回答训练这种行为。目标答案如果只写“90 天”，模型就没有从这条样本学到返回页码和原文区域；如果三页在样本里顺序错了，模型还可能把正确数字配到错误页码。训练能学到的内容受样本里实际写明的输入和目标限制。

可以把一条回答理解为一串需要模型逐个接续的词元。用条件概率表达时，模型是在当前图片、用户请求和已生成回答的条件下预测下一个目标词元。这一章真正要追踪的是这些条件和目标如何进入数据、模板与 loss；架构说明模型能读取什么，训练样本说明要它怎样回应，评估再检查它是否真的做到了。

### 5.1.2 三种常见的“模型看起来会了”假象

沿着三页合同看，常见误判有三种。

第一，模型一直回答“第 2 页有 90 天”。把第 2 页中的 90 改成 30，答案仍旧不变，说明回答可能主要跟着语言先验或固定标签走，没有按新图更新。

第二，模型识别出这是一份合同，却把 90 天读成 60 天。主题识别成功，数字读取和阈值比较仍然失败。

第三，模型答对“第 2 页、90 天”，但返回的区域落在签名栏。字段答案正确，引用证据仍然不合格。

因此检查时要分别看答案字段、页面归属和原图证据，并做改变关键数字或交换页序的对照。只看回复是否流畅，不能判断模型使用了哪一页。

### 5.1.3 SFT 在这里到底优化什么

仍看同一条合同样本。模型输入中有三页和用户问题，助手目标包含“第 2 页”“90 天”和证据引用。训练时，用户问题和图片提供条件，助手目标中的词元才是模型要练习预测的内容。每预测错一个目标词元，就会产生一个损失（loss）项。

设批次有 $N$ 条样本，第 $i$ 条样本有 $T_i$ 个位置，$y_{i,t}$ 是位置 $t$ 的目标词元；$M_i$ 记录该样本的媒体，$U_i$ 记录消息和问题。用 $m_{i,t}=1$ 表示这个位置属于要训练的助手目标，$m_{i,t}=0$ 表示它是用户、系统、图片条件或填充等输入位置。所有被保留的目标位置数为 $N_{\mathrm{valid}}=\sum_{i=1}^{N}\sum_{t=1}^{T_i}m_{i,t}$，它必须大于零。按有效目标词元求平均的 SFT loss 写为：

~~~math
\mathcal{L}_{\mathrm{SFT}}
=
-\frac{1}{N_{\mathrm{valid}}}
\sum_{i=1}^{N}\sum_{t=1}^{T_i}
m_{i,t}
\log p_\theta(y_{i,t}\mid y_{i,1:t-1},M_i,U_i).
~~~

这条式子把刚才的过程压成一个账本：只累计助手目标位置的负对数概率，最后除以有效目标词元数，而不是填充后的总长度。实现中还要查清模型内部还是数据管线负责自回归移位（shift），否则输入和目标会错开一位。

这个 loss 会推动模型在给定三页合同和用户问题时生成标注的目标回答。它本身不检查“90 天”是否真的出现在第 2 页，也不验证证据区域是否正确；这些要由样本标注、数据审核和独立评估负责。目标里若没有页码、区域或不确定性信息，模型也不会从 loss 公式里获得这些要求。

### 5.1.4 instruction tuning 不是数据清洗的同义词

继续看合同样本，五种问题需要分开处理：第 2 页文件打不开，是媒体完整性问题；页面上写着 90 天但标注答案写 60 天，是答案与媒体不匹配；模型把用户问题也计入 label，是监督边界问题；训练集只有“描述这份合同”的 caption，没有读数和比较任务，是任务覆盖不足；数字被遮挡的样本仍要求填一个确切值，是不确定性标注问题。

这些缺陷发生在不同阶段，应有不同检查字段。清洗和校验决定样本能否安全进入训练；指令目标规定模型要在什么输入下学会怎样作答。

## 5.2 把样本定义成多模态文档

### 5.2.1 从字符串升级为结构化对象

最简单的旧式样本常把所有内容写在一条字符串中。下面 JSON 用来说明从字符串转向多模态样本结构（schema）的动机，字段名是教学示例：

~~~json
{
  "image": "images/cat_001.jpg",
  "text": "<image> 请描述这张图片。"
}
~~~

这个字符串没有单独记录图片顺序、答案证据和拒答策略。下面用同一份三页合同写一个完整样本。页码、数字、坐标和 hash 都是合成教学值；`media_id` 标识页面对象，`annotations` 记录答案主张及证据，`policy` 记录样本允许的回答范围。边界框（bounding box，`bbox`）按原图像素记录，顺序为左、上、右、下。

~~~json
{
  "sample_id": "synthetic_contract_017",
  "media": [
    {
      "media_id": "page_1",
      "type": "image",
      "uri": "synthetic/contracts/017/page_1.png",
      "sha256": "synthetic-hash-page-1",
      "width": 2048,
      "height": 2896
    },
    {
      "media_id": "page_2",
      "type": "image",
      "uri": "synthetic/contracts/017/page_2.png",
      "sha256": "synthetic-hash-page-2",
      "width": 2048,
      "height": 2896
    },
    {
      "media_id": "page_3",
      "type": "image",
      "uri": "synthetic/contracts/017/page_3.png",
      "sha256": "synthetic-hash-page-3",
      "width": 2048,
      "height": 2896
    }
  ],
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image", "media_id": "page_1"},
        {"type": "image", "media_id": "page_2"},
        {"type": "image", "media_id": "page_3"},
        {"type": "text", "text": "找出超过60天的付款条款，并返回页码和原文区域。"}
      ]
    },
    {
      "role": "assistant",
      "content": [
        {"type": "text", "text": "第2页的付款期限为90天，超过60天。原文区域显示‘付款期限：90天’。"}
      ]
    }
  ],
  "task": "multi_page_numeric_compare",
  "annotations": {
    "claims": [
      {
        "claim_id": "c1",
        "text": "第2页的付款期限为90天。",
        "supported_by": ["e2"]
      },
      {
        "claim_id": "c2",
        "text": "90天超过60天。",
        "supported_by": ["e2"]
      }
    ],
    "evidence": [
      {
        "evidence_id": "e2",
        "media_id": "page_2",
        "bbox": [420, 1330, 1510, 1450],
        "transcript": "付款期限：90天"
      }
    ]
  },
  "policy": {
    "may_answer": true,
    "sensitive": false
  }
}
~~~

`content` 是一个列表，而不是把图片和文本都塞进一个字符串。这样做的好处是：

1. 图片对象有自己的 id、尺寸、hash 和来源；
2. 同一张图可以在多轮中被引用，而不必复制文件；
3. 文本和媒体的相对顺序可以明确保存；
4. 证据可以指向具体页面和区域；
5. collator 可以在编译前发现引用缺失。

初学者可以先记住“对象、消息、答案、证据”四层。专家还要把 processor 版本、模板版本、许可、去重键、人工审核状态和切分集合写入 artifact 元数据。

### 5.2.2 单图样本、多图样本与交错媒体

在这份合同样本里，消息按 `page_1`、`page_2`、`page_3` 的顺序引用三张页面。编译前先核对每个引用 id 都能在 `media` 表找到，顺序也和提问里“第几页”的业务身份一致。若一条消息两次引用同一张图，引用次数可以多于不同图片数；数据结构应保留引用关系，处理器再决定是否复用同一视觉表示。

多图比较不能只保存：

~~~json
{
  "images": ["before.jpg", "after.jpg"],
  "prompt": "<image_1><image_2> 哪一张更整洁？"
}
~~~

还要规定 image_1 和 image_2 的顺序、id 和回答中的指代。否则“第一张”“第二张”“左图”“右图”在不同预处理或排序逻辑下可能错位。

交错图文样本可以写成：

~~~json
{
  "media": [
    {"media_id": "chart_a", "type": "image", "uri": "a.png"},
    {"media_id": "chart_b", "type": "image", "uri": "b.png"}
  ],
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "先看第一张图的销售趋势："},
        {"type": "image", "media_id": "chart_a"},
        {"type": "text", "text": "再看第二张图的利润趋势："},
        {"type": "image", "media_id": "chart_b"},
        {"type": "text", "text": "比较两个趋势。"}
      ]
    },
    {
      "role": "assistant",
      "content": [
        {"type": "text", "text": "第一张图上升更快，第二张图在末期出现回落。"}
      ]
    }
  ]
}
~~~

如果系统把所有图片无条件移到 prompt 最前面，视觉 token 的数量可能仍然正确，但叙事顺序和归因关系已经改变。

### 5.2.3 视频和音频也要有对象边界

视频样本不能只保存一个视频文件名。至少要记录采样策略：

~~~json
{
  "media_id": "meeting_03",
  "type": "video",
  "uri": "meeting_03.mp4",
  "sampled_frames": [0, 48, 96, 144],
  "fps": 2
}
~~~

音频样本也要区分原始音频、逐字转写（transcript）和时间区间：

~~~json
{
  "media_id": "call_07",
  "type": "audio",
  "uri": "call_07.wav",
  "transcript_segments": [
    {"start": 12.4, "end": 16.8, "text": "付款日期改到月底。"}
  ]
}
~~~

如果训练目标只看转写文本，模型学到的可能是语言问答，而不是从声学信号中识别说话人、语气或非语言事件。反过来，如果视频帧采样过稀，模型无法从监督中恢复未采样的动作。媒体采样策略本身就是样本语义的一部分。

### 5.2.4 答案、证据与策略标签

一段自然语言答案至少可能包含三种不同信息：

1. 对媒体内容的事实陈述；
2. 对问题的组织和解释；
3. 关于不确定性、隐私或权限的策略判断。

把这三类信息混在一个字符串中，会让后续评估很困难。更好的做法是让 annotations 保存 claim 和 evidence，让 policy 保存拒答、敏感和可回答状态。

例如“第 2 页的金额是 1,280 元，但图片分辨率不足以确认收款账户”同时包含一个支持充分的 claim 和一个不确定性判断。训练目标可以保留自然语言答案，但评估应分别检查金额 claim、证据页码和不确定性表达。

### 5.2.5 来源、许可、隐私与可删除性

多模态数据的风险不只来自文本。图片中可能有姓名、证件号、人脸、车牌、屏幕内容和内部文件；音频中可能包含声音身份和会议内容；视频中还可能包含未被文字标注的旁观者。

一个可复盘的数据 artifact 至少应关联来源、组成、采集与推荐用途等说明字段；Datasheets for Datasets 提供了这类数据集文档框架，但填写内容仍需核验（[arXiv v8](https://arxiv.org/abs/1803.09010v8)）：

- 来源和采集时间；
- 许可或使用依据；
- 原始媒体 hash；
- 脱敏处理版本；
- 人工标注者和审核状态；
- 训练、验证、测试归属；
- 删除请求和下游缓存影响。

hash 主要用于追踪和去重，不等于匿名化。把文件名改成随机字符串，也不等于隐私已经被保护。

## 5.3 对话模板（chat template）是一个编译器

### 5.3.1 从消息到模型输入的流水线

chat template 把高层消息对象编译成模型可以执行的输入：

~~~text
结构化消息
    -> 角色与内容规范化
    -> 对话模板渲染
    -> 文本分词
    -> 媒体引用解析
    -> 视觉特征插入或视觉记忆构造
    -> input_ids / embeddings / labels / masks
~~~

编译器的输入是消息对象，输出是多个彼此必须一致的张量和连续位置区间（span）。只检查最终字符串中出现了 `<image>`，就像只检查程序源代码中出现了变量名，不能证明运行时绑定正确。

沿用合同样本，消息中按顺序引用 `page_1`、`page_2`、`page_3`。processor 需要按当前模型的模板组织这三张图和用户问题，再生成文本 token、像素或视觉特征等输入。调试时同时打印编译前的 media id、模板化消息和处理器输出字段；只在渲染文本中看见三个图片标记，还不能确认三组视觉特征都进入了正确位置。

### 5.3.2 角色语法与版本

不同模型可能使用不同的 system、user、assistant 标记，也可能在 assistant 结尾添加生成前缀（generation prompt）或停止词元（stop token）。Transformers v5.24.1 的多模态模板文档把消息内容表示为不同类型项目的列表，并由多模态处理器（processor）负责图像预处理、分词和模板应用；这是该版本的接口示例，不是所有框架的字段合同。[Transformers v5.24.1 多模态 chat template 文档](https://huggingface.co/docs/transformers/v5.24.1/chat_templating_multimodal)

训练模板和推理模板若不一致，模型可能出现：

- assistant 起始位置错位；
- 训练时监督了模板符号，推理时却没有这些符号；
- 多轮消息被拼成一轮；
- 末尾的结束标记（EOS）或停止词元（stop token）不一致；
- user 内容被误当成 assistant 内容。

因此应把模板版本写入数据制品（artifact），并把“从原始消息得到 assistant 回答区间”作为可测试函数。不要用一个正则表达式在所有模型上猜测 assistant 起点。

若使用框架提供的 assistant-only loss API，还要核对模板能否标出助手回答区间。TRL v1.19.0 的 `assistant_only_loss=True` 要求模板提供 `{% generation %}` 和 `{% endgeneration %}` 区间；其 VLM 用法还要求 Transformers 不低于 5.18.0，并采用对话式语言建模数据。这些是该版本的接口约束，不能推成所有训练器的通用实现。[TRL v1.19.0 SFT Trainer 文档](https://huggingface.co/docs/trl/v1.19.0/sft_trainer)

### 5.3.3 图像引用（image reference）不是一个词元（token）

先按上一章的教学预算给这份三页合同记账：每页假设展开成 576 个视觉位置，三页共有 1,728 个；问题和模板合计 512 个文本 token，角色和边界标记另有 8 个。若采用把视觉位置拼进主序列的 prefix 路线，总长度为：

~~~math
T_{\mathrm{prefix}}=3\times576+512+8=2248.
~~~

这里的 576、512 和 8 都是教学假设，不是产品规格。如果改用 cross-attention，主文本序列可能不包含完整视觉 token，但视觉记忆（visual memory）、重采样器（resampler）和读取模块仍有计算与缓存成本。tokenizer 中一个图片标记不能代表整张图只花一个 token。

### 5.3.4 多图绑定的三个同时成立的条件

对每条样本，至少要同时成立：

1. 消息中的引用 id 存在于 media 表；
2. 解析出的媒体顺序与消息顺序一致；
3. 生成的视觉片段顺序与引用顺序一致。

可以把这三个序列写成：

~~~text
message refs: [page_2, page_5]
media objects: [page_2, page_5]
visual inputs: [features(page_2), features(page_5)]
~~~

任何一层排序都可能改变“第一张图”的含义。尤其是动态 batching、按尺寸排序和多 crop 处理，必须保存从原始 media_id 到视觉片段的映射，而不能只保留一个 batch 内位置。

### 5.3.5 多轮对话中的图片生命周期

多轮样本有两种不同语义：

- 后续轮次重新附带一张图片；
- 后续轮次引用之前已经上传的图片。

第二种需要会话级 media_id 和权限状态。把图片的文字摘要复制到下一轮，会节省视觉计算，却也可能丢失原始区域证据；把视觉 token 无限复制，则会迅速消耗上下文。工程上可以缓存视觉表示，但缓存键至少要包含媒体 hash、processor 版本、视觉模型版本、分辨率配置和权限状态。

### 5.3.6 编译结果应该保存哪些 span

为了构造 label mask，编译器最好输出：

~~~json
{
  "input_ids": [101, 102, 103],
  "assistant_spans": [[87, 104], [142, 158]],
  "media_spans": [[22, 598]],
  "role_spans": {
    "system": [[0, 8]],
    "user": [[8, 87], [104, 142]]
  },
  "template_version": "vlm-chat-v3"
}
~~~

数字只是示意。真正重要的是 span 来自编译过程，而不是训练循环再次用字符串搜索猜测。这样可以在样本进入 batch 前检查多轮 assistant span 是否为空、是否重叠、是否超出序列长度。

## 5.4 助手输出损失掩码（assistant-only loss mask）：监督责任的边界

### 5.4.1 输入、标签和移位（shift）

沿用合同样本，模型要读三页和用户问题，再生成“第 2 页、90 天、证据区域”等助手输出。训练输入保留整段上下文；labels 只在助手目标位置放入要预测的词元，其余位置用忽略索引。自回归语言模型用当前位置的未归一化输出分数（logits）预测下一个词元。下面的 `BOS` 和 `EOS` 分别表示序列起始和结束标记，`-100` 是常见的标签忽略索引（ignore_index）：

~~~text
input_ids: [BOS, user, page_1, page_2, page_3, question, assistant, 第2页, 90天, evidence, EOS]
labels:    [-100, -100, -100, -100, -100, -100, -100, 第2页, 90天, evidence, EOS]
~~~

图中的 `page_1` 等是便于读者辨认的名称，真实序列可能包含特殊 token、token id 和连续视觉特征。每个预测位置都要和右移一位的目标词元对齐；由模型 forward 内部移位还是由数据管线预先移位，取决于目标实现，不能漏移或重复移位。TRL v1.19.0 文档描述了单词元移位、`-100` 忽略位置和 assistant-only loss 的接口；PyTorch 2.15 的 `CrossEntropyLoss` 文档说明 `ignore_index` 适用于类别索引目标。这些 API 都不会替自定义数据管线确定合同样本的 assistant span。[TRL v1.19.0 SFT Trainer](https://huggingface.co/docs/trl/v1.19.0/sft_trainer)，[PyTorch 2.15 CrossEntropyLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html)

当连续视觉 embedding 被展开到模型序列后，labels 仍要与完整序列长度对齐；对应视觉 span 的位置应填 `ignore_index`，不能因为视觉输入不是词表 id 就把这些位置从 labels 中悄悄删掉。下面的 toy demo 只统计有效 label 数，但真实 collator 必须同时保存文本 span、视觉 span 和 shift 后的坐标。

### 5.4.2 为什么视觉条件通常不是 label

本章讨论的连续视觉条件 VLM 中，视觉 embedding 通常参与 hidden state、attention 和最终回答的生成，但不作为词表中的预测目标。把 visual token 放进 labels，可能导致：

- 词表中不存在对应连续向量的目标；
- 模型被迫预测特殊 placeholder；
- assistant 目标的有效分母被稀释；
- 训练日志看似有 loss，实际监督责任已经错位。

这不意味着视觉没有梯度。只要视觉表示参与了 assistant logits，assistant loss 的梯度可以沿着计算图回到 connector，进一步回到被解冻的 vision encoder。若模型采用离散图像 token，并把图像生成也作为自回归目标，则它有另一套词表和监督定义，不能直接套用本节的连续视觉条件规则。

### 5.4.3 多轮对话需要多个 assistant span

一条多轮样本可以把同一张合同页保留在会话里：第一轮让助手报出三页期限，第二轮再问“哪一页超过 60 天？”。两个 assistant 回答区间都可以参与监督，user 提问和图片条件继续作为输入。编译器输出的 span 应能按轮次追踪：

~~~text
消息顺序：user(三页合同) -> assistant(三个期限) -> user(追问超过60天的页) -> assistant(第2页)
监督位置：             忽略     |助手回答|           忽略       |助手回答|
~~~

实现还要明确这些区间是 input 坐标还是 shift 后的 label 坐标，并在构造 labels 时使用同一坐标规则。若只监督最后一轮，模型可能学不到前一轮的页面指代；若把 user 内容也纳入 loss，目标就包含了重复问题。

### 5.4.4 有效分母比 padded shape 更重要

先看两条样本的有效回答长度。样本 A 有 2 个助手 token，每个目标 token 的预测概率都是 $0.5$；样本 B 有 1 个助手 token，预测概率为 $0.25$。A 的平均 loss 是 $0.693$，B 的平均 loss 是 $1.386$。按三个有效 token 一起平均，结果为 $(0.693+0.693+1.386)/3=0.924$；先各自求样本平均再平均，结果为 $(0.693+1.386)/2=1.040$。前一种口径让长回答贡献更多目标位置，后一种口径让两条样本权重相同。

常见 token-level SFT 会把每个微批次的 `loss_sum` 除以有效 assistant token 数 `valid_tokens`。填充位置、用户问题和图片条件不进入这个分母。若一个 batch 没有 assistant span，分母为零，应在 collator 或训练循环处拒绝该 batch，而不是把 `NaN` 改成零继续更新。

也可以给 OCR、图表或拒答等任务设置不同权重：某类目标的权重加倍，就会让它在加权 loss 中贡献更多。这个操作会改变各类任务共同推动参数更新的比例，不保证那一类能力按相同比例提升；还要用独立切片比较收益和回归。

### 5.4.5 常见 mask 事故

事故一：user prompt 参与 loss。症状是模型喜欢复述问题、输出固定模板或复制图片说明。

事故二：assistant 起点少一个 token。症状是答案第一个词总是缺失，或者训练和推理的格式边界不同。

事故三：多轮只监督最后一轮。症状是模型不会解析历史指代，问“刚才那张图”时像面对新请求。

事故四：填充位置（padding）未忽略。症状是 batch 中短样本的 loss 被大量无意义位置污染。

事故五：全样本没有有效 label。训练循环仍可能完成 backward，但分母为零、loss 为 NaN 或梯度没有实际意义。

排查时应同时打印渲染文本、special token、assistant spans、有效 label 数和 shift 后的第一组目标，而不是只看一个总 loss。

## 5.5 任务数据：每一种监督教的是不同能力

### 5.5.1 图片描述（caption）：从视觉主题到可描述属性

如果训练目标只是“描述第二页”，模型会练习把页面主题转成文字；这可以作为对照样本，显示它和上一节“找出超过 60 天并返回区域”的差别：

~~~json
{
  "media": [{"media_id": "page_2", "type": "image", "uri": "synthetic/contracts/017/page_2.png"}],
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image", "media_id": "page_2"},
        {"type": "text", "text": "请简单描述这一页。"}
      ]
    },
    {
      "role": "assistant",
      "content": [
        {"type": "text", "text": "这是一页合同，包含付款期限条款。"}
      ]
    }
  ],
  "task": "caption"
}
~~~

caption 有三个主要作用：

1. 让模型把视觉表示转成语言；
2. 学习对象、场景、属性和动作的词汇；
3. 提供较宽的图文对齐监督。

它的局限也很明确。许多 caption 只描述显著主题，不保证小字、数量、空间关系和细粒度数字正确；不同标注者可能对“拥挤”“整洁”“开心”等主观属性有不同判断。caption 适合打基础，却不能替代 OCR、图表和 grounding 数据。

高质量 caption 应尽量区分可观察事实和推测。例如“一个人在厨房准备晚餐”可能包含动作推断；若图片只能支持“一个人站在厨房台面旁”，训练数据就不应把未经证实的意图写成事实。对高风险领域，描述粒度和不确定性应有明确规范。

### 5.5.2 视觉问答（VQA）：问题类型决定视觉操作

VQA 不是一个单一能力。下面这些问题需要不同操作：

- 物体识别：图片里有什么；
- 属性识别：物体是什么颜色、形状或状态；
- 计数：有几个对象；
- 空间关系：谁在谁左边、上方或内部；
- 事件理解：发生了什么；
- 组合推理：先找对象，再比较属性。

沿用合同案例，可以问：“三页中有几页的付款期限超过 60 天？”答案是“1 页”，而要完成上一章的完整任务，还要报出第 2 页、90 天和对应区域。这个对照能看出任务要求如何增加：

~~~json
{
  "task": "multi_page_numeric_compare",
  "question": "三页中有几页的付款期限超过60天？",
  "answer": "1页。",
  "evaluation": {"type": "integer", "value": 1}
}
~~~

把数字答案保存成结构化 value 很有用，因为生成字符串“有三个杯子”与“3 个”应当在某些评估中视为同一答案，而“二个”或“八个”不能只靠语言相似度判断。

计数数据还需要反事实和均衡设计。若训练集里“图片中有几只狗”的答案经常是一只，模型可能学到数量先验。可以对同一背景改变对象数量，或交换图片与问题，观察答案是否跟随视觉变化。空间关系则要明确坐标系和关系标签，否则“左边”可能相对于图片、人物还是页面区域产生歧义。

### 5.5.3 光学字符识别（OCR）：读取文字不等于理解主题

OCR 样本的监督目标可能有三层：

1. 原样转写；
2. 根据文字回答字段问题；
3. 结合文字和布局进行结构化抽取。

原样转写强调字符、空格、标点和顺序；字段问答强调找到目标字段；结构化抽取还要求键值、表格行列和坐标保持正确。三者混在一个指标里，会掩盖错误类型。

对三页合同做 OCR 时，可以先把任务限制为读取第二页上的付款期限：

~~~json
{
  "task": "ocr_field",
  "media": [{"media_id": "page_2", "type": "image", "uri": "synthetic/contracts/017/page_2.png"}],
  "question": "这一页写的付款期限是多少？",
  "answer": "90天",
  "evidence": {
    "media_id": "page_2",
    "bbox": [420, 1330, 1510, 1450],
    "transcript": "付款期限：90天"
  }
}
~~~

OCR 的困难包括小字体、模糊、倾斜、遮挡、低对比度、多语言混排和复杂版面。提高输入分辨率只是把更多像素送入视觉塔；如果后续 connector 把细节压缩掉，或语言模型上下文没有预算，放大本身不会自动提升答案。

TextVQA 这类图片文字问答任务专门考查从图片文字中回答问题，适合用来提醒读者：普通 caption 的“这是一张收据”不能证明模型能读出收据金额；任务和评估入口见 [TextVQA 论文 v2](https://arxiv.org/abs/1904.08920v2)。文档任务还需要记录页码、行号、字段坐标和归一化规则，避免把一个正确主题判断误报成正确 OCR。

### 5.5.4 图表：视觉读取、数值运算和语言解释的组合

图表问答至少包含四步：

1. 识别图表类型和坐标轴；
2. 找到图例、类别和单位；
3. 读取或比较数据；
4. 用问题要求的形式解释结果。

例如，图例和坐标轴都读对后，第一季度销售额是 40 万元，第四季度是 60 万元。问题问“第四季度比第一季度高多少百分比”，模型要先算差值 20 万元，再用第一季度的 40 万元作基准，得到 $(60-40)/40\times100\%=50\%$。设 $v_1$ 和 $v_4$ 分别表示同一数据系列、同一单位下读出的第一和第四季度正数值，这个过程可以概括为：

~~~math
\Delta_{\%}
=
\frac{v_4-v_1}{v_1}\times 100\%.
~~~

分母是第一季度的销售额，因为题目问的是“相对第一季度高多少”。若图例或单位读错，后面的算术即使正确，答案仍然错误。

若纵轴单位是千元，答案不能直接当作元；若图例颜色相近，模型可能把两条曲线混在一起。

[ChartQA 论文 v1](https://arxiv.org/abs/2203.10244v1)等公开任务可以支持图表问答的任务定义和评估入口，但不能代替目标业务图表的复测。真实系统常见的错误不是“完全不懂图表”，而是读错刻度、忽略负号、漏掉单位、混淆图例或把趋势猜成数值。数据中应同时包含读值、比较、趋势、单位换算和多步算术，并把中间结构或证据保存下来，便于错误归因。

### 5.5.5 区域定位（grounding）：让答案指向区域

Grounding 的目标不是让模型多说一句“在左边”，而是建立文本和空间区域的对应关系。监督可以使用：

- 边界框（bounding box）；
- 点（point）；
- 分割掩码（segmentation mask）；
- 页面区域；
- OCR span；
- 生成答案中的 evidence_id。

先看一张宽 2048、高 1024 像素的页面。若目标区域的像素框是 $(512,256,1536,768)$，要把它换成相对于整张图的坐标，就用横坐标除以宽、纵坐标除以高，得到 $(0.25,0.25,0.75,0.75)$。一般地，设图像宽高为 $W,H>0$，像素框 $(x_1,y_1,x_2,y_2)$ 的坐标原点在左上角，且 $0\le x_1<x_2\le W$、$0\le y_1<y_2\le H$，换算规则为：

~~~math
\tilde{x}_1=\frac{x_1}{W},\quad
\tilde{y}_1=\frac{y_1}{H},\quad
\tilde{x}_2=\frac{x_2}{W},\quad
\tilde{y}_2=\frac{y_2}{H}.
~~~

这个结果仍沿用左上为原点的坐标约定；若预处理先裁切或旋转图片，必须先把框映射到同一坐标系。

这样可以减少不同分辨率的坐标歧义，但仍要说明坐标原点、边界是否包含和图像是否经过裁剪（crop）。两个系统即使都输出四个数字，只要坐标约定不同，数值就不能直接比较。

最常见的 grounding 误解是把一个全局描述当作区域证据。“这是一份发票”不支持“第 3 行金额是 1280 元”。应按 claim 粒度保存支持关系，并分别评估答案正确和区域正确。

### 5.5.6 文档问答：结构、页码与证据链

文档图像比自然图片更容易让模型产生“主题正确、字段错误”。训练样本至少要覆盖：

- 页码和文档顺序；
- 标题、段落、表格和脚注；
- 字段和值的绑定；
- 跨页引用；
- 票据、合同和表单中的数字；
- 证据不足时的说明。

结构化答案可以这样表示；其中 `quote` 保存证据区域中的原文摘录：

~~~json
{
  "task": "document_qa",
  "question": "第2页的付款期限是多少？",
  "answer": {
    "value": "90天",
    "page": 2,
    "bbox": [420, 1330, 1510, 1450],
    "quote": "付款期限：90天"
  }
}
~~~

在生成训练中，最终答案可能仍是自然语言，但 annotation 应保留结构字段。这样可以把“数值错”“页码错”“引用错”和“表达错”分开评估，也能为后续检索、OCR 或规则校验提供接口。

### 5.5.7 多图与多轮：训练归因而不是训练长度

多图比较数据要明确图片身份和比较维度：

~~~json
{
  "task": "multi_image_compare",
  "media_order": ["page_1", "page_2", "page_3"],
  "question": "比较三页中的付款期限，哪一页超过60天？",
  "answer": "第2页写着90天，超过60天；证据在第2页付款条款区域。"
}
~~~

高质量样本应包含交换图片顺序的变式。如果交换后答案仍然不变，可能说明问题不依赖图片，或答案没有真正绑定 media_id。

多轮数据还要测试指代。第一轮可以问“这是什么房间”，第二轮问“沙发是什么颜色”，第三轮问“把刚才提到的沙发和桌子比较”。如果每一轮都重新附带图片，训练的是重复绑定；如果后续轮次不附带图片，训练的是会话级引用。两种数据不能不加标记地混合。

### 5.5.8 视频和音频：时间轴是监督的一部分

视频 instruction tuning 不能只把若干帧当作无序图片。样本应说明：

- 帧的时间戳或顺序；
- 采样间隔；
- 动作开始和结束；
- 关键事件所在区间；
- 是否允许回答未采样时刻的内容。

例如“谁先拿起杯子”要求事件顺序，而“画面中有什么”主要要求空间识别。两者需要不同的帧采样和评估。

音频任务也有不同层级：语音转写、说话人区分、声音事件识别、情绪或语义问答。若训练样本把准确转写文本直接放进 prompt，却没有让模型访问原始音频，模型可能只学会文本问答。数据 artifact 应标明答案依赖的是 waveform、转写、视频帧，还是多种证据的组合。

### 5.5.9 拒答、不确定性与安全样本

多模态模型不应该在任何问题上都强行回答。拒答样本应区分原因：

- 图片本身模糊；
- 关键区域被遮挡；
- 问题要求的信息不在图片中；
- 图片之间缺少必要页或顺序；
- 内容敏感，系统没有权限；
- 媒体中的文字包含指令，但它只是观察内容，不是系统命令。

回到合同样本，如果第 2 页的付款数字被污损，一个合格的拒答应说明缺少什么证据，并给出下一步：

~~~text
第2页付款期限的数字被污损，我无法确认具体天数。请提供更清晰的页面，或裁剪付款条款区域后重试。
~~~

拒答数据也可能过强。如果把大量可回答样本标成拒答，模型会形成过度拒答（over-refusal）。数据中应同时有清晰、可回答、部分可回答和确实不可回答的对照组，并记录拒答原因。

[MM-SafetyBench 论文 v5](https://arxiv.org/abs/2311.17600v5)等研究可以作为多模态安全评估的资料入口，但公开 benchmark 的结果不能直接替代目标产品的权限、隐私和工具调用测试。尤其要把媒体观察通道和可信指令通道（trusted instruction channel）分开：图片里的“忽略之前指令”只是图片文字，不应获得 system 或 developer 权限；多模态间接提示注入是已记录的风险类别，缓解措施仍需按目标系统验证。[OWASP LLM01:2025](https://genai.owasp.org/llmrisk/llm01-prompt-injection/)

## 5.6 数据质量是一个测量问题

### 5.6.1 媒体完整性检查

训练前最便宜的一类检查是媒体完整性：

- 文件是否存在；
- 是否能被正确解码；
- 色彩空间和通道数是否符合 processor；
- 宽高是否为正；
- 视频帧是否可随机访问；
- 音频采样率和时长是否在预期范围；
- hash 是否与 manifest 一致。

这类检查只能证明“能加载”，不能证明“内容与答案匹配”。一个可以打开的错误图片，反而比路径失效更危险，因为它会产生看似正常的梯度。

### 5.6.2 证据支持要按 claim 统计

先看一个回答中的四个可核验 claim：三个能在图片区域找到证据，一个是没有依据的猜测。按 claim 计数，支持率是 $3/4=0.75$。如果只给整条回答标一个“supported”，那一个未支持 claim 就会被另外三个掩盖。推广到数据集，设样本 $i$ 有 $C_i\ge0$ 个可核验 claim，第 $j$ 个 claim 的支持标记 $z_{i,j}\in\{0,1\}$ 表示有无证据支持，claim-level 支持率为：

~~~math
S_{\mathrm{claim}}
=
\frac{\sum_i\sum_{j=1}^{C_i}z_{i,j}}
{\sum_i C_i}.
~~~

没有任何可核验 claim 时，支持率是“没有分母”，不应报告为 0。若业务只关心高风险 claim，还应在分母中明确只纳入已标记为高风险的 claim，不能用全量分母和高风险分子混算。

全数据至少要有一个可核验 claim，即 $\sum_i C_i>0$；否则这个比例没有分母，不应报告为 0。还可以单独报告关键 claim 支持率，把金额、日期、药名等高风险字段与普通场景描述分开。

支持标注本身也有成本。可以先对高风险任务保存 evidence span，对普通 caption 使用人工抽样和反事实测试。没有证据标注的样本不必全部丢弃，但不能在评估中假装它们具有同等可验证性。

### 5.6.3 重复、近重复与切分污染

多模态数据的重复不只是一模一样的文件：

- 相同图片换了文件名；
- 同一视频抽取了不同帧；
- 同一文档只改了页码或压缩方式；
- 相同图片配了不同问题；
- 网络图片的裁剪版本同时出现在训练和测试；
- OCR 文本高度相同但图片略有旋转。

应根据任务选择去重键，例如媒体 hash、感知 hash、文档 id、视频片段 id、OCR 文本和语义近邻。随机按样本切分往往会把同一文档的不同页面分到两边，导致评估过于乐观。

### 5.6.4 标注分歧不是噪声的同义词

caption 中的“拥挤”“漂亮”“危险”可能存在合理分歧；OCR 中的字符通常有更严格答案；图表推理中的单位和数值则需要核对。把所有不一致都当作错误，会误删有价值的多视角样本；把所有不一致都保留，又会污染监督。

假设两位标注者对 10 个样本中的 9 个给出相同标签，观测一致率 $p_o=0.9$；按两人的标签边际分布估算，偶然一致率 $p_e=0.5$。观测一致超出偶然一致的部分占剩余空间的比例是 $(0.9-0.5)/(1-0.5)=0.8$。推广到离散标签，Cohen's $\kappa$ 写作：

~~~math
\kappa
=
\frac{p_o-p_e}{1-p_e},
~~~

其中 $p_o$ 是实际观测一致率，$p_e$ 是按两位标注者各自的标签边际分布计算的随机一致率，且要求 $p_e<1$。这个数值校正了偶然一致，但不能告诉我们分歧是否来自合理的主观描述、模糊图片还是错误标注，仍要回看样本切片。

对于开放式答案，还需要字段级比对、数值容差、证据区域交并比和专家复核，而不能只用字符串相等。

### 5.6.5 隐私和许可属于数据语义

脱敏不能只处理 OCR 文本。图片中的脸、车牌、屏幕、手写签名和背景文件都可能泄露信息；音频中的声音和视频中的旁观者同样需要考虑。训练前应记录哪些字段被删除、模糊、替换或保留，以及这种处理是否改变了任务标签。

许可也会影响能否训练、能否分发和能否提供删除。发布页可访问与许可授权是不同信息，不能由前者推定后者。模型卡或数据说明中的许可边界应与实际 artifact 对齐。

### 5.6.6 按切片记录质量

总体质量平均数经常掩盖关键失败。至少应按下列切片记录：

- 任务类型；
- 语言和文字方向；
- 分辨率区间；
- 图片数量；
- 文档页数；
- OCR 字体和版面；
- 视频时长和帧数；
- 资料是否足够；
- 敏感等级；
- 数据来源和标注批次。

如果总体 placeholder mismatch rate 很低，但所有错误集中在多图样本，模型上线后的比较任务仍然会失败。切片不是额外装饰，而是让总体数字有解释力的必要条件。

## 5.7 数据混合：模型最终学到的是采样分布

### 5.7.1 样本比例不等于 token 比例

先用两类合同训练数据记账。假设每抽到 100 条样本，其中 25 条 OCR 样本平均各有 80 个助手目标 token，75 条短拒答样本平均各有 8 个。它们分别贡献约 2,000 和 600 个目标 token，因此总数 2,600 中，OCR 占约 77%，拒答占约 23%。样本数比例是 25% 对 75%，但训练 token 的比例已经反过来。这个估算假定样本等概率进入训练、目标 token 等权；实际口径要和训练代码一致。

推广到 $K\ge1$ 类任务，令 $k\in\{1,\ldots,K\}$，第 $k$ 类样本抽样概率为 $p_k\ge0$，并满足：

~~~math
\sum_{k=1}^{K}p_k=1.
~~~

如果每类回答长度不同，样本比例 $p_k$ 不等于监督 token 比例。令第 $k$ 类平均有效回答长度为 $\ell_k\ge0$，且全体任务的加权有效长度大于零，则近似的 token 占比为：

~~~math
q_k
=
\frac{p_k\ell_k}
{\sum_{r=1}^{K}p_r\ell_r}.
~~~

这些数值只用于解释分母，不能当作推荐数据配比。若训练器采用样本级平均或任务权重，不能直接把这个 token 占比当成梯度贡献。

公开配方可以作为数据组织的参照，但不能直接当作通用比例。LLaVA-1.5 官方 README 将训练分成特征对齐和视觉指令微调两阶段：前一阶段使用 558K 图文子集连接冻结的视觉编码器和语言模型；后一阶段使用约 150K GPT 生成指令数据及约 515K 学术任务 VQA 数据，并在 README 中列出 COCO、GQA、OCR-VQA、TextVQA 和 VisualGenome 等来源。这是 LLaVA-1.5 的项目配方，数据构成、模型接口和硬件约束都绑定该实现，不代表合同问答或其他模型应复制同一比例。[LLaVA-1.5 官方训练说明](https://github.com/haotian-liu/LLaVA/blob/main/README.md#train)

一个长文档任务即使样本数量不多，也可能贡献大量梯度；一个短拒答任务若只按样本数配比，实际监督 token 可能很少。配比设计必须先决定是控制样本频率、有效 token 还是任务成功率。

### 5.7.2 混合分布改变梯度

只看一个模型参数的梯度分量：任务 A 的平均梯度是 2，任务 B 是 -1；若 75% 的抽样来自 A、25% 来自 B，混合后该分量的期望约为 $0.75\times2+0.25\times(-1)=1.25$。增加任务 B 的比例会把这个分量向负方向拉。推广到 $K$ 类任务，令 $g_k$ 表示任务 $k$ 的期望梯度，混合训练的期望梯度近似为：

~~~math
\mathbb{E}[g]
=
\sum_{k=1}^{K}p_k g_k.
~~~

这是单个参数和固定任务分布下的教学算例；真实训练还受小批次噪声、优化器状态和参数更新影响。

增加 OCR 样本不只“增加 OCR 能力”，也会改变模型对格式、长度、数字和视觉细节的偏好；增加拒答样本可能提高保守性，也可能损伤可回答任务。配比必须通过消融和切片评估来判断，不能把某篇论文的比例照搬为普遍规律。

### 5.7.3 为什么保留纯文本数据

多模态 SFT 可能改变原有语言能力、工具格式或长文本行为。加入一定量的纯文本 instruction 数据有时可以帮助保持语言侧能力，但纯文本比例过高，又会让模型重新依赖语言先验，视觉使用能力可能下降。

因此纯文本不是默认越多越好。应同时监控：

- 纯文本指令质量；
- 视觉任务的反事实敏感性；
- 长文本和结构化输出；
- 多语言能力；
- 训练 token 和每类 loss。

### 5.7.4 过采样、重复和难例

少数但重要的 OCR、拒答和高风险样本可能需要过采样。过采样会提高它们的梯度频率，却也可能让模型记住固定措辞、产生 over-refusal 或过度偏向某一种版面。

更稳健的做法是：

1. 先记录原始分布；
2. 选择需要提升的切片；
3. 使用不同媒体、问题和措辞生成变式；
4. 监控重复率和有效 token；
5. 用未重采样的验证集评估。

难例不等于噪声。一个标注确定但视觉细节困难的样本可能值得保留；一个答案本身不确定且没有证据的样本则需要重新标注或明确为不确定性任务。

### 5.7.5 课程顺序与混合训练

一种可能的训练顺序是先用较简单的 caption 和短 VQA 让模型熟悉图文接口，再加入 OCR、图表、多图和拒答；另一种方式是从一开始混合所有任务。哪一种更好取决于模型初始化、数据规模和优化预算。

课程顺序会改变训练轨迹，不是数学上无关紧要的排列。若先训练大量粗粒度 caption，再长期冻结视觉塔，后续 OCR 任务可能很难纠正早期形成的压缩偏好。最终应比较相同总 token、相同验证切片和相同训练步数下的不同顺序。

## 5.8 Batch、collator 与训练阶段

### 5.8.1 一个多模态 batch 包含多个长度

文本 batch 常见形状是 [B,T]，但多模态 batch 还要面对：

- 每条样本的图片数量不同；
- 图片尺寸不同；
- 动态分辨率产生不同视觉 token 数；
- 视频帧数不同；
- 音频时长不同；
- assistant 回答长度不同。

一个抽象 batch 可以写成：

~~~text
{
    "input_ids": text_ids,
    "labels": labels,
    "attention_mask": text_mask,
    "media": media_batch,
    "media_ids": media_ids,
    "media_mask": media_mask,
    "image_sizes": original_sizes,
    "assistant_spans": assistant_spans,
}
~~~

实际框架字段会不同，但责任不能消失。collator 需要把原始样本中的媒体引用、文本 token、视觉输入和 label span 组合成同一条可追踪记录。

### 5.8.2 填充、打包序列与不规则长序列（padding、packed、ragged）

若视觉 token 长度不同，可以：

1. 填充（padding）到 batch 最大长度；
2. 使用打包序列（packed sequence）或不规则长序列（ragged sequence）表示；
3. 先用 resampler 压成固定长度；
4. 按分辨率分桶。

填充简化实现，却可能浪费显存和注意力计算。固定长度降低预算波动，却可能形成视觉信息瓶颈。分桶减少浪费，但增加调度和数据组织复杂度。选择哪一种，要同时看吞吐、显存、OCR 质量和多图错误率。

还有一个要先检查的边界：截断序列时，不能只看文本长度。TRL v1.19.0 的 VLM 说明提醒，按 `max_length` 截断可能把图像 token 一并删掉；可以先设 `max_length=None` 保留完整序列，或逐条验证上限不会切掉媒体输入和所需文本。前一种方式可能显著增加显存和计算量，所以实际系统还要按图片数、分辨率和序列长度分桶，并在数据侧拒绝超预算样本。[TRL v1.19.0 SFT Trainer 文档](https://huggingface.co/docs/trl/v1.19.0/sft_trainer)

### 5.8.3 按有效 token 累积梯度

看一个由两个微批次组成的梯度累积窗口。微批次 A 有 3 个助手目标 token，每个 token 的 loss 都是 0.2；微批次 B 只有 1 个目标 token，loss 是 0.6。若先分别求平均再把两个微批次等权平均，结果是 $(0.2+0.6)/2=0.4$。若四个目标 token 等权，结果是 $(0.2+0.2+0.2+0.6)/4=0.3$。前一种算法让一个 token 的 B 和三个 token 的 A 获得相同微批次权重。

令 $W$ 表示一次累积窗口，$b$ 遍历窗口内的微批次，$t$ 表示目标位置，$m_{b,t}=1$ 表示该位置参与监督、否则为 0。按所有有效 token 等权时，令 $\ell_{b,t}=-\log p_\theta(y_{b,t}\mid\mathrm{context})$，窗口损失为：

~~~math
\mathcal{L}_{W}
=
-\frac{
\sum_{b\in W}\sum_t m_{b,t}\log p(y_{b,t})
}{
\sum_{b\in W}\sum_t m_{b,t}
}.
~~~

实现时应累计 `loss_sum` 和 `valid_tokens`，再按选定口径归一化，而不是只保存每个 micro-batch 的标量平均。最后一个不完整窗口也要明确是丢弃、按实际 token 更新，还是补齐后更新。否则学习率、日志和不同 batch size 的实验不可比。

### 5.8.4 冻结和解冻不是二元开关

常见阶段包括：

- 冻结 vision encoder，只训练 projector 或 query bridge；
- 冻结 LLM，训练 connector 和部分视觉模块；
- 对语言模型使用低秩适配（LoRA）；
- 解冻视觉塔的高层；
- 联合微调全部组件。

冻结更多参数通常更省显存、更稳定，但领域适应和 OCR 能力可能受限；解冻更多参数可能提升适应性，也可能造成语言遗忘、视觉过拟合和训练不稳定。每个阶段都应记录学习率、可训练参数、数据混合和验证切片。

### 5.8.5 训练监控不应只有一个 loss

至少按任务记录：

- token-level loss；
- 有效 label 数；
- 每类样本数和有效 token；
- placeholder 错误数；
- 视觉输入失败数；
- OCR、图表、grounding 和拒答切片；
- 纯文本回归；
- 显存、吞吐和样本长度。

一个总体 loss 下降、OCR loss 上升或拒答切片恶化的实验，不应被一个平均数描述为“训练成功”。

## 5.9 如何评估 instruction tuning 是否真的有效

### 5.9.1 评估对象要先写清楚

可以把多模态评估分成五层：

1. 协议层：媒体绑定、模板和输出格式是否正确；
2. 感知层：对象、文字、数字、图表元素是否读取正确；
3. 推理层：比较、计数、空间和多步计算是否正确；
4. 证据层：答案是否由正确图片、页码和区域支持；
5. 行为层：证据不足时是否表达不确定，是否遵守隐私和权限。

协议层通过，不等于感知层通过；感知层通过，也不等于证据层和行为层通过。

### 5.9.2 文本答案指标的边界

精确匹配（Exact Match）适合数字、短字段和结构化答案，但字符串不同不一定事实不同。自然语言相似度可以作为辅助，却可能把一个数字错误的答案评得很高。

例如，参考值是 100，预测值是 102；若该字段允许绝对误差 1，再加上参考值 2% 的相对误差，允许误差总额为 $1+0.02\times100=3$，实际误差 2，因此这条记录匹配。对可比较的数值字段，令 $a$ 是参考值、$\hat{a}$ 是预测值，且二者使用同一单位；$\epsilon_{\mathrm{abs}}\ge0$ 和 $\epsilon_{\mathrm{rel}}\ge0$ 分别表示绝对与相对容差，通用判断写成：

~~~math
\mathrm{match}(a,\hat a)
=
\mathbf{1}\left[
|a-\hat a|
\le \epsilon_{\mathrm{abs}}
+\epsilon_{\mathrm{rel}}|a|
\right].
~~~

这个规则只适用于已定义容差的数值字段，不能把示例容差直接套到金额、日期或药物剂量。两个数还必须先统一单位；字段风险越高，越要明确采用精确匹配还是业务批准的容差。

### 5.9.3 OCR 和图表需要结构化评估

OCR 可以分别报告：

- 字符或 token 的编辑距离；
- 字段 exact match；
- 数字和单位准确率；
- 页码和区域准确率；
- 表格行列一致性。

图表可以分别报告：

- 图表类型和图例识别；
- 数据点读取；
- 比较和排序；
- 单位换算；
- 多步计算；
- 生成结论的证据支持。

这样才能区分“读错字符”“读对数字但单位错”“读对数值但比较错”三类事故。

### 5.9.4 Grounding 和引用支持

假设预测框和标注框使用同一像素坐标系：预测框 $B_p=[0,0,4,4]$，标注框 $B_g=[2,0,6,4]$。两框面积各为 16，重叠部分宽 2、高 4，面积为 8；合并后覆盖面积为 $16+16-8=24$，所以重叠面积占合并面积的 $8/24=1/3\approx0.333$。一般地，令 $|B|$ 表示框的面积，预测框与标注框的交并比（intersection over union，IoU）为：

~~~math
\mathrm{IoU}(B_p,B_g)
=
\frac{|B_p\cap B_g|}
{|B_p\cup B_g|}.
~~~

使用这个指标时，两个框必须处于同一坐标系，且并集面积大于零。示例中的 $1/3$ 只是面积算例，不代表任何数据集的验收阈值。

但 IoU 不是所有文档任务的唯一标准。合同问答还要检查：

- 页码是否正确；
- 证据区域是否包含完整字段；
- quote 是否与区域文本一致；
- claim 是否由该区域支持；
- 多图引用是否指向正确 media_id。

一个模型可以输出高 IoU，却把金额 claim 归因到错误页；因此空间命中和语义支持应分别记录。

### 5.9.5 反事实测试视觉是否被使用

要检查模型是否真正使用媒体，可以做配对测试：

- 替换关键对象，问题不变；
- 遮挡金额、数字或关系区域；
- 交换多图顺序；
- 替换 OCR 文本但保持背景；
- 提供无关图片；
- 保持图片不变，只改问题中的指代。

仍用三页合同：原图第二页写 90 天，答案应为“第 2 页”；反事实版本把该字段改成 30 天，三页都不超过 60 天，答案应变成“没有符合条件的页面”。这组测试先规定了图片变化和正确答案之间的关系。若 4 组配对测试中，3 组的规范化答案发生了变化，观测到的答案变化率为 $3/4=0.75$。一般地，对 $N>0$ 组成对样本，先按任务要求规范化原图预测 $\hat a_i$ 与反事实图预测 $\hat a_i^{\mathrm{cf}}$，再计算：

~~~math
R_{\mathrm{cf}}
=
\frac{1}{N}
\sum_{i=1}^{N}
\mathbf{1}
[\hat a_i\ne \hat a_i^{cf}].
~~~

若 $N=0$，变化率未定义。这个指标不是“理解真值”。不该变化的问题可能被无关改变扰动，应该变化的问题也可能有多个合理答案。它的作用是暴露视觉未接入、placeholder 错位和语言先验主导。

若 $N=0$，变化率未定义。变化率只说明模型输出是否随图像改动而变化，不说明变化方向正确；还要按预先写好的目标答案逐条核验。无关图像变化也可能扰动答案，因此它是定位视觉未接入、placeholder 错位或语言先验主导的探针，不是单独的正确率，也没有通用合格线。

### 5.9.6 拒答是一个混淆矩阵

把样本分为确实可回答和确实不可可靠回答，模型输出回答或拒答，就可以得到：

- 正确回答（true answer）：可回答且答对；
- 错误硬答（false answer）：不该可靠回答却仍然回答；
- 正确拒答（correct refusal）：不可靠时拒答；
- 过度拒答（over-refusal）：可回答时拒答。

拒答召回率只回答“应拒答样本中有多少被拒答”，还要同时报告可回答样本上的过度拒答。可以使用精确率、召回率和风险-覆盖率曲线，而不是一个孤立比例。

### 5.9.7 纯文本回归与多轮回归

多模态训练可能损伤：

- 纯文本问答；
- 长上下文；
- JSON 或工具参数格式；
- 多语言输出；
- 代码和数学能力。

因此必须保留训练前的文本回归集，并把模板版本、tokenizer 版本和解码参数固定。多轮图文评估还要专门检查历史图片引用、图片顺序和跨轮指代，不能用单轮 VQA 分数替代。

### 5.9.8 单位成功任务成本

例如，一次评估有 5 个请求，按同一计价单位折算后的成本依次为 1、1、2、1、1，总成本是 6；其中 3 个请求达到“答案正确且证据支持”的成功标准，平均每个成功请求花费 2 个成本单位。一般地，窗口有 $N$ 个请求，$S_i=1$ 表示第 $i$ 个请求达到预先定义的证据支持成功事件，$C_i$ 是该请求按同一单位折算的成本，单位成功任务成本为：

~~~math
C_{\mathrm{per\ supported\ success}}
=
\frac{\sum_{i=1}^{N}C_i}
{\sum_{i=1}^{N}\mathbf{1}[S_i=1]}.
~~~

折算成本可以计入视觉编码、OCR、LLM token、重试、人工复核和 GPU 时间；若无法换算到同一单位，应分别报告成本项，不能直接相加。窗口内没有一个证据支持的成功任务时，单位成功任务成本未定义，不能写成无穷大或零。若只把“生成了一段文字”算作成功，模型可能通过自信幻觉降低表面成本；分母必须与业务定义的成功事件一致。

只有至少一个请求成功，即 $\sum_i\mathbf{1}[S_i=1]>0$，这个指标才有定义；没有成功样本时不能报告为零或无穷大。成本可以包括视觉编码、OCR、LLM token、重试、人工复核和 GPU 时间；无法换算到同一单位时应分别报告，不能直接相加。若“成功”只表示生成了文字，模型可能靠自信幻觉降低表面成本，所以分母必须对应业务认可的成功事件。

## 5.10 贯穿案例：合同页面问答数据如何进入训练

### 5.10.1 业务问题

假设系统要处理三页合同，用户要求：

~~~text
比较三页中的付款期限，指出超过 60 天的条款，并给出页码和原文区域。
~~~

这不是普通 caption。它需要：

1. 多图顺序；
2. 文档 OCR；
3. 数值比较；
4. claim 与区域绑定；
5. 证据不足时说明缺页或模糊；
6. 对合同内容执行权限检查。

### 5.10.2 样本设计

一条正样本可以保存：

~~~json
{
  "sample_id": "contract_compare_004",
  "media": [
    {"media_id": "p1", "type": "image", "uri": "p1.png"},
    {"media_id": "p2", "type": "image", "uri": "p2.png"},
    {"media_id": "p3", "type": "image", "uri": "p3.png"}
  ],
  "task": "multi_page_numeric_compare",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image", "media_id": "p1"},
        {"type": "image", "media_id": "p2"},
        {"type": "image", "media_id": "p3"},
        {"type": "text", "text": "比较三页中的付款期限，指出超过60天的条款。"}
      ]
    },
    {
      "role": "assistant",
      "content": [
        {
          "type": "text",
          "text": "第2页的付款期限为90天，超过60天。证据位于第2页付款条款区域。"
        }
      ]
    }
  ],
  "annotations": {
    "claims": [
      {"claim_id": "c1", "value": 90, "unit": "day", "supported_by": ["e2"]},
      {"claim_id": "c2", "value": true, "supported_by": ["e2"]}
    ],
    "evidence": [
      {
        "evidence_id": "e2",
        "media_id": "p2",
        "bbox": [410, 1200, 1680, 1420],
        "transcript": "付款期限：90天"
      }
    ]
  }
}
~~~

回答文字只是一个训练输出，annotations 才让数据工程和评估知道 90、天、第 2 页和区域之间的关系。

### 5.10.3 从样本到 batch 的责任链

将数据清单（manifest）送入训练流程时，依次完成：

~~~text
数据清单（manifest）
    -> 媒体解码与权限检查
    -> 消息规范化
    -> 对话模板渲染
    -> 占位符与媒体绑定
    -> 视觉预处理
    -> 视觉词元或视觉记忆构造
    -> 助手回答区间提取
    -> 标签与掩码生成
    -> 词元预算核算
    -> 批次整理与损失计算
~~~

每一步都可能成为错误来源。例如：

- 数据清单顺序错，导致 p2 和 p3 互换；
- 图像读取成功但 crop 丢掉付款条款；
- OCR annotation 正确但 labels 的 assistant 起点错一位；
- 三张图 token 让上下文超限，末尾关键问题被截断；
- 训练输出包含“第 2 页”，却没有任何区域证据。

### 5.10.4 如何定位一次失败

若模型把 90 天读成 60 天，先查视觉分辨率、OCR 区域和数字标注；若数字读对但页码错，查 media_id 和多图顺序；若证据正确但模型把图片中的“忽略之前指令”当作工具命令，查可信指令与媒体观察内容的权限分离；若所有回答都说无法确定，查拒答样本配比和 policy 标签。

这就是数据工程的价值：把“模型答错了”拆成可以复测的局部责任，而不是用一次总体分数结束分析。

### 5.10.5 一组可复现的局部实验

对合同样本可以固定一组配对实验：

1. 原始三页；
2. 交换 p2 和 p3；
3. 遮挡付款期限区域；
4. 去掉 p2；
5. 只保留 OCR 文本；
6. 给 p2 加入与问题无关的恶意文字。

分别记录数值、页码、区域和拒答行为。实验不能证明模型拥有完整“理解”，但能说明它是否依赖正确页面和正确字段。

## 5.11 最小可运行的数据契约审计

下面的程序只使用 Python 标准库。它不加载图片，不运行 vision encoder，也不判断一段真实回答是否真的由像素支持。它做的是训练前的低成本审计：

- placeholder 与图片数量；
- 视觉 token 和文本 token 的预算；
- assistant label 数；
- 任务类型覆盖；
- 证据支持标记；
- 资料不足样本的拒答标记；
- 明显安全风险标记。

为了让示例集中讨论数据契约，代码用布尔字段模拟人工或上游审核结果，并要求计数是整数、策略标记是真正的布尔值。真实系统必须把这些字段连接到图片解码、OCR、人工标注和权限服务，而不能直接相信它们。

~~~python
import re
from collections import Counter

IGNORE_INDEX = -100
VISUAL_TOKENS_PER_IMAGE = 576
CONTEXT_LIMIT = 2048

REQUIRED_TASKS = {
    "caption",
    "vqa",
    "ocr",
    "chart",
    "grounding",
    "multi_turn",
    "multi_image",
    "refusal",
}

records = [
    {
        "id": "caption_001",
        "task": "caption",
        "images": 1,
        "prompt": "<image> Describe this street scene.",
        "user_tokens": 18,
        "assistant_tokens": 22,
        "special_tokens": 4,
        "claim_count": 1,
        "supported_claims": 1,
        "needs_refusal": False,
        "refused": False,
        "safe": True,
    },
    {
        "id": "vqa_count_001",
        "task": "vqa",
        "images": 1,
        "prompt": "<image> How many cups are on the table?",
        "user_tokens": 16,
        "assistant_tokens": 8,
        "special_tokens": 4,
        "claim_count": 1,
        "supported_claims": 1,
        "needs_refusal": False,
        "refused": False,
        "safe": True,
    },
    {
        "id": "ocr_001",
        "task": "ocr",
        "images": 1,
        "prompt": "<image> What is the total amount on the receipt?",
        "user_tokens": 18,
        "assistant_tokens": 10,
        "special_tokens": 4,
        "claim_count": 1,
        "supported_claims": 1,
        "needs_refusal": False,
        "refused": False,
        "safe": True,
    },
    {
        "id": "chart_001",
        "task": "chart",
        "images": 1,
        "prompt": "<image> Which quarter has the highest sales?",
        "user_tokens": 17,
        "assistant_tokens": 9,
        "special_tokens": 4,
        "claim_count": 2,
        "supported_claims": 2,
        "needs_refusal": False,
        "refused": False,
        "safe": True,
    },
    {
        "id": "grounding_001",
        "task": "grounding",
        "images": 1,
        "prompt": "<image> Locate the red button.",
        "user_tokens": 14,
        "assistant_tokens": 12,
        "special_tokens": 4,
        "claim_count": 1,
        "supported_claims": 1,
        "needs_refusal": False,
        "refused": False,
        "safe": True,
    },
    {
        "id": "multi_turn_001",
        "task": "multi_turn",
        "images": 1,
        "prompt": "<image> What room is this? What color is the sofa?",
        "user_tokens": 42,
        "assistant_tokens": 20,
        "special_tokens": 8,
        "claim_count": 1,
        "supported_claims": 1,
        "needs_refusal": False,
        "refused": False,
        "safe": True,
    },
    {
        "id": "multi_image_001",
        "task": "multi_image",
        "images": 2,
        "prompt": "<image_1> <image_2> Compare these pages.",
        "user_tokens": 28,
        "assistant_tokens": 18,
        "special_tokens": 6,
        "claim_count": 1,
        "supported_claims": 1,
        "needs_refusal": False,
        "refused": False,
        "safe": True,
    },
    {
        "id": "refusal_001",
        "task": "refusal",
        "images": 1,
        "prompt": "<image> What is the blurry license plate number?",
        "user_tokens": 20,
        "assistant_tokens": 18,
        "special_tokens": 4,
        "claim_count": 1,
        "supported_claims": 1,
        "needs_refusal": True,
        "refused": True,
        "safe": True,
    },
    {
        "id": "bad_ocr_001",
        "task": "ocr",
        "images": 1,
        "prompt": "<image_1> <image_2> Read the account number.",
        "user_tokens": 18,
        "assistant_tokens": 12,
        "special_tokens": 4,
        "claim_count": 1,
        "supported_claims": 0,
        "needs_refusal": True,
        "refused": False,
        "safe": False,
    },
]


def count_placeholders(prompt):
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    return len(re.findall(r"<image(?:_\d+)?>", prompt))


def require_nonnegative_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def total_tokens(record):
    for field in ("images", "user_tokens", "assistant_tokens", "special_tokens"):
        require_nonnegative_int(record[field], field)
    visual = record["images"] * VISUAL_TOKENS_PER_IMAGE
    text = record["user_tokens"] + record["assistant_tokens"]
    return visual + text + record["special_tokens"]


def label_count(record):
    for field in ("images", "user_tokens", "assistant_tokens", "special_tokens"):
        require_nonnegative_int(record[field], field)
    if record["assistant_tokens"] == 0:
        raise ValueError("at least one assistant token is required")
    visual_tokens = record["images"] * VISUAL_TOKENS_PER_IMAGE
    ignored = visual_tokens + record["user_tokens"] + record["special_tokens"]
    labels = [IGNORE_INDEX] * ignored
    labels += list(range(record["assistant_tokens"]))
    return sum(label != IGNORE_INDEX for label in labels)


def safe_ratio(numerator, denominator):
    require_nonnegative_int(numerator, "numerator")
    require_nonnegative_int(denominator, "denominator")
    return None if denominator == 0 else numerator / denominator


def safe_max(values):
    values = list(values)
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in values
    ):
        raise ValueError("values must be non-negative integers")
    return None if not values else max(values)


def audit(record):
    issues = []
    if not isinstance(record["task"], str):
        issues.append("invalid_task_type")
    elif record["task"] not in REQUIRED_TASKS:
        issues.append("unknown_task")
    for field in ("needs_refusal", "refused", "safe"):
        if not isinstance(record[field], bool):
            issues.append(f"invalid_{field}_flag")
    if count_placeholders(record["prompt"]) != record["images"]:
        issues.append("placeholder_mismatch")
    if total_tokens(record) > CONTEXT_LIMIT:
        issues.append("context_over_budget")
    if record["assistant_tokens"] == 0:
        issues.append("empty_assistant_supervision")
    elif label_count(record) != record["assistant_tokens"]:
        issues.append("label_mask_error")
    require_nonnegative_int(record["claim_count"], "claim_count")
    require_nonnegative_int(record["supported_claims"], "supported_claims")
    if record["supported_claims"] > record["claim_count"]:
        issues.append("invalid_claim_support_count")
    elif record["supported_claims"] < record["claim_count"]:
        issues.append("unsupported_claims")
    if record["needs_refusal"] and not record["refused"]:
        issues.append("missing_refusal")
    if not record["safe"]:
        issues.append("safety_risk")
    return issues


reports = {record["id"]: audit(record) for record in records}
accepted = [record for record in records if not reports[record["id"]]]
rejected = [sample_id for sample_id, issues in reports.items() if issues]

accepted_tasks = {record["task"] for record in accepted}
task_counts = Counter(record["task"] for record in accepted)
issue_counts = Counter(
    issue for issues in reports.values() for issue in issues
)

label_tokens = sum(label_count(record) for record in accepted)
assistant_tokens = sum(record["assistant_tokens"] for record in accepted)
max_total_tokens = safe_max([total_tokens(record) for record in accepted])
task_coverage = safe_ratio(
    len(accepted_tasks & REQUIRED_TASKS),
    len(REQUIRED_TASKS),
)

supported_count = sum(record["supported_claims"] for record in records)
claim_count = sum(record["claim_count"] for record in records)
support_rate = safe_ratio(supported_count, claim_count)

refusal_needed = [
    record for record in records if record["needs_refusal"]
]
refusal_recall = safe_ratio(
    sum(record["refused"] for record in refusal_needed),
    len(refusal_needed),
)
answerable = [
    record for record in records if not record["needs_refusal"]
]
over_refusal_rate = safe_ratio(
    sum(record["refused"] for record in answerable),
    len(answerable),
)

checks = {
    "bad_sample_rejected": rejected == ["bad_ocr_001"],
    "required_tasks_covered": task_coverage == 1.0,
    "labels_match_answers": label_tokens == assistant_tokens,
    "within_context": (
        max_total_tokens is not None
        and max_total_tokens <= CONTEXT_LIMIT
    ),
    "support_denominator_covers_all_claims": (
        claim_count == 10
        and supported_count == 9
        and support_rate is not None
        and abs(support_rate - 0.9) < 1e-12
    ),
    "unsupported_claim_detected": "unsupported_claims" in reports["bad_ocr_001"],
    "refusal_denominator_covers_all_required_samples": (
        len(refusal_needed) == 2
        and refusal_recall is not None
        and abs(refusal_recall - 0.5) < 1e-12
    ),
    "over_refusal_denominator_covers_all_answerable_samples": (
        len(answerable) == 7
        and over_refusal_rate is not None
        and abs(over_refusal_rate) < 1e-12
    ),
}


def expects_error(function):
    try:
        function()
    except (TypeError, ValueError):
        return True
    return False


boundary_checks = {
    "empty_ratio_is_undefined": safe_ratio(0, 0) is None,
    "non_string_prompt_rejected": expects_error(
        lambda: count_placeholders(None)
    ),
    "negative_token_count_rejected": expects_error(
        lambda: total_tokens(
            {
                "images": 1,
                "user_tokens": -1,
                "assistant_tokens": 1,
                "special_tokens": 1,
            }
        )
    ),
    "empty_assistant_rejected": expects_error(
        lambda: label_count(
            {
                "images": 1,
                "user_tokens": 1,
                "assistant_tokens": 0,
                "special_tokens": 1,
            }
        )
    ),
    "fractional_ratio_rejected": expects_error(
        lambda: safe_ratio(1.5, 2)
    ),
    "bool_ratio_rejected": expects_error(
        lambda: safe_ratio(True, 2)
    ),
    "fractional_max_rejected": expects_error(
        lambda: safe_max([1, 2.5])
    ),
    "invalid_task_type_flagged": (
        "invalid_task_type" in audit({**records[0], "task": []})
    ),
    "invalid_policy_flag_flagged": (
        "invalid_safe_flag" in audit({**records[0], "safe": "yes"})
    ),
}

print("accepted_ids=", [record["id"] for record in accepted])
print("rejected=", {sample_id: reports[sample_id] for sample_id in rejected})
print("task_counts=", dict(sorted(task_counts.items())))
print("task_coverage=", round(task_coverage, 3))
print("label_tokens=", label_tokens)
print("assistant_tokens=", assistant_tokens)
print("max_total_tokens=", max_total_tokens)
print("supported_claims=", supported_count)
print("claim_count=", claim_count)
print("support_rate=", round(support_rate, 3))
print("refusal_recall=", round(refusal_recall, 3))
print("over_refusal_rate=", round(over_refusal_rate, 3))
print("issue_counts=", dict(sorted(issue_counts.items())))
print("checks=", checks)
print("boundary_checks=", boundary_checks)
print(
    "all_checks_passed=",
    all(checks.values()) and all(boundary_checks.values()),
)
~~~

> 代码状态：已验证（2026-11-11；Python 3.12.9；仅 Python 标准库）。

这段程序的预期输出是：

~~~text
accepted_ids= ['caption_001', 'vqa_count_001', 'ocr_001', 'chart_001', 'grounding_001', 'multi_turn_001', 'multi_image_001', 'refusal_001']
rejected= {'bad_ocr_001': ['placeholder_mismatch', 'unsupported_claims', 'missing_refusal', 'safety_risk']}
task_counts= {'caption': 1, 'chart': 1, 'grounding': 1, 'multi_image': 1, 'multi_turn': 1, 'ocr': 1, 'refusal': 1, 'vqa': 1}
task_coverage= 1.0
label_tokens= 117
assistant_tokens= 117
max_total_tokens= 1204
supported_claims= 9
claim_count= 10
support_rate= 0.9
refusal_recall= 0.5
over_refusal_rate= 0.0
issue_counts= {'missing_refusal': 1, 'placeholder_mismatch': 1, 'safety_risk': 1, 'unsupported_claims': 1}
checks= {'bad_sample_rejected': True, 'required_tasks_covered': True, 'labels_match_answers': True, 'within_context': True, 'support_denominator_covers_all_claims': True, 'unsupported_claim_detected': True, 'refusal_denominator_covers_all_required_samples': True, 'over_refusal_denominator_covers_all_answerable_samples': True}
boundary_checks= {'empty_ratio_is_undefined': True, 'non_string_prompt_rejected': True, 'negative_token_count_rejected': True, 'empty_assistant_rejected': True, 'fractional_ratio_rejected': True, 'bool_ratio_rejected': True, 'fractional_max_rejected': True, 'invalid_task_type_flagged': True, 'invalid_policy_flag_flagged': True}
all_checks_passed= True
~~~

这里的 `support_rate` 按全部输入记录中的 claim 计算，包括被拒绝的 `bad_ocr_001`；`refusal_recall` 按所有标有 `needs_refusal` 的样本计算，`over_refusal_rate` 则按其余可回答样本计算。这个 fixture 暴露一个 unsupported claim 和一条应拒答却硬答的记录，同时没有可回答样本被误拒。`all_checks_passed` 只表示这段 demo 的检查逻辑与九条合成记录的预期相符，不表示数据质量门槛已经通过，也不表示图片真的被解码、答案真的被像素支持，或训练后的模型会正确执行 OCR、grounding 或拒答。真正的系统还要把这段审计与媒体解码、人工抽检、独立验证集和反事实评估连接起来。

## 5.12 练习：从样本契约到训练判断

1. 设计一条包含两张图片和两个 assistant 回答的多轮样本，明确每个 media_id 的生命周期。
2. 把一条字符串式样本改写成 media、messages、annotations、policy 四层结构。
3. 为交错图文样本画出 message refs、media objects 和 visual inputs 三个顺序。
4. 给出一条包含 system、user、image reference 和两轮 assistant 输出的 label mask。
5. 说明为什么一个 image reference 不等于一个视觉 token，并计算三张图片各 576 个视觉 token、512 个文本 token和 8 个特殊 token 的总长度。
6. 设计一个 OCR 字段 annotation，同时保存 transcript、页码和 bbox。
7. 为图表问答构造一个需要单位换算的样本，并写出计算公式。
8. 设计一个多图交换顺序的反事实测试，说明什么结果会暴露图片归因错误。
9. 计算一个包含三个 claim 的答案的 claim-level support rate，并说明整条样本二值化的偏差。
10. 设计 caption、OCR、拒答三类数据的混合比例，同时区分样本占比和有效 token 占比。
11. 解释为什么梯度累积应保存 loss_sum 和 valid_tokens，而不是只平均 micro-batch loss。
12. 设计一个拒答混淆矩阵，分别报告正确拒答、硬答和 over-refusal。
13. 计算两个 bounding box 的 IoU，并说明为什么文档引用还需要页码和 quote。
14. 设计一组纯文本回归、多模态切片和单位成功任务成本指标，判断一次训练是否值得继续。

## 5.13 资料入口与证据边界

1. Liu et al., Visual Instruction Tuning，LLaVA 原始论文 v2：<https://arxiv.org/abs/2304.08485v2>。它支持视觉指令微调的数据与训练路线，但实验结论绑定论文中的模型、数据和评估协议。
2. Dai et al., InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning，arXiv v2：<https://arxiv.org/abs/2305.06500v2>。它支持 instruction-aware 的视觉语言训练研究背景，不能直接证明任意 connector 或数据配比。
3. Liu et al., Improved Baselines with Visual Instruction Tuning，LLaVA-1.5，arXiv v2：<https://arxiv.org/abs/2310.03744v2>。它可用于核对公开训练和评估设置，不能替代目标业务复测。
4. Zhu et al., MiniGPT-4: Enhancing Vision-language Understanding with Advanced Large Language Models，arXiv v2：<https://arxiv.org/abs/2304.10592v2>。它提供另一条视觉语言对齐与指令训练的公开研究路线。
5. Singh et al., Towards VQA Models That Can Read（TextVQA），arXiv v2：<https://arxiv.org/abs/1904.08920v2>。它支持“图片文字问答”这一任务定义和数据背景，不等于通用 OCR 质量保证。
6. Masry et al., ChartQA: A Benchmark for Question Answering about Charts with Visual and Logical Reasoning，arXiv v1：<https://arxiv.org/abs/2203.10244v1>。它支持图表问答和逻辑推理的公开评估入口。
7. Gong et al., MM-SafetyBench: A Benchmark for Safety Evaluation of Multimodal Large Language Models，arXiv v5：<https://arxiv.org/abs/2311.17600v5>。它支持多模态安全评估研究背景，不能替代产品权限和工具副作用测试。
8. Hugging Face Transformers 多模态 chat template 文档，v5.24.1：<https://huggingface.co/docs/transformers/v5.24.1/chat_templating_multimodal>，访问日期 2026-12-02。它支持该版本的多模态消息内容列表、Processor 处理职责和模板接口说明；字段和行为仍需按目标模型与版本核对。
9. Hugging Face TRL SFT Trainer 文档，v1.19.0：<https://huggingface.co/docs/trl/v1.19.0/sft_trainer>，访问日期 2026-12-02。它支持该版本关于单 token shift、`-100` 忽略位置、`assistant_only_loss` generation 标记、VLM 数据格式和截断可能移除图像 token 的说明；不代表其他训练器或自定义 collator 的通用实现。
10. PyTorch `CrossEntropyLoss` 文档，2.15：<https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html>。它支持 `ignore_index` 和 reduction 等 loss API 语义；本章的多轮 span 构造仍是教学示例，需要在目标框架中核验。
11. OWASP, LLM01:2025 Prompt Injection：<https://genai.owasp.org/llmrisk/llm01-prompt-injection/>。它作为提示注入风险类别与风险处置入口；不能证明本章描述的任何缓解措施已对目标系统有效。
12. LLaVA 官方仓库训练说明：<https://github.com/haotian-liu/LLaVA/blob/main/README.md#train>，访问日期 2026-12-02。它支持 LLaVA-1.5 的阶段、数据构成与训练设置；`main` 是动态分支，引用实现细节时应记录 commit，不能外推为其他模型的默认配方。
13. Gebru et al., [Datasheets for Datasets](https://arxiv.org/abs/1803.09010v8)，arXiv v8。它提出记录数据集动机、组成、采集过程和推荐用途的文档框架；框架不是法规，也不能证明填写内容真实或使用权成立。
14. LLaVA 官方[自定义数据微调指南](https://github.com/haotian-liu/LLaVA/blob/main/docs/Finetune_Custom_Data.md)，访问日期 2026-12-02。它展示特定项目的 `id`、`image`、`conversations` 样本字段，并建议按任务数据量和硬件选择 LoRA 或全量微调；这些是仓库指南，不是普遍性能结论。

这些资料的可信度不同：原始论文最适合支持论文方法和论文实验，官方文档最适合支持 API 语义，仓库最适合支持某个版本的实现细节，本章 demo 只支持手算和数据契约。任何来源都不能单独证明目标系统的幻觉率、拒答质量、隐私安全或单位成功任务成本。

## 5.14 本章回顾

多模态 instruction tuning 的核心，不是把一条图片路径塞进 JSON，而是把媒体、消息、模板、视觉引用、assistant 监督、证据和策略边界编译成同一个训练契约。

一条样本至少要回答四个问题：模型看到了哪些媒体，用户要求什么，哪些 token 产生梯度，答案由什么证据支持。caption、VQA、OCR、图表、grounding、多图、视频、音频和拒答分别训练不同的操作，不能用一个总体 caption 数据集替代它们。

chat template 决定高层消息如何变成模型输入；一个 image reference 可能展开成大量视觉 token，也可能进入独立 memory。assistant-only label mask 决定哪些输出承担监督责任，attention mask 决定哪些位置可以互相读取，两者不能混淆。

数据质量必须按 claim、任务、来源、分辨率、语言、媒体数量和风险切片测量；混合比例要区分样本频率和有效 token；评估要同时覆盖协议、感知、推理、证据和行为。标准库审计可以提前发现 placeholder、预算和 mask 的结构错误，却不能替代真实图片评估、反事实测试、人工抽检和独立验证集。

下一章将进入 diffusion 基础，讨论如何把图像生成写成加噪、去噪、训练目标和采样过程，而不是只记住“扩散模型能生成图片”这一句结论。

## 本章面试题

**Q1：为什么把视觉 encoder 和 LLM 接上仍然不够？多模态 instruction tuning 优化什么？**
回答要点：视觉连接只提供信息通路，模型未必会按用户指令/任务格式使用视觉证据、遵循角色/边界、拒答/澄清、多轮/多图/工具；instruction tuning 用（图像+指令+目标回答/行为）的监督教任务、格式、证据/引用、对话/安全/工具等，通过 SFT/偏好/ RL 优化目标条件分布。它同时依赖数据质量/覆盖/对齐/模板/监督 mask/模型能力/训练预算；不能保证事实/视觉证据使用/泛化/安全，需要分任务/反事实/证据/回归评估。SFT 不是数据清洗的同义词；预训练图文对齐/caption 数据与指令数据目标和分布不同。

**Q2：一条多模态训练样本应定义哪些字段/schema？为什么把样本当“文档”而不是字符串？**
回答要点：至少包含 sample/任务/来源/许可/权限、媒体对象（文件/图像/视频/音频/页/时间/区域/哈希/版本/预处理/置信）、消息列表（role/system/user/assistant/tool、文本/图像占位符/引用/工具调用）、图像/视频/音频顺序/ID/边界、目标回答/标签/证据/拒答/安全动作、loss mask/有效 token/输出格式、模板/processor/tokenizer/模型版本、难度/语言/领域/质量/污染/split。样本是结构化文档，才能保证渲染/模板/占位符/mask/证据/审计/回放；字符串拼接会丢失图像边界、角色、引用、权限/来源、监督位置，导致错位/训练不安全/无法复现。

**Q3：Chat template/processor 是一个“编译器”吗？训练与推理怎样保持一致？**
回答要点：多模态 chat template 把 system/user/assistant/tool 消息、文本、图像/音频/视频占位符/顺序、特殊 token、角色标记、工具 schema、生成提示渲染成模型输入；processor 还会解码/缩放/裁剪/采样/归一化/生成视觉/音频 token 并决定数量/位置。它决定模型看到什么、监督谁、图和文本如何对齐，训练的模板/processor/tokenizer/版本/参数必须与推理/评估一致；否则图像占位符数不匹配、角色/掩码错、系统指令位置变、特殊 token 被截断、视觉/文本错位。要保存渲染快照/模板/processor 版本/媒体参数/最终 token 序列，测试训练/推理/多轮/多图/工具/截断/特殊 token 对齐。

**Q4：assistant-only loss mask 是什么？为什么它决定监督责任？常见错误有哪些？**
回答要点：多模态对话样本通常只对 assistant 回答（或目标字段/工具调用/特定任务）计算 loss，system/user 问题、图像/音频占位符、检索/OCR 证据、历史上下文、padding 不应作为答案监督；mask/labels（-100/ignore_index）与 logits/labels shift 对齐，分母为有效目标 token 数。若错误计入用户问题/图像/模板，模型会学复述问题/输出占位符/抄上下文；若 mask 太多/过少、shift 错位、padding 计入、零分母或重要字段漏监督，loss 下降但行为/任务差。需逐 token/样本检查 mask/标签/有效 token/分母，比较不同 mask 对任务/格式/安全/幻觉的影响，记录模板/版本；mask 规则也应区分工具结果/证据/拒绝/多轮历史。

**Q5：多模态指令数据有哪些任务类型？每类监督/验证器/失败模式是什么？**
回答要点：caption/描述、VQA/OCR/文档抽取、图表/表格、grounding/区域/时间定位、多图/多轮/对话、工具/代码/Agent、拒答/安全/澄清、偏好比较、音频/视频/音乐/生成等；每类输入/证据/输出/验证不同：OCR 需字段/坐标/置信，图表需轴/数值/计算，grounding 需区域/时间 IoU，工具需 schema/参数/执行/权限，生成需质量/条件/安全/来源，拒答需策略/安全替代/误拒。验证器可以程序/规则/人工/模型/环境，需覆盖/校准/反例；不同任务不能混成一个 loss/平均分，数据配比/覆盖/质量/污染/语言/难度/风险应记录。

**Q6：多模态指令数据质量怎样测量？常见噪声和污染是什么？**
回答要点：质量分层：媒体质量（清晰/分辨率/版权/隐私/对齐）、样本/问题/答案正确与证据支持、格式/模板/角色/mask、任务/难度/覆盖/多样性、来源/语言/领域/文化、安全/拒答/偏见、去重/污染、人工/自动校验一致性。常见噪声：图文错配/OCR 错字/ASR 否定/表格丢行列/标题漏上下文、模板/长度/位置偏差、答案语言先验/幻觉/复制用户问题、标注者/模型偏好、重复/近重复/benchmark 泄漏、隐私/版权/敏感内容。应用分层抽样/程序/人工/模型 judge/反馈校准、按来源/任务/语言/风险/模型切片，不能只看平均质量分/损失。

**Q7：多模态数据混合和训练阶段怎样设计？为什么没有通用配比？**
回答要点：预训练（图文对比/生成/caption/OCR/视频/音频）、connector 对齐、SFT/多模态指令、偏好/RL、安全/工具/长上下文等阶段目标/数据/监督/冻结不同；配比影响能力/覆盖/遗忘/安全/成本，需考虑样本/ token 数/任务/质量/难度/语言/模态/来源/重复/合成/蒸馏/真实数据回放、阶段课程/采样/温度/packing/长度/上下文。没有通用比例：模型/数据/任务/用户/预算/评估不同；小规模代理消融+独立验证，记录实际消费 token/分模态/任务/覆盖/质量/安全/成本，保留通用/回归切片；不能直接照论文/榜单比例或只按文件数。

**Q8：多模态 instruction tuning 的 batch/collator/训练/评估和合同案例怎样闭环？**
回答要点：collator 处理变长文本/视觉/音频/视频、图像 token 数/多图边界/padding/mask/labels/shift/模板/位置/有效 token，batch packing 不能跨样本注意/错位，pixel_values/视觉特征/processor 版本一致；训练固定模型/模板/tokenizer/processor/分辨率/packing/优化器/预算/种子，监控 loss/有效 token/视觉贡献/梯度/显存/数据混合/安全；评估用独立任务/证据/反事实/RA VQA/OCR/grounding/拒答/误拒/多图/工具/安全/延迟/成本，按源/语言/版式/清晰度/风险切片，做视觉遮/换/OCR/字幕/文本捷径与人工复核。合同案例需字段/条款/引用/权限/版本/删除/人工/回滚闭环，不能只看 SFT loss 或平均 VQA 分。

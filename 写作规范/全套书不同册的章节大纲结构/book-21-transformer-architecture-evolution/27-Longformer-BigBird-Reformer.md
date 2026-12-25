# 第 27 章：Longformer、BigBird、Reformer 等长序列路线 章节大纲

## 本章中心思想

第十九章已经把稀疏 attention 表示成一张连接图，第二十六章说明这些连接怎样映射到计算块。本章再看三篇代表性工作如何决定图上的边：Longformer 用任务指定的位置补足局部窗口，BigBird 把随机边加入局部和全局连接，Reformer 则用当前表示的哈希结果近似挑选相似位置。

## 小节中心思想与知识范围

## 27.1 三种长序列路线分别怎样选择连接

中心思想：长序列 attention 的共同问题是：若每个 query 都与全部 key 计算分数，长度为 $n$ 时就要处理约 $n^2$ 组位置对。稀疏方法减少参与 attention 的候选，但“哪些候选留下来”有多种答案。

## 27.2 Longformer：局部窗口、扩张窗口与任务 global

中心思想：Longformer 的局部窗口让每个位置读取附近 token。窗口宽度固定时，注意力位置对数量随序列长度近似线性增长。扩张窗口在可见位置之间留出间隔，使同样大小的窗口覆盖更远距离；代价是间隔中的 token 不再是这一层的直接邻居。

## 27.3 BigBird：local、random 与 global 的稀疏图

中心思想：BigBird 组合三类边：local 边保留邻近信息，random 边为不同区域增加连接机会，global 位置让指定节点与全序列交互。random 边不是语义检索器，它不读取内容后挑选“最相关”的证据；它提供的是随机图上的连接机会。

## 27.4 Reformer：LSH 候选、排序分块与近似 attention

中心思想：Reformer 的 locality-sensitive hashing（LSH）attention 根据 query/key 表示的随机投影哈希结果筛候选。

## 27.5 Reformer 的可逆 residual 与前馈分块

中心思想：Reformer 的 LSH attention 减少参与 attention 的位置对，但深层网络训练还要处理每一层的中间激活。可逆 residual block 把隐藏状态拆成两部分：attention 更新一半，前馈层更新另一半。

## 27.6 三条路线的机制差别与证据边界

中心思想：下面把三条路线放到同一组问题下对照。假设远处某个位置 $j$ 含有回答问题 $i$ 所需的证据：Longformer 在相关位置被设为 global 时可以建立直接边；BigBird 的随机边可能连到该位置，但不保证每次覆盖；Reformer 要看两个表示的哈希和分块是否产生候选。

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。

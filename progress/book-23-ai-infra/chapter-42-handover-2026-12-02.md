# 第42章交接：Feature Store 与向量索引基础设施

- 日期：2026-12-02
- 状态：第42章正文精修完成；第23册整册工作仍在继续。未开始第24册。
- 修改文件：
  - 正文：`book-23-ai-infra/chapters/42-feature-store-embedding-store与向量索引基础设施.md`
  - 契约：`写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/42-feature-store-embedding-store与向量索引基础设施.md`
  - 研究证据：`research/book-23-ai-infra/book23-feature-store-vector-index-2026-12-02.md`
- 主要变化：补建原先缺失的02a章节契约并按其重写正文；区分 Feature Store、embedding 记录与 ANN 索引；校准事件时间、可用时间、回填和 skew；分步讲解 HNSW、IVF 与 PQ；加入过滤、写入/删除可见性、重嵌入、灰度切换、多租户权限和向量隐私边界。移除固定通用阈值和大型合成审计代码，未承诺本地数据库运行。
- 事实来源：Feast、Faiss、Milvus 官方文档；HNSW 与 PQ 原始研究；SIGMOD 2024 向量数据库 tutorial、D2L 和 PQ 教学材料；EMNLP 2023 embedding inversion 论文。详细支持范围见研究记录。
- 静态验收：将检查正文/契约标题对应、引用链接、代码围栏/尾随空格及补丁格式；未运行测试、程序、PDF 构建或渲染。
- 后续工作：从第43章继续按顺序完成第23册剩余正文、guide、简介、目录和导航；全部完成前不开始第24册。

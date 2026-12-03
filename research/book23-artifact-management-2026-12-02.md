# 第 23 册第 39 章研究记录：跨类型 Artifact 管理

研究日期：2026-12-02。本文记录本章核验的技术资料、从资料得到的判断及其边界；不记录章节进度或编辑历史。

## 核心发现

1. **Artifact 元数据与大对象可以由不同存储层承担。** MLflow 文档将 run 的模型权重、图像、模型/数据文件等通常较大的内容放在 artifact store，并把参数、指标和 tags 等元数据放在 backend store；这是一种具体产品架构，可用于解释对象存储与查询元数据分层，不是所有平台的强制设计。[MLflow Artifact Stores](https://mlflow.org/docs/latest/self-hosting/architecture/artifact-store/)、[MLflow Backend Stores](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/)
2. **Manifest/descriptor 能将内容类型、digest 和大小绑定为引用。** OCI descriptor 使用媒体类型、digest 和原始字节数描述目标内容；digest 可通过独立计算校验内容身份。OCI image manifest 再用 descriptor 引用镜像 config 和 layers，也给出了将其他 artifact 组织为 manifest 的指南。这支持“清单固定对象关系”的教学例子，但 OCI 格式不等同于 AI 平台的通用 manifest 标准。[OCI Content Descriptors](https://github.com/opencontainers/image-spec/blob/main/descriptor.md)、[OCI Image Manifest](https://github.com/opencontainers/image-spec/blob/main/manifest.md)
3. **校验和的实现语义依存储方式。** Amazon S3 文档说明上传时可由客户端提供或 SDK 计算 checksum，再由 S3 验证；multipart 上传可采用 full-object 或 composite checksum。ETag 是否为对象数据的 MD5 取决于上传方式和加密方式，multipart 对象的 ETag 不是整个对象的 MD5。因此正文提醒不要把通用 ETag 等同于内容摘要，也不把 S3 行为泛化为其他对象存储。[Amazon S3 object integrity](https://docs.aws.amazon.com/AmazonS3/latest/userguide/checking-object-integrity-upload.html)
4. **训练状态 checkpoint 的可恢复性属于框架和状态契约。** PyTorch Distributed Checkpoint 文档说明其 API 面向分布式状态保存/加载，并可在受支持的场景下把状态加载到不同布局；这与仅保存供评估或推理使用的模型权重不是同一消费契约。本章只标注 artifact 类型与元数据边界，将状态捕获、rank 协作、reshard 和恢复验证留给第10章。[PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html)
5. **血缘对象应与运行活动关联。** OpenLineage 对 Job、Run、Dataset 等实体及其事件进行建模，适合作为运行活动和数据输入/输出关系的参考；正文只提炼输入、执行活动、输出之间的依赖图，不要求内部平台照搬其事件 schema。[OpenLineage Object Model](https://openlineage.io/docs/spec/object-model/)

## 适用边界

- MLflow、OCI、S3、PyTorch DCP 和 OpenLineage 是用来支撑稳定概念的实例或规范入口；其字段、接口及行为随版本/后端变化，正文不声称它们构成通用 artifact 协议。
- digest 确认取回字节与已固定内容标识匹配；要证明谁生产、由谁批准、能否使用，还需来源认证、签名/信任根、授权记录和策略判断。
- 一个正确 manifest 只能证明声明的引用关系明确；引用对象仍可能不可获取、已被策略删除、无权限读取或与消费者运行环境不兼容。
- 血缘有助于定位依赖和潜在删除影响，但不能自行处理隐私、合同、法规、对象锁、缓存副本或外部系统引用。
- 通用 artifact 元数据不能替代各章节的类型语义：数据版本质量见第37章，模型组件/修订见第38章，训练恢复见第10章，run 记录见第40章，评估报告生成见第41章，服务回滚见第34章。

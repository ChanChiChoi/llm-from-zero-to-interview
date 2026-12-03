# 第 23 册第 33 章：推理平台保护策略研究

## 检索范围

- 日期：2026-12-02。
- 主题：LLM 服务限流与准入、token bucket、本地/全局配额、熔断与并发隔离、deadline/cancellation、安全重试、业务降级及 load shedding。
- 资料类型：Google SRE、AWS Builders Library、gRPC、Envoy、Resilience4j 官方文档。
- 检索词：overload retry budget cascading failures per-customer limit；timeouts retries backoff jitter idempotency；Envoy circuit breaker rate limit token bucket；gRPC retry commit point retry throttle deadline propagation；Resilience4j circuit breaker sliding window half-open。
- 这些资料支持稳定机制和实现边界；没有本地模型压测或生产事故数据，不能推出某个业务的重试次数、阈值或质量取舍。

## 发现与证据边界

### 限流、准入与资源隔离

- Envoy 1.40 文档展示 token bucket 的容量、补充速率和请求消费，并说明本地限流通常按 Envoy 进程工作；进程本地额度不能自动等同于全局租户配额。Envoy 全局 rate limit filter 会按 route/virtual host 组合 descriptor 并调用 rate limit service，over limit 可返回 429；rate limit service 出错时 fail-open/closed 行为由配置决定。来源：[Envoy local rate limit v1.40](https://www.envoyproxy.io/docs/envoy/v1.40.0/configuration/http/http_filters/local_rate_limit_filter)、[Envoy rate limit v1.40](https://www.envoyproxy.io/docs/envoy/v1.40.0/configuration/http/http_filters/rate_limit_filter)。
- Envoy 本地桶也可按集群成员分享一定额度，但存在成员数变化、每成员突发和桶耗尽行为；本地限流语义应按部署方式验证。来源：[Envoy local rate limit v1.40](https://www.envoyproxy.io/docs/envoy/v1.40.0/configuration/http/http_filters/local_rate_limit_filter)。
- 代理限流只回答某个限额是否允许请求通过；根据运行时队列、请求并发或 KV 水位做的即时准入是另一个决策。并发隔离（bulkhead）也不同于故障健康熔断。Resilience4j 文档明确说明 breaker 滑动窗口统计调用结果，不限制实际并发调用；并发需独立的 bulkhead。来源：[Resilience4j CircuitBreaker](https://resilience4j.readme.io/docs/circuitbreaker)。

### 熔断和代理资源保护

- Resilience4j 的典型 breaker 是 CLOSED、OPEN、HALF_OPEN 状态机，支持按调用数或时间的滑动窗口、最小样本量、失败/慢调用率、open 等待期及有限 half-open 探测。参数行为属于该库实现，不能外推为所有代理的相同状态机，也不构成通用阈值。来源：[Resilience4j CircuitBreaker](https://resilience4j.readme.io/docs/circuitbreaker)。
- Envoy 1.40 所称 circuit breaking 可对 upstream connection、pending request、active request、active retry 和连接池设置资源上限；它主要表现为达到上限时 overflow，不必然对应上述健康状态机。Envoy 说明 retry budget 是控制重试并发的优选项之一。来源：[Envoy circuit breaking v1.40](https://www.envoyproxy.io/docs/envoy/v1.40.0/intro/arch_overview/upstream/circuit_breaking)。
- Envoy overload manager 可按代理自身资源压力执行拒绝新请求、减少 timeout 或关闭/排空部分连接；它是代理实现的 load shedding 示例，不直接定义模型服务的业务降级规则。来源：[Envoy overload manager](https://www.envoyproxy.io/docs/envoy/latest/configuration/operations/overload_manager/overload_manager)。

### 重试、幂等和 deadline

- Google SRE 记录了重试放大过载的因果机制，建议随机化指数退避、单请求次数上限、客户端/服务级 retry budget、明确区分可重试和不可重试错误，并避免多层同时重试。文中示例值是 Google 特定经验，不是通用配置。来源：[Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/)、[Handling Overload](https://sre.google/sre-book/handling-overload/)。
- AWS Builders Library 指出超时或失败不证明远端副作用没有发生；非幂等操作需要幂等设计/令牌才能安全重试。退避与 jitter 用于降低重试同步和负载放大，数值需依据调用链和业务校准。来源：[Timeouts, retries, and backoff with jitter](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/)。
- gRPC retry 是客户端为允许重试保存调用历史，在策略匹配、尝试次数允许且尚未提交时重新建立 stream；收到 response headers 后调用提交，不再重试。其 attempt、backoff、jitter、throttling 参数属于 gRPC 服务配置。此提交点是协议实现示例，HTTP LLM streaming 的具体边界要按服务协议确定。来源：[gRPC Retry](https://grpc.io/docs/guides/retry/)。
- gRPC Deadline 文档要求客户端显式设定经过测量校准的 deadline，传播到下游时扣除已耗时间；RPC 取消后，应用仍负责停止其派生的长时工作。来源：[gRPC Deadlines](https://grpc.io/docs/guides/deadlines/)。

### 降级与过载卸载

- Google SRE 建议系统过载时提供合理但次优的服务；若连降级服务也超出容量，则通过队列、动态超时和 load shedding 保住剩余能力，并把客户端重试视为输入负载的一部分。哪种降级可接受取决于产品语义和用户目标。来源：[Production Services Best Practices](https://sre.google/sre-book/service-best-practices/)。
- Envoy Global Rate Limit 支持可选 Retry-After，但只有 limiter 返回 over-limit descriptor reset 时间并启用相关配置时才发送；限流响应与上游服务自行返回的 429 不应混为一谈。来源：[Envoy rate limit v1.40](https://www.envoyproxy.io/docs/envoy/v1.40.0/configuration/http/http_filters/rate_limit_filter)。

## 可支撑的正文结论

- 限额、当前容量准入、并发隔离、依赖健康熔断和 overload load shedding控制对象不同。
- 超时/客户端放弃与服务端实际停止工作并非同一事件；deadline 和取消要传播，运行代码要负责清理派生工作。
- 请求重试应依据执行阶段、错误类别、幂等性、总 deadline 和整体 retry budget 判断；streaming 已发送部分内容后是否可恢复取决于协议。
- token bucket 的长期补充速率和突发容量是两个概念；本地与全局共享策略有一致性和依赖取舍。
- 降级/拒绝必须遵守业务质量、安全和新鲜度边界；超过可用容量时继续重试或无界排队会恶化系统状态。

## 未验证边界

- 未测量任何 LLM API、模型 runtime、GPU 集群或租户生产流量；没有通用的 token 价格权重、KV 阈值、breaker 失败率、timeout、retry 数或退避参数。
- Google SRE、AWS 和框架示例只支持其公开描述的经验/实现；不可当作对所有 LLM serving 的在线效果保证。
- Envoy、gRPC、Resilience4j 的具体字段、默认值和协议提交点均为版本化实现行为；使用前应核对部署版本和协议。
- 没有实际评估小模型、缓存、截断上下文或关闭工具的业务质量；是否能作为 fallback 必须由各业务和风险策略验证。

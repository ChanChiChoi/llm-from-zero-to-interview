# Book 24 Chapter 48: Continuous Batching Evidence

- Checked: 2026-12-09
- Scope: Support a beginner-oriented explanation of request-level batching, iteration-level scheduling, token budgets, chunked prefill, admission limits and the fact that scheduling defaults vary by runtime/version.
- Version caveat: The vLLM links point to stable/latest documentation and can change; record the exact vLLM version and configuration for reproduction.

## Primary sources

1. [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)
   - The paper describes iteration-level scheduling: the serving system schedules one model iteration at a time instead of locking the engine to a request batch until all requests finish.
   - It also describes selective batching as a separate technique. The chapter uses Orca for the origin and basic motivation of iteration-level scheduling, not as a claim that every current runtime has the same implementation or policy.

2. [vLLM Optimization and Tuning: Chunked Prefill](https://docs.vllm.ai/en/stable/configuration/optimization/)
   - Current stable docs describe chunked prefill as splitting long prefill work into smaller pieces that can share a batch with decode requests.
   - The docs describe a decode-prioritizing policy when chunked prefill is enabled, and explain that token budget tuning affects inter-token latency, TTFT and throughput.
   - These details are vLLM/version-specific. They do not establish a universal optimal budget or scheduling order.

3. [vLLM Scheduler Configuration](https://docs.vllm.ai/en/stable/api/vllm/config/scheduler/)
   - Documents per-iteration token limits, active-sequence constraints, and chunked-prefill-related settings.
   - Defaults and fields evolve. The chapter uses these as examples of practical scheduling constraints, not as a stable interface for every serving engine.

4. Existing evidence record: [Book 24 engine architecture, serving and deployment evidence](book24-distributed-engine-upgrade-evidence-2026-12-02.md)
   - Supports the boundary that queueing, scheduling, KV capacity, cancellation and SLO claims need concrete runtime and workload conditions.
   - This record is supplementary; current vLLM documentation and Orca source were checked again on 2026-12-09.

## Supported editorial conclusions

- Explain continuous batching as reconsidering batch membership at iteration boundaries; distinguish this mechanism from any single priority policy.
- Show how requests can enter or leave between model iterations, while noting that the batch remains fixed during a synchronous forward pass.
- Treat token budget, active request count and KV availability as separate constraints; their exact names and behavior depend on runtime.
- Present decode-first, prefill-first, and bounded-prefill as policy choices with TTFT, inter-token latency, throughput and fairness tradeoffs.
- Present prefill/decode mixing as requiring compatible batch construction and, for long prompts, potentially chunked prefill.
- Describe scheduler pseudocode as a teaching design, not a production algorithm.
- Require reproducible workload, model, hardware, runtime version and metric collection before drawing performance conclusions.

## Unverified boundaries

- No local runtime was installed and no benchmark was run for this chapter.
- No universal throughput improvement is claimed.
- No fixed token-budget value or default scheduler policy is prescribed.
- The teaching design omits distributed scheduling, asynchronous execution, production preemption, multimodal constraints and priority/SLO isolation.

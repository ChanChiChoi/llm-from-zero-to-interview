# Book 24 Chapter 47: Inference Engine Core Module Boundaries Evidence

- Checked: 2026-12-09
- Scope: Compare the public descriptions of educational inference projects and a current production-engine architecture guide to support a practical, project-agnostic module map.
- Version caveat: GitHub main and latest documentation pages are mutable. Pin a commit/version before reproducing implementation details.

## Primary sources reviewed

1. [nano-vLLM README](https://github.com/GeeeekExplorer/nano-vllm)
   - The current README describes it as a lightweight vLLM implementation, lists a readable codebase and optimization topics such as prefix caching, tensor parallelism, compilation and CUDA graphs, and gives an offline generate example.
   - It also presents a benchmark under one stated hardware/model/request setup.
   - The project positioning supports using it as a learning example. Its benchmark is specific to that configuration and is not a general performance comparison.

2. [tiny-llm README](https://github.com/skyzh/tiny-llm)
   - The current README describes a hands-on LLM inference course and gives a four-week path from model operations to KV cache, optimized kernels, continuous batching, chunked admission and paged KV.
   - This supports describing it as a course that connects model computation to serving machinery. The course is actively maintained and its scope may change.

3. [mini-sglang architecture documentation](https://github.com/sgl-project/mini-sglang/blob/main/docs/structures.md)
   - Describes API Server, Tokenizer Worker, Detokenizer Worker and Scheduler Workers, and the request path through the engine.
   - Lists module responsibilities covering request state, distributed operations, layers, models, attention, KV cache, engine, messages, scheduler, server, tokenizer and kernels.
   - This is the project's current public high-level architecture description; exact source layout and implementation details are commit-sensitive.

4. [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)
   - Provides a current production-engine architecture example and links to its engine, worker, serving, metrics and other components.
   - Used as an example that real frameworks have more layers and deployment capabilities than a teaching engine. It is not treated as a required universal architecture.

5. Existing evidence record: [Teaching-oriented inference project source route](book24-teaching-projects-evidence-2026-12-02.md)
   - Provides earlier source scope and limitations for nano-vLLM, tiny-llm and mini-SGLang.
   - This chapter refreshed the repository pages on 2026-12-09 rather than using old progress notes as a proxy for current project state.

## Supported editorial conclusions

- Explain module boundaries by responsibility, inputs, outputs and state ownership rather than copying class names from one repository.
- Use a single-process, single-model teaching loop as a starting design, not as a production framework prescription.
- Distinguish a user Request from a Sequence, a per-step Batch, a KV Block and a Token.
- Treat the engine roadmap according to the current Book 24 chapter directory: continuous batching; paged KV; prefix cache; preemption; combined scheduling/cache; benchmark; asynchronous serving; workers/router; distributed parallelism/KV; API; deployment; capacity/SLO; interviews; and speculative-decoding topics.
- Require fixed commits, hardware, models, prompt/output lengths and measurement methods before interpreting benchmark results.

## Unverified boundaries

- No project was installed or run for this chapter.
- No benchmark or performance result is claimed.
- The module map is an educational design contract; real frameworks may merge, split, rename or distribute these responsibilities.
- The sources do not prove that one module decomposition is universally optimal.

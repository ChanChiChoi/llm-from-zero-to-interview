# Book 24 Chapter 46: mini-sglang Learning Route Evidence

- Checked: 2026-12-09
- Scope: Verify current public project positioning, feature claims, request architecture, benchmark setup, and the boundary between mini-sglang and full SGLang.
- Version caveat: The GitHub links below point to the mutable main branch. Anyone reproducing a code path, flag, default, or benchmark should record and use a specific commit.

## Primary sources

1. [mini-sglang README](https://github.com/sgl-project/mini-sglang/blob/main/README.md)
   - Describes mini-sglang as a compact SGLang implementation and estimates the Python codebase at about 5,000 lines.
   - Lists Radix Cache, Chunked Prefill, Overlap Scheduling, Tensor Parallelism, FlashAttention/FlashInfer, OpenAI-compatible serving, and interactive shell.
   - Documents example launch commands and benchmark configurations, including an offline overlap ablation switch.
   - These are project descriptions and example configurations, not independent performance guarantees. Hardware and request conditions must be retained when discussing benchmark numbers.

2. [mini-sglang feature documentation](https://github.com/sgl-project/mini-sglang/blob/main/docs/features.md)
   - Documents online Chat Completions API, interactive shell and /reset, Tensor Parallelism through --tp, Chunked Prefill and --max-prefill-length, page-size configuration, supported attention backends, Radix Cache and a naive-cache option, and overlap scheduling.
   - Notes that a very small prefill chunk may reduce performance, and that some attention backends constrain page size.
   - The page does not list structured output or tool/agent serving among its declared features. This absence is a documentation boundary, not proof that no code or experimental branch can implement such behavior; verify the pinned source before making a stronger claim.

3. [mini-sglang architecture documentation](https://github.com/sgl-project/mini-sglang/blob/main/docs/structures.md)
   - Describes API Server, Tokenizer Worker, Detokenizer Worker, and Scheduler Workers; one Scheduler Worker per TP GPU rank in multi-GPU setup.
   - Describes control messages using ZeroMQ and GPU tensor exchange using NCCL via torch.distributed.
   - Gives a request path from API Server to Tokenizer, rank 0 Scheduler, TP workers/Engine, Detokenizer, and streamed API response.
   - Lists source package responsibilities, including core request state, distributed operations, model layers, attention, KV cache, engine, scheduler, server, tokenizer, and kernel.
   - This is a high-level architecture guide; exact process behavior and file names can change by commit.

4. [SGLang structured outputs documentation](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/structured_outputs.mdx)
   - Describes constrained outputs using JSON Schema, regular expressions, and EBNF, with grammar backends.
   - Used only to explain the full SGLang capability boundary and a possible next reading topic; it does not establish mini-sglang support.

5. [SGLang tool parser documentation](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/tool_parser.mdx)
   - Documents full SGLang tool/function-call parsers and API behavior.
   - Used to distinguish parsing model-generated tool calls from executing external tools. Does not establish mini-sglang support.

## Editorial decisions and limits

- Explain the system by tracing one request before introducing optimization vocabulary.
- Keep the distinction between Radix Cache (reuse shared-prefix KV) and paged KV management (physical allocation) explicit.
- Present Chunked Prefill and Overlap Scheduling as mechanisms with tradeoffs to measure, not guaranteed speedups.
- Do not attribute full SGLang structured-output or tool-parser features to mini-sglang without pinned-version code or docs evidence.
- Treat all examples and flags as version-sensitive. No local install, benchmark, or runtime experiment was performed for this chapter.

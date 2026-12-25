# Book 24 Chapter 49 refinement handoff

- Date: 2026-12-09
- Target: From list KV cache to paged KV cache
- Source chapter: book-24-llm-inference-engine/chapters/49-从list-kv-cache升级到paged-kv-cache.md
- Objective: Explain the memory-management migration as a practical, inspectable request lifecycle.

## Work completed

- Replaced the chapter directly in the source location.
- Preserved all 37 section anchors, 49.0 through 49.36, plus the research evidence record section; titles match the outline.
- Reordered the teaching explanation from a concrete multi-request memory problem to block pool, block table, allocation, model metadata and cleanup.
- Distinguished allocated KV capacity from computed KV progress, and explained block table versus slot mapping.
- Clarified that block size and tensor address formats depend on runtime/backend.
- Added the capacity edge case: incrementally growing Decode requests need an explicit no-space policy; merely skipping a request can deadlock.
- Added cancellation/failure cleanup, double-free checks, practical observability and workload scenarios.
- Added research evidence: research/book-24-llm-inference-engine/book24-paged-kv-cache-evidence-2026-12-09.md.

## Sources reviewed

- PagedAttention paper, SOSP 2023.
- Current vLLM KV cache and block-pool documentation for implementation examples.
- No local runtime or benchmark was run.

## Acceptance checks

- Outline anchor comparison: 38/38 headings match, including the evidence section; no duplicate chapter anchors.
- Local research evidence link resolves.
- No fenced code blocks; no trailing whitespace.
- git diff --check passed for the chapter.

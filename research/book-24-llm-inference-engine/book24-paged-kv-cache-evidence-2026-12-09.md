# Book 24 Chapter 49: Paged KV Cache Evidence

- Checked: 2026-12-09
- Scope: Support the educational migration from a request-local KV representation to a global block pool with per-request block mappings, incremental capacity checks, write metadata, cleanup and observability.
- Version caveat: vLLM stable/latest documentation and source APIs evolve. The chapter describes a teaching abstraction and does not prescribe current vLLM class names or signatures.

## Primary sources

1. [PagedAttention paper, SOSP 2023](https://doi.org/10.1145/3600006.3613165)
   - Describes dividing a sequence KV cache into fixed-size blocks, mapping logical blocks to physical blocks, and allowing KV blocks to reside in non-contiguous physical memory.
   - Supports the design motivation and mapping explanation. Paper results are tied to its experimental setup and are not restated as current performance guarantees.

2. [vLLM KV cache manager and prefix caching design](https://docs.vllm.ai/en/stable/design/prefix_caching/)
   - Describes a KV block pool, block metadata, request-to-block mappings, block allocation and the interaction with prefix cache.
   - This is a current vLLM implementation example. Its refcount/free-queue and cache behavior should not be copied as a universal API.

3. [vLLM KV cache configuration](https://docs.vllm.ai/en/latest/api/vllm/config/cache/)
   - Documents block size as the number of tokens represented by a cache block and shows that settings are version/platform-specific.
   - Used to avoid presenting one block size as a universal default.

4. [vLLM KV cache interface](https://docs.vllm.ai/en/latest/api/vllm/v1/kv_cache_interface/)
   - Describes current KV cache configuration, block pools and cache-group concepts.
   - Used to mark the boundary between this chapter's single-model teaching pool and current production implementations with more complex layouts.

5. [vLLM block pool API](https://docs.vllm.ai/en/v0.30.0/api/vllm/v1/core/block_pool/)
   - Documents a block pool interface for allocation, freeing and caching.
   - Used as one implementation example of centralized block ownership.

6. Existing evidence record: [Book 24 engine architecture, serving and deployment evidence](book24-distributed-engine-upgrade-evidence-2026-12-02.md)
   - Supplements this chapter with the boundary that memory limits, capacity and runtime behavior require a pinned implementation and measured workload.

## Supported editorial conclusions

- Explain the memory problem through request lifetimes and reuse before presenting address mapping.
- Distinguish the request's logical token order from physical KV block placement.
- Define the block table as the request mapping and the slot/position metadata as implementation data used by the model backend; exact formats vary.
- Keep allocation distinct from computation: space may be reserved before its KV has been written.
- Describe block size as a tradeoff between block-table/management overhead and unused space in a partially filled final block; do not prescribe a universal value.
- Keep Scheduler admission decisions separate from BlockManager allocation bookkeeping.
- Require cleanup for finished, aborted and failed requests; ensure the teaching implementation cannot insert the same free block twice.
- Explicitly state that checking KV capacity cannot prevent every GPU OOM, because activations, workspaces and other allocations also consume memory.
- Leave prefix sharing, eviction policy and preemption to later chapters.

## Unverified boundaries

- No local runtime was installed; no code, kernel or benchmark was run for this chapter.
- The chapter's flat slot arithmetic is only a conceptual teaching mapping. Real KV tensor addressing also depends on layers, heads, dtype, layout, rank and backend.
- This chapter does not implement prefix-cache reference counting, asynchronous free, CPU offload, multi-GPU pools or production OOM recovery.

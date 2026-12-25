# Book 24 Chapter 48 refinement handoff

- Date: 2026-12-09
- Target: From naive scheduler to continuous batching
- Source chapter: book-24-llm-inference-engine/chapters/48-从naive-scheduler升级到continuous-batching.md
- Objective: Explain scheduling in plain language with practical state transitions, constraints, metrics and interview framing.

## Work completed

- Replaced the chapter directly in the source location.
- Preserved all 28 section anchors, 48.0 through 48.27, plus the research evidence record section; titles match the outline.
- Explained the difference between a fixed request batch and reconsidering batch membership at iteration boundaries.
- Reframed decode-first, prefill-first and bounded prefill as policy choices; documented version-specific behavior and avoided prescribing a universal token budget.
- Added state transitions, Scheduler input/output, Request progress, KV/admission constraints, a teaching scheduling flow, logs, test scenarios, metrics and failure cases.
- Added research evidence: research/book-24-llm-inference-engine/book24-continuous-batching-evidence-2026-12-09.md.

## Sources reviewed

- Orca OSDI 2022 paper for iteration-level scheduling motivation.
- Current vLLM stable optimization and Scheduler documentation for version-specific chunked-prefill and token-budget examples.
- No local runtime or benchmark was run.

## Acceptance checks

- Outline anchor comparison: 29/29 headings match, including the evidence section; no duplicate chapter anchors.
- Local research evidence link resolves.
- No fenced code blocks; no trailing whitespace.
- git diff --check passed for the chapter.

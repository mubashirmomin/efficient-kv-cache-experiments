
# Efficient KV Cache Management in Transformers

## Overview
This project explores KV-cache memory management in Transformer language models using GPT-2 Small (~124M parameters), PyTorch, and Hugging Face Transformers.

The experiments investigate cache memory scaling, storage-level token retention strategies, layer-wise allocation patterns, and cache continuation behavior.

## Objectives
- Understand Transformer Key-Value caching.
- Measure cache memory growth.
- Explore different token-retention strategies.
- Investigate layer-wise cache allocation.
- Examine cache continuation and position-handling challenges.
- Consolidate results and document limitations.

## Technologies
- Python
- PyTorch
- Hugging Face Transformers
- Pandas
- Matplotlib
- GPT-2 Small
- Ubuntu (WSL)

## Experiments

### Cache Memory Scaling
| Tokens | Memory |
|---|---:|
| 128 | 9 MiB |
| 256 | 18 MiB |
| 512 | 36 MiB |
| 1024 | 72 MiB |

Observed memory scaled linearly with sequence length in the tested configuration.

### Storage-Level Retention
| Strategy | Retained positions | Memory | Reduction |
|---|---:|---:|---:|
| Full Cache | 128 | 9 MiB | 0% |
| Prefix | 32 | 2.25 MiB | 75% |
| Recent | 32 | 2.25 MiB | 75% |
| Early 16 + Recent 16 | 32 | 2.25 MiB | 75% |

These are storage-level measurements, not quality-preserving generation benchmarks.

### Layer Allocation
Explored:
- Uniform allocation
- Simulated layer-wise allocation
- Adaptive allocation heuristic

Equal total cache budgets resulted in equal measured storage.

### Cache Continuation
Normal cache reuse was validated against full-sequence processing in tested cases.

Reduced-context experiments showed that removing context can produce substantial logit differences even when predicted tokens occasionally match.

## Findings
1. KV-cache memory scales linearly with sequence length in the measured configuration.
2. Retaining 32 positions instead of 128 reduced measured storage by 75%.
3. Retention strategy affects which positions are stored, but equal retained counts result in equal storage.
4. Layer-wise allocation patterns can redistribute cache budgets without changing total storage.
5. Storage reduction alone does not guarantee correct or quality-preserving generation.

## Limitations
- Exploratory experiments using a small model.
- Several experiments involved tensor slicing or simulated allocations.
- Early positions were heuristic selections, not measured attention sinks.
- Reduced-cache continuation was not validated as a reliable optimization.
- No comprehensive perplexity or quality benchmark was performed.

## Future Work
- Implement generation-compatible cache reduction.
- Evaluate perplexity using a defined dataset.
- Test multiple prompts and longer sequences.
- Benchmark latency and memory systematically.
- Investigate validated layer-importance strategies.
- Explore lower-precision cache storage.

## Conclusion
This project explored Transformer KV-cache structure, memory scaling, token retention, allocation patterns, and continuation challenges. The strongest confirmed result is a 75% reduction in measured cache tensor storage through reduced token retention, while highlighting the need for proper generation and quality evaluation.

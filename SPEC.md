# Structure-Aware Soft Chunking Transformer: Working Spec

## Problem
Standard Transformers treat language as a flat sequence of tokens and pay O(L^2) for token-to-token attention. Every token attends to every previous token with high precision, so small models spend parameters and FLOPs re-learning basic sentence structure instead of reasoning over meaningful units.

## Core Idea: Structure-Aware Soft Chunking
Trade token-level pointing precision for learned, dynamic phrase-level routing.
1. **Discover structure dynamically.** A lightweight local layer predicts soft, differentiable boundaries between tokens, grouping them into spans (phrases/clauses) with no hardcoded grammar.
2. **Compress before attending.** Tokens in each span are softly pooled into one chunk vector (L -> L/k).
3. **Attend coarsely, decode finely.** The deep Transformer backbone attends over chunks, then projects back to token level with a local residual path that preserves exact token detail.

## Hypothesis
A causal Transformer that learns soft phrase-level chunking end-to-end achieves lower validation loss per unit compute (iso-FLOPs / wall-clock), and higher throughput at equal quality, than an identically trained vanilla Transformer.

## What Counts as Proof
- **Primary (efficiency):** match vanilla val loss at measurably higher tokens/sec (target 15-30%+), or reach lower loss at the same wall-clock budget.
- **Secondary (scaling):** the efficiency gap widens as context length grows.

## Experimental Rules (clean baseline)
- Same data, tokenizer, optimizer, LR schedule, batch size in tokens, seeds.
- Compare at matched wall-clock AND matched FLOPs; report both.
- Baseline gets a fair LR sweep, same as the chunked model.
- Report multiple seeds; report context-length sweep for the secondary claim.

## Known Risks to Test Explicitly (causality!)
- **Causal leakage:** boundary prediction and pooling must only use past tokens. A chunk cannot be attended to by tokens inside it before it is complete. Standard fix: token t reads only from chunks closed before t, plus the local residual path covering the in-progress chunk. Leak test: perturb future tokens, verify earlier logits are unchanged.
- **Compression ratio vs. loss:** coarse attention may simply lose information; need ablations over k and over the local-path width.
- **Wall-clock reality:** variable-length chunks are awkward on GPUs; a fixed-capacity soft pooling or padded implementation may erase the FLOP savings.

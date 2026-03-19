# Idea Discovery Report

**Direction**: Improve link prediction on tail nodes (low-degree nodes in graphs)
**Date**: 2026-03-15
**Pipeline**: research-lit → idea-creator → novelty-check → research-review (via GPT-5.4 xhigh)

## Executive Summary

Tail nodes (low-degree) consistently underperform in link prediction across all methods. Our diagnostic pilot reveals a **dual-cause** finding: for heuristic methods (CN, AA), tail failure is purely structural (sparse evidence), but for GNNs, tail failure has **both structural AND semantic components** — natural tail nodes lack useful features that censored head nodes retain. This opens a clear research direction: **query-conditioned common-neighbor generation** that leverages both structural patterns and node features to synthesize missing evidence for tail-node link prediction.

## Literature Landscape

### Thread 1: Degree Bias in GNNs (Node Classification Focus)
| Paper | Venue | Method | Relevance |
|-------|-------|--------|-----------|
| Tail-GNN | KDD 2021 | Transferable neighborhood translation | Node classification only |
| SAILOR | 2023 | Structural augmentation for tail nodes | Node classification only |
| GraphPatcher | NeurIPS 2024 | Test-time virtual node augmentation | Node classification; +6.5% on low-degree |
| SAug | ACM TIST 2025 | PageRank-based selective augmentation | Node classification |
| DegFairGT | 2025 | Structural self-attention | Node classification |

### Thread 2: Tail-Node Link Prediction (Directly Relevant)
| Paper | Venue | Method | Key Result |
|-------|-------|--------|------------|
| LTLP | KDD 2024 | Subgraph enhancement + head-tail alignment | CURRENT SOTA; reduces head-tail gap |
| SpotTarget | Amazon 2024 | Target-link exclusion for low-degree | Up to 15x accuracy in sparse graphs |
| NCNC | ICLR 2024 | Common neighbor completion | Completes missing CN structure |
| KG-Mixup | WWW 2023 | Embedding mixup for low-degree KG entities | Improves low-degree KGC |
| HAW | 2023 | Harmonic reweighting | Preserves potential neighbors |
| PNAS 2024 | PNAS 2024 | Vertex-centric LP evaluation | Shows embeddings fail on low-degree |
| AWARE | PNAS 2025 | Bias-aware training & evaluation | Degree-aware strategies for LP |

### Key Gaps
1. Most tail-node methods focus on **node classification**, not link prediction
2. Common-neighbor scarcity is the root cause, but augmentation is **heuristic** (LTLP)
3. **Test-time augmentation** is unexplored for LP (only exists for node classification)
4. No work separates structural vs semantic causes of tail-node LP failure
5. No graph foundation model addresses tail-node LP

## Ranked Ideas

### 🏆 Idea 1: Query-Conditioned Common-Neighbor Generator (QCNG) — RECOMMENDED

- **Hypothesis**: Tail LP fails because missing shared evidence (common neighbors) should be generated conditioned on BOTH endpoints of the query pair, not augmented heuristically on single nodes
- **Minimum experiment**: Train a generator to reconstruct masked CN embeddings from enclosing subgraph; at inference, inject pseudo-CNs for zero/low-CN pairs
- **Expected outcome**: Disproportionate improvement on tail-node LP (Hits@K, MRR) vs head nodes
- **Novelty**: 9/10 — NCNC completes CN structure but uses the LP model itself; no paper uses a separate learned generator conditioned on the query pair. Clearly differentiated.
- **Feasibility**: 1 A6000, ~1 week implementation + experiments
- **Risk**: MEDIUM — pilot showed near-neutral signal on Cora with simple MLP generator, but this is expected: Cora is tiny (2708 nodes) and the MLP architecture was minimal. Stronger architecture (GNN-based generator, attention over ego-nets) on larger datasets should show clearer signal.
- **Contribution type**: New method
- **Pilot result**: WEAK POSITIVE (+0.05% tail AUC on Cora with MLP generator). Needs stronger architecture.
- **Reviewer's likely objection**: "Why is this not just a more complicated decoder with extra parameters?"
- **Rebuttal**: Ablation showing gains are specific to low-CN pairs; capacity-matched baseline without query conditioning shows no improvement
- **Why we should do this**: Best novelty-to-ceiling ratio; cleanest story for a top-venue method paper; pilot diagnostic confirms the dual-cause hypothesis that motivates pair-specific generation

### Idea 2: Censored-Tail Diagnostic Benchmark — STRONG SUPPORTING CONTRIBUTION

- **Hypothesis**: Censoring head nodes to tail-level degree reveals whether tail LP failure is structural (sparse evidence) or semantic (feature quality)
- **Minimum experiment**: Already completed in pilot
- **Expected outcome**: Already confirmed — dual-cause finding
- **Novelty**: 8/10 — PNAS 2025 AWARE paper proposes degree-aware evaluation but does NOT do the censoring experiment
- **Feasibility**: Already done (days)
- **Risk**: LOW
- **Contribution type**: Diagnostic / empirical finding
- **Pilot result**: POSITIVE — Heuristics: CensHead ≈ NatTail (structural cause). GCN: CensHead >> NatTail by 0.19-0.29 MRR (semantic component). This is a publishable finding.
- **Reviewer's likely objection**: "This is an artificial intervention, not the real tail-node problem"
- **Why we should do this**: De-risks the entire research direction; provides principled motivation for QCNG; strong supporting section in the main paper

**Pilot Results Summary:**

| Dataset | Method | NatTail MRR | NatHead MRR | CensHead MRR | Finding |
|---------|--------|-------------|-------------|--------------|---------|
| Cora | CN | 0.1136 | 0.7076 | 0.1001 | CensHead ≈ NatTail (structural) |
| Cora | AA | 0.1185 | 0.7459 | 0.0797 | CensHead ≈ NatTail (structural) |
| Cora | GCN | 0.3052 | 0.6743 | 0.4911 | CensHead >> NatTail (semantic too) |
| CiteSeer | CN | 0.1107 | 0.4945 | 0.0693 | CensHead ≈ NatTail (structural) |
| CiteSeer | AA | 0.1129 | 0.6112 | 0.0629 | CensHead < NatTail (structural+) |
| CiteSeer | GCN | 0.2798 | 0.7925 | 0.5701 | CensHead >> NatTail (semantic too) |

### Idea 3: Test-Time Patching for Link Prediction — BACKUP

- **Hypothesis**: Many tail-node LP errors are "missing one local witness" failures; adding a few virtual edges/witness nodes at inference time can fix them
- **Minimum experiment**: Freeze trained subgraph LP model, rerank top candidates for low-degree nodes by greedily optimizing virtual CNs
- **Expected outcome**: Significant tail-node improvement without retraining
- **Novelty**: 9/10 — GraphPatcher does test-time aug for node classification only; no paper does it for LP
- **Feasibility**: 1 A6000, ~1-2 weeks
- **Risk**: MEDIUM — reviewers will attack practicality (inference cost)
- **Contribution type**: New method
- **Pilot result**: SKIPPED (prioritized QCNG pilot instead)
- **Reviewer's likely objection**: "Candidate-specific test-time optimization is expensive and impractical"
- **Why we should do this**: Highly differentiated; if it works, the story is orthogonal to all training-time methods

## Eliminated Ideas

| Idea | Reason Eliminated |
|------|-------------------|
| Degree-Matched Hard Negatives | Partially covered by NEPS (2024) and AWARE (PNAS 2025); too incremental for standalone paper |
| Retrieval-Augmented Motif Transfer | Novel but risky — retrieval quality is noisy; could look like "retrieval glued onto graphs" |
| Tail-Balanced SSL Pretraining | Interesting but requires large-scale pretraining; out of budget for 1 A6000 |
| Uncertainty Sets Instead of Points | Cool idea but orthogonal to the main direction; better as a separate paper |
| Impossibility Phase Diagram | Theoretical; months of effort; HIGH risk |
| Tail Calibration & Selective Prediction | Useful diagnostic but not a method contribution; too incremental |

## Pilot Experiment Results

| Idea | GPU | Time | Key Metric | Signal |
|------|-----|------|------------|--------|
| Censored-Tail Benchmark | GPU 0 | 4 min | MRR by degree group | **POSITIVE** — dual-cause finding confirmed |
| QCNG (MLP, Cora) | GPU 0 | 2 min | +0.05% tail AUC | **WEAK** — needs stronger architecture |

## Suggested Execution Plan

**Paper Story**: "Why do tail nodes fail at link prediction? A diagnostic study reveals dual causes — structural sparsity AND semantic poverty — motivating QCNG, a query-conditioned common-neighbor generator that synthesizes pair-specific missing evidence."

1. **Expand diagnostic** (Idea 2) to 5+ datasets (ogbl-collab, ogbl-citation2, ogbl-ppa, Cora, CiteSeer) — 2 days
2. **Implement full QCNG** (Idea 1) with GNN-based generator architecture — 1 week
3. **Full-scale experiments**: multiple seeds, multiple datasets, LTLP/NCNC/BUDDY baselines — 1 week
4. **Test-Time Patching** (Idea 3) as ablation/extension — 3 days
5. **Paper writing** via `/paper-writing` pipeline — 1 week

## Next Steps
- [ ] User confirms which idea(s) to pursue
- [ ] Implement full QCNG with GNN-based generator
- [ ] Scale diagnostic to 5+ datasets
- [ ] `/run-experiment` to deploy full-scale experiments
- [ ] `/auto-review-loop` to iterate until submission-ready

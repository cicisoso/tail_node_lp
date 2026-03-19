# Auto Review Loop

**Direction**: Improve link prediction on tail nodes
**Method**: QCNG → Degree-Adaptive CN-Augmented Link Prediction
**Started**: 2026-03-15
**Completed**: 2026-03-16
**Final Score**: 5/10 after adding LTLP/NCNC baselines + OGB (workshop-ready; borderline TMLR/LoG with honest framing)
**Review Rounds**: 5 total (4→5→5.5→6→5)

---

## Score Progression

| Round | Score | Verdict | Key Change |
|-------|-------|---------|------------|
| 1 | 4/10 | Reject | Initial submission — QCNG doesn't beat GNN on tail |
| 2 | 5/10 | Not ready | Degree-adaptive gated fusion helps, but still loses tail 2/3 datasets |
| 3 | 5.5/10 | Not ready | Ablations + CN-count analysis; recon loss may hurt |
| 4 | 6/10 | Workshop-ready | Reframed story; honest about mixed results |
| 5 | 5/10 | Workshop-ready | Added LTLP/NCNC baselines + ogbl-collab; baselines are strong competitors |
| 4 | 6/10 | Workshop-ready | Reframed story; honest about mixed results |

---

## Round 1 (2026-03-15 21:15)

### Assessment
- Score: 4/10 — Reject
- QCNG doesn't beat GNN on tail MRR (the headline claim)
- Missing LTLP/NCNC baselines, no OGB-scale, no ablations

### Actions Taken
- Redesigned predictor with degree-adaptive gated fusion (endpoint + CN branches)
- Cosine similarity reconstruction loss
- Joint end-to-end training

---

## Round 2 (2026-03-16 00:00)

### Assessment
- Score: 5/10 — Not ready
- Gated fusion fixes Cora (QCNG beats GNN on tail +4.9%)
- Still loses on CiteSeer/PubMed tail
- Still missing baselines, scale, ablations

### Actions Taken
- Full ablation study (6 variants × 2 datasets)
- CN-count stratified analysis
- Discovered recon loss may hurt

---

## Round 3 (2026-03-16 02:30)

### Assessment
- Score: 5.5/10 — Not ready but improving
- Ablations reveal: gated fusion is the main driver, generator is dataset-dependent
- Reviewer suggests reframing away from "QCNG generator" toward "degree-adaptive fusion"

### Actions Taken
- Tested no_recon variant across all datasets (3 seeds each)
- Found recon_weight=0.1 is actually more stable across seeds
- Prepared reframed story

---

## Round 4 — Final (2026-03-16 04:00)

### Assessment
- Score: 6/10
- Verdict: Workshop-ready. Borderline AAAI/ECML/LoG.
- NOT NeurIPS/ICML ready.

<details>
<summary>Full reviewer response (Round 4)</summary>

Score: 6/10 for NeurIPS/ICML.

The paper is now technically credible, but not top-venue complete. Two blocking issues:
1. Target claim only partially supported (GNN wins tail on 2/3 datasets)
2. Empirical package too thin (Planetoid only, no LTLP/NCNC)

For a workshop: Yes, publishable.
For LoG/AAAI/ECML: borderline, depends on framing.

Best framing: "diagnostic + degree-adaptive LP architecture for CN-sparse regimes, with optional pseudo-CN generation" — NOT "new tail-LP generator that beats everything."

What still hurts: missing LTLP/NCNC baselines, Planetoid-only scale, generator is conditional not universal.

</details>

### Final Results (V2 configuration, 3 seeds)

**Cora** (QCNG wins):
| Method | All MRR | Tail MRR | Head MRR |
|--------|---------|----------|----------|
| GNN | 0.515±0.016 | 0.447±0.019 | 0.628±0.021 |
| NCN | 0.509±0.003 | 0.434±0.004 | 0.692±0.024 |
| **QCNG** | **0.536±0.012** | **0.469±0.011** | **0.711±0.036** |

**CiteSeer** (QCNG best overall, GNN wins tail):
| Method | All MRR | Tail MRR | Head MRR |
|--------|---------|----------|----------|
| GNN | 0.519±0.045 | **0.410±0.058** | 0.716±0.026 |
| NCN | 0.502±0.022 | 0.376±0.036 | 0.755±0.031 |
| **QCNG** | **0.521±0.010** | 0.394±0.022 | **0.768±0.057** |

**PubMed** (QCNG best overall, GNN wins tail):
| Method | All MRR | Tail MRR | Head MRR |
|--------|---------|----------|----------|
| GNN | 0.574±0.004 | **0.441±0.011** | 0.718±0.009 |
| NCN | 0.564±0.012 | 0.401±0.015 | 0.739±0.008 |
| **QCNG** | **0.580±0.005** | 0.419±0.003 | **0.756±0.004** |

### Ablation Summary (Cora)
| Variant | All MRR | Tail MRR | CN=0 MRR |
|---------|---------|----------|----------|
| QCNG_full | 0.540 | 0.473 | 0.342 |
| no_generator | 0.497 | 0.428 | 0.295 |
| fixed_tokens | 0.530 | 0.466 | 0.332 |
| k=1 | 0.518 | 0.455 | 0.321 |

### Remaining TODOs for Venue Upgrade
- [ ] Add LTLP and NCNC baselines
- [ ] Add 1-2 OGB-scale datasets (ogbl-citation2, ogbl-ppa)
- [ ] More seeds or significance tests
- [ ] Analysis: why generator helps on Cora but not CiteSeer (CN frequency? homophily?)
- [ ] Reframe paper title and abstract around "degree-adaptive CN-augmented LP"

### Files Changed
- `src/models.py` — QCNG architecture with degree-adaptive gated fusion
- `src/trainer.py` — Joint end-to-end training with LP + recon + diversity losses
- `src/data_utils.py` — Data loading, CN computation, degree-stratified evaluation
- `run_experiment.py` — Main experiment runner
- `run_ablation.py` — Ablation study script
- `pilot1v3.py` — Censored-tail diagnostic benchmark
- `IDEA_REPORT.md` — Idea discovery report

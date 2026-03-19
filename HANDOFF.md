# HANDOFF: Tail-Node Link Prediction Research (QCNG → TTA-LP)

**Last updated**: 2026-03-19
**Project dir**: `/home/soso/test2/`
**Conda env**: `research` (activate: `eval "$(conda shell.bash hook)" && conda activate research`)
**GPU**: 1x NVIDIA RTX A6000 (49GB)

---

## 1. 研究方向

**目标**: 改进图神经网络在低度节点（tail node）上的链接预测性能。

**核心发现**: Tail节点链接预测失败有**双重原因**：
1. **结构性原因**（Structural）：CN/AA等启发式方法在censored head节点上表现 ≈ 自然tail节点 → 纯粹因为稀疏证据
2. **语义性原因**（Semantic）：GCN在censored head节点上表现 >> 自然tail节点 → tail节点不仅缺结构，特征也差

这一诊断性发现通过"censoring实验"证明：将head节点80%的边删除使其变为tail度，然后比较其LP性能与自然tail节点的差异。

---

## 2. 方法演进历史

### Phase 1: QCNG (Query-Conditioned Common-Neighbor Generator)
- **架构**: GNN Encoder + CrossAttention CN Generator + Degree-Adaptive Gated Predictor
- **关键设计**: 双分支gate预测器（endpoint-only分支 + CN-augmented分支），学习在CN不可用时退化到endpoint-only
- **结果**: 在Cora上beats GNN baseline on tail，但CiteSeer/PubMed上GNN仍赢tail MRR

### Phase 2: 尝试更强的Generator
测试了5种generator变体，**均未能一致性地在tail上超越简单GNN**：
- SubgraphTransformer: 性能更差
- TwoHopMining: 与v1持平
- Contrastive: 信息泄露
- QCNGv3 (feature-similarity aux): 仅Cora有提升

**根本原因**: 60-73%训练边CN=0，generator缺少学习信号。GNN的hadamard product本身就是强隐式CN近似。

### Phase 3: 当前方向 — Test-Time Augmentation (TTA-LP) ← **未完成**
- 代码已写好 (`src/tta_lp.py`, `run_tta.py`)，**尚未运行**
- 三种策略：
  1. **VirtualWitness**: 优化虚拟CN节点embedding来最大化LP分数
  2. **NeighborhoodBorrowing**: 从相似的head pair借用CN embedding
  3. **GreedyEdgeAug**: 贪婪地从2-hop邻居中添加最优伪CN
- 核心优势：不需要重训练，仅在推理时对tail pair花费更多计算

---

## 3. 完整实验结果

### 最终结果 (7种方法 × 4数据集)

**Cora (3 seeds)**:
| Method | All MRR | Tail MRR | Head MRR |
|--------|---------|----------|----------|
| CN | 0.326±0.020 | 0.253±0.015 | 0.579±0.039 |
| AA | 0.351±0.015 | 0.268±0.013 | 0.638±0.010 |
| GNN | 0.514±0.012 | 0.447±0.015 | 0.623±0.017 |
| **NCN_real** | **0.539±0.003** | **0.476±0.003** | 0.734±0.029 |
| NCNC | 0.508±0.011 | 0.440±0.009 | 0.680±0.014 |
| LTLP | 0.534±0.024 | 0.457±0.027 | **0.744±0.018** |
| QCNG | 0.528±0.005 | 0.451±0.015 | 0.711±0.026 |

**CiteSeer (3 seeds)**:
| Method | All MRR | Tail MRR | Head MRR |
|--------|---------|----------|----------|
| **GNN** | **0.524±0.042** | **0.418±0.056** | 0.738±0.045 |
| NCN_real | 0.512±0.029 | 0.412±0.042 | 0.697±0.029 |
| NCNC | 0.491±0.026 | 0.376±0.032 | 0.707±0.042 |
| LTLP | 0.494±0.019 | 0.373±0.030 | 0.736±0.043 |
| QCNG | 0.512±0.012 | 0.390±0.031 | **0.755±0.065** |

**PubMed (3 seeds)**:
| Method | All MRR | Tail MRR | Head MRR |
|--------|---------|----------|----------|
| **GNN** | **0.590±0.001** | **0.441±0.006** | 0.749±0.008 |
| NCN_real | 0.535±0.003 | 0.434±0.018 | 0.661±0.022 |
| NCNC | 0.512±0.004 | 0.422±0.005 | 0.619±0.006 |
| LTLP | 0.572±0.007 | 0.393±0.010 | **0.767±0.004** |
| QCNG | 0.579±0.003 | 0.420±0.009 | 0.754±0.009 |

**ogbl-collab (235K nodes, 1 seed)**:
| Method | All MRR | Tail MRR | Head MRR |
|--------|---------|----------|----------|
| GNN | 0.952 | 0.911 | 0.975 |
| **LTLP** | **0.957** | **0.914** | **0.980** |
| QCNG | 0.945 | 0.903 | 0.971 |

### Ablation (Cora, seed=42)
| Variant | All MRR | Tail MRR | CN=0 MRR |
|---------|---------|----------|----------|
| QCNG_full | 0.540 | 0.473 | 0.342 |
| no_generator | 0.497 | 0.428 | 0.295 |
| fixed_tokens | 0.530 | 0.466 | 0.332 |
| k=1 | 0.518 | 0.455 | 0.321 |
| k=5 | 0.537 | 0.464 | 0.346 |

### CN分布 (训练边)
| Dataset | CN=0 | CN=1-2 | CN>2 |
|---------|------|--------|------|
| Cora | 58.9% | 37.6% | 3.4% |
| CiteSeer | 68.5% | 26.8% | 4.8% |
| PubMed | 72.5% | 21.1% | 6.3% |

### Diagnostic (Censored-Tail Benchmark)
| Dataset | Method | NatTail MRR | NatHead MRR | CensHead MRR | Conclusion |
|---------|--------|-------------|-------------|--------------|------------|
| Cora | CN | 0.114 | 0.708 | 0.100 | 结构性原因 |
| Cora | GCN | 0.305 | 0.674 | 0.491 | 结构+语义 |
| CiteSeer | CN | 0.111 | 0.495 | 0.069 | 结构性原因 |
| CiteSeer | GCN | 0.280 | 0.793 | 0.570 | 结构+语义 |

---

## 4. GPT-5.4 Review历史 (5轮)

| Round | Score | Key Feedback |
|-------|-------|-------------|
| 1 | 4/10 | QCNG不beat GNN on tail; 缺baselines; 只有Planetoid |
| 2 | 5/10 | Gated fusion修好了Cora, 但CiteSeer/PubMed仍输tail |
| 3 | 5.5/10 | Ablation证明generator有用但recon loss可能有害 |
| 4 | 6/10 | 诚实reframe后可workshop投稿 |
| 5 | 5/10 | 加了LTLP/NCNC/OGB后更credible但也暴露QCNG不是最强 |

**Review ThreadId**: `019cf1a8-3040-79c0-898b-fe61da2753b7` (可用`mcp__codex__codex-reply`继续对话)

**核心评审意见**:
- QCNG beats NCNC everywhere (好)
- 但不一致性beat GNN/LTLP on tail (问题)
- 最佳framing: "diagnostic + degree-adaptive fusion + conditional pseudo-CN generation"，不是"新SOTA tail-LP方法"
- Workshop-ready; TMLR/LoG borderline; NeurIPS/ICML not ready

---

## 5. 文件结构

```
/home/soso/test2/
├── CLAUDE.md                    # 项目配置
├── IDEA_REPORT.md              # idea发现报告
├── AUTO_REVIEW.md              # 自动review历史
├── PIPELINE_REPORT.md          # pipeline总结报告
├── REVIEW_STATE.json           # review状态 (status=completed)
├── HANDOFF.md                  # 本文件
│
├── src/
│   ├── __init__.py
│   ├── models.py               # QCNG核心: GNNEncoder, CrossAttentionCNGenerator,
│   │                           #   CNAwareLinkPredictor(带gated fusion), QCNG,
│   │                           #   BaselineLinkPredictor, NCNBaseline
│   ├── baselines.py            # NCNC和LTLP的重实现
│   ├── data_utils.py           # 数据加载(Planetoid+OGB), CN计算, 度分组评估
│   ├── trainer.py              # QCNGTrainer (joint training, BCE + recon + diversity)
│   ├── generators.py           # 新generator: SubgraphTransformer, TwoHopMining, Contrastive
│   ├── qcng_v2.py             # QCNGv2 (新generator集成) + QCNGv2Trainer
│   ├── qcng_v3.py             # QCNGv3 (feature-similarity aux loss)
│   └── tta_lp.py              # ⭐ TTA-LP: VirtualWitness, NeighborhoodBorrowing,
│                               #    GreedyEdgeAug, TTALinkPredictor [已写好，未运行]
│
├── run_experiment.py           # 原始实验runner (CN,AA,GNN,NCN,QCNG)
├── run_extended.py             # 扩展runner (+NCNC, LTLP)
├── run_ablation.py             # ablation study
├── run_generators.py           # generator对比实验
├── run_tta.py                  # ⭐ TTA实验runner [已写好，未运行]
│
├── pilot1v3.py                 # censored-tail diagnostic实验
├── pilot2_qcng.py              # 早期QCNG pilot
│
├── ncnc_official/              # NCNC官方代码clone (GraphPKU/NeuralCommonNeighbor)
│
├── scripts/
│   ├── run_all.sh              # v1全量实验
│   ├── run_all_v2.sh           # v2全量实验
│   ├── run_all_v3.sh           # v3 (no recon) 全量实验
│   ├── run_final.sh            # 最终7方法全量实验
│   └── run_v3_compare.sh       # v3 generator对比
│
├── data/                       # 数据集缓存 (Cora, CiteSeer, PubMed, ogbl-collab)
├── results/                    # v1结果
├── results_v2/                 # v2结果 (gated fusion) + ablation
├── results_v3/                 # v3结果 (no recon variant)
├── results_final/              # ⭐ 最终结果 (7方法, 4数据集) — 最权威
├── results_gen/                # generator对比结果
└── results_v3_gen/             # QCNGv3 feature-sim对比结果
```

---

## 6. 当前状态与下一步

### 当前状态
- TTA-LP代码已完成 (`src/tta_lp.py` + `run_tta.py`)，**但尚未运行任何实验**
- 需要运行并评估TTA策略

### 立即可做

```bash
# 1. 在Cora上快速测试TTA
eval "$(conda shell.bash hook)" && conda activate research
python run_tta.py --dataset Cora --seed 42 --epochs 300 --output_dir results_tta

# 2. 全量运行 (3数据集 × 3种子)
for ds in Cora CiteSeer PubMed; do
  for seed in 42 123 456; do
    python run_tta.py --dataset $ds --seed $seed --epochs 300 --output_dir results_tta
  done
done
```

### 潜在问题/注意事项
1. **GreedyEdgeAug可能很慢** — 对每个tail pair逐候选评分，O(batch × candidates × additions)
2. **VirtualWitness用perturbation优化** — 可能不够精确，考虑换成gradient-based（需要model可微分）
3. **NeighborhoodBorrowing依赖donor pool质量** — 如果head pair和tail pair结构差异大，借来的CN可能无用
4. **Ensemble取max可能不是最优融合** — 考虑学习融合权重

### 如果TTA有效，后续路径
1. 跑全量TTA实验 (3数据集 × 3种子 × 5策略)
2. 将TTA结果送GPT-5.4 review (继续用threadId `019cf1a8-3040-79c0-898b-fe61da2753b7`)
3. 如果TTA beats GNN on tail → 重新framing整个paper:
   - "Test-Time Graph Patching for Tail-Node Link Prediction"
   - Contribution: diagnostic + TTA strategies + QCNG作为base model
4. 用 `/paper-writing` pipeline写论文

### 如果TTA无效
- 考虑投workshop (diagnostic + gated fusion作为主要贡献)
- 或pivot到完全不同的方向 (如graph foundation model for tail LP)

---

## 7. 关键技术细节

### Degree-Adaptive Gated Predictor (核心创新)
```
score = gate * cn_score + (1-gate) * endpoint_score
```
- `endpoint_score = MLP([z_u || z_v || z_u*z_v])` — 不依赖CN，适合tail
- `cn_score = MLP([z_u || z_v || attn_agg(CNs)])` — 利用CN，适合head
- `gate = sigmoid(MLP([z_u || z_v || cn_count || cn_norm]))` — 自动切换
- 这个设计是目前最稳定的贡献，所有数据集都有效

### CrossAttention CN Generator
```
pseudo_cns = CrossAttn(query_tokens, [context || nb_u || nb_v])
context = MLP([z_u || z_v || z_u*z_v || z_u-z_v])
```
- 3个learnable query tokens → 3个pseudo-CN embeddings
- 在Cora CN=0上: 0.295 (no gen) → 0.342 (+16%)
- 在CiteSeer上效果微弱

### Evaluation Protocol
- **Metrics**: MRR, Hits@10, Hits@50
- **分组**: tail (deg ≤ 25th percentile), mid, head (deg > 75th percentile)
- **CN分组**: cn=0, cn=1-2, cn>2
- **负样本**: Planetoid: 100 random negatives per positive; OGB: 官方negatives
- **种子**: 42, 123, 456 (3 seeds)

---

## 8. 文献参考 (已调研)

| Paper | Venue | 与我们的关系 |
|-------|-------|-------------|
| LTLP | KDD 2024 | 最近竞争对手, 无官方代码, 我们重实现了 |
| NCNC | ICLR 2024 | CN completion方法, 官方代码在 `ncnc_official/` |
| Tail-GNN | KDD 2021 | 首个tail node GNN, 但仅做node classification |
| GraphPatcher | NeurIPS 2024 | Test-time aug for node classification (非LP) |
| KG-Mixup | WWW 2023 | KG embedding mixup for low-degree entities |
| SAILOR | 2023 | 结构增强for tail nodes |
| SpotTarget | Amazon 2024 | Target-link exclusion, 15x accuracy in sparse graphs |
| AWARE | PNAS 2025 | Degree-aware training & evaluation for LP |
| SAug | ACM TIST 2025 | PageRank-based selective augmentation |

---

## 9. 环境与依赖

```bash
# Conda环境
conda activate research  # Python 3.10 + PyTorch 2.5.1+cu121

# 关键包
torch==2.5.1+cu121
torch_geometric  # PyG
torch-sparse, torch-scatter, torch-cluster
ogb==1.3.6
networkx==3.4.2
numpy, scipy, scikit-learn
```

---

## 10. Tmux Sessions (可能已过期)

```bash
tmux ls  # 查看活跃session
# 历史session名: pilot1, pilot2, experiments, exp_v2, exp_v3, ablation,
#                final_exp, gentest, gen_citeseer, v3_compare
```

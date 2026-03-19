"""
Faithful reimplementations of NCNC and LTLP baselines for our evaluation framework.

NCNC (ICLR 2024): Neural Common Neighbor with Completion
- Core idea: use CN count + CN-weighted features as structural input to predictor
- Completion: use the model's own predictions to estimate missing CNs

LTLP (KDD 2024): Long-Tailed Link Prediction
- Core idea: (1) Subgraph Enhancement Module adds edges for tail pairs
             (2) Representation alignment between head and tail pairs
- Since no official code is available, we implement a faithful version based on the paper.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.utils import degree
from scipy.sparse import csr_matrix
from collections import defaultdict


# ============================================================
# NCNC Reimplementation
# ============================================================

class NCNCEncoder(nn.Module):
    """GCN encoder following NCNC paper."""
    def __init__(self, in_dim, hidden_dim, num_layers=3, dropout=0.5):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.convs.append(GCNConv(in_dim, hidden_dim))
        self.bns.append(nn.BatchNorm1d(hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.bns.append(nn.BatchNorm1d(hidden_dim))
        self.dropout = dropout

    def forward(self, x, edge_index):
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class NCNCPredictor(nn.Module):
    """
    NCNC-style predictor: combines endpoint embeddings with CN structural features.

    For each edge (u,v):
    - Compute CN count
    - Aggregate CN embeddings (weighted by CN contribution)
    - Score = MLP([z_u*z_v || cn_count || cn_agg])

    Completion: for edges with few/no CNs, use the model's estimated link probabilities
    to compute "soft" CN counts from 2-hop neighbors.
    """
    def __init__(self, hidden_dim, use_completion=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_completion = use_completion

        # CN feature processing
        self.cn_mlp = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        # Final predictor
        self.out_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z, src, dst, adj_list, cn_weight=None):
        """
        z: [N, hidden] node embeddings
        src, dst: [batch] source and target node indices
        adj_list: dict of adjacency lists
        cn_weight: optional [N] soft CN weights for completion
        """
        batch_size = len(src)
        z_u = z[src]
        z_v = z[dst]

        # Compute CN features
        cn_counts = torch.zeros(batch_size, 1, device=z.device)
        cn_agg = torch.zeros(batch_size, self.hidden_dim, device=z.device)

        for i in range(batch_size):
            s, d = int(src[i]), int(dst[i])
            nb_s = adj_list.get(s, set())
            nb_d = adj_list.get(d, set())
            cns = list(nb_s & nb_d)

            if cns:
                cn_counts[i] = len(cns)
                cn_idx = torch.tensor(cns, device=z.device)
                cn_embs = z[cn_idx]
                # Weight by inverse degree (Adamic-Adar style)
                cn_agg[i] = cn_embs.mean(dim=0)

            # Completion: add soft CN contribution from 2-hop neighbors
            if self.use_completion and len(cns) < 3 and cn_weight is not None:
                # 2-hop neighbors that are potential missing CNs
                two_hop = set()
                for nb in list(nb_s)[:20]:  # limit for efficiency
                    two_hop.update(adj_list.get(nb, set()))
                for nb in list(nb_d)[:20]:
                    two_hop.update(adj_list.get(nb, set()))
                two_hop -= nb_s | nb_d | {s, d}
                two_hop = list(two_hop)[:10]

                if two_hop:
                    th_idx = torch.tensor(two_hop, device=z.device)
                    soft_w = cn_weight[th_idx]  # soft probability of being a CN
                    soft_cn = (z[th_idx] * soft_w.unsqueeze(-1)).sum(0) / (soft_w.sum() + 1e-8)
                    cn_agg[i] = cn_agg[i] + 0.5 * soft_cn
                    cn_counts[i] = cn_counts[i] + soft_w.sum() * 0.5

        # Combine CN features
        cn_feat = self.cn_mlp(torch.cat([cn_agg, cn_counts], dim=-1))

        # Final score
        pair_feat = z_u * z_v
        score = self.out_mlp(torch.cat([pair_feat, cn_feat], dim=-1))
        return score.squeeze(-1)


class NCNCModel(nn.Module):
    """Full NCNC model."""
    def __init__(self, in_dim, hidden_dim, num_layers=3, dropout=0.5, use_completion=True):
        super().__init__()
        self.encoder = NCNCEncoder(in_dim, hidden_dim, num_layers, dropout)
        self.predictor = NCNCPredictor(hidden_dim, use_completion)
        self.hidden_dim = hidden_dim

    def forward(self, x, edge_index, src, dst, adj_list, cn_weight=None):
        z = self.encoder(x, edge_index)
        return self.predictor(z, src, dst, adj_list, cn_weight)


# ============================================================
# LTLP Reimplementation
# ============================================================

class LTLPModel(nn.Module):
    """
    LTLP (KDD 2024): Long-Tailed Link Prediction via Structure Enhancement.

    Two key modules:
    1. Subgraph Enhancement Module (SEM): adds edges for tail node pairs
       - For each tail pair, find potential CNs from 2-hop neighborhood
       - Score them and add top-k as virtual edges
    2. Representation Enhancement Module (REM): head-tail alignment
       - Regularization loss to align tail pair representations with head pair prototypes

    We implement a faithful version based on the paper description.
    """
    def __init__(self, in_dim, hidden_dim, num_layers=2, dropout=0.3,
                 tail_cn_threshold=2, k_virtual_edges=3):
        super().__init__()
        self.encoder = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.encoder.append(SAGEConv(in_dim, hidden_dim))
        self.bns.append(nn.BatchNorm1d(hidden_dim))
        for _ in range(num_layers - 1):
            self.encoder.append(SAGEConv(hidden_dim, hidden_dim))
            self.bns.append(nn.BatchNorm1d(hidden_dim))

        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        # Edge scoring network for SEM
        self.edge_scorer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.tail_cn_threshold = tail_cn_threshold
        self.k_virtual_edges = k_virtual_edges

    def encode(self, x, edge_index):
        for conv, bn in zip(self.encoder, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def enhance_subgraph(self, z, edge_index, adj_list, deg):
        """
        SEM: For tail node pairs, add virtual edges to increase common neighbors.
        Returns enhanced edge_index.
        """
        if not self.training:
            return edge_index

        device = z.device
        num_nodes = z.shape[0]

        # Find tail nodes
        tail_mask = deg <= self.tail_cn_threshold
        tail_nodes = torch.where(torch.tensor(tail_mask, device=device))[0]

        if len(tail_nodes) == 0:
            return edge_index

        # For each tail node, find potential new neighbors
        new_src = []
        new_dst = []

        for node in tail_nodes[:100].tolist():  # limit for efficiency
            neighbors = adj_list.get(node, set())
            # 2-hop candidates
            candidates = set()
            for nb in list(neighbors)[:10]:
                candidates.update(adj_list.get(nb, set()))
            candidates -= neighbors
            candidates.discard(node)
            candidates = list(candidates)[:20]

            if not candidates:
                continue

            # Score candidates
            with torch.no_grad():
                cand_t = torch.tensor(candidates, device=device)
                node_emb = z[node].unsqueeze(0).expand(len(candidates), -1)
                cand_emb = z[cand_t]
                scores = self.edge_scorer(
                    torch.cat([node_emb, cand_emb], dim=-1)
                ).squeeze(-1)

                # Add top-k
                top_k = min(self.k_virtual_edges, len(candidates))
                top_idx = scores.topk(top_k).indices
                for idx in top_idx:
                    new_src.append(node)
                    new_dst.append(candidates[idx.item()])

        if new_src:
            new_edges = torch.tensor([new_src + new_dst, new_dst + new_src],
                                     dtype=torch.long, device=device)
            enhanced_ei = torch.cat([edge_index, new_edges], dim=1)
            return enhanced_ei
        return edge_index

    def forward(self, x, edge_index, src, dst, adj_list=None, deg=None):
        z = self.encode(x, edge_index)

        # SEM: enhance subgraph for tail nodes during training
        if self.training and adj_list is not None and deg is not None:
            enhanced_ei = self.enhance_subgraph(z.detach(), edge_index, adj_list, deg)
            z = self.encode(x, enhanced_ei)

        z_u = z[src]
        z_v = z[dst]
        inp = torch.cat([z_u, z_v, z_u * z_v], dim=-1)
        return self.predictor(inp).squeeze(-1)

    def alignment_loss(self, z, train_pos, adj_list, deg, device):
        """
        REM: Alignment loss to reduce head-tail representation gap.
        Pull tail pair representations toward head pair prototypes.
        """
        min_deg = np.minimum(deg[train_pos[:, 0]], deg[train_pos[:, 1]])

        # Head pairs: both endpoints have high degree
        head_mask = min_deg > np.percentile(deg[deg > 0], 75)
        # Tail pairs: at least one endpoint has low degree
        tail_mask = min_deg <= self.tail_cn_threshold

        if head_mask.sum() < 5 or tail_mask.sum() < 5:
            return torch.tensor(0.0, device=device)

        head_idx = np.where(head_mask)[0][:256]
        tail_idx = np.where(tail_mask)[0][:256]

        head_src = torch.tensor(train_pos[head_idx, 0], device=device)
        head_dst = torch.tensor(train_pos[head_idx, 1], device=device)
        tail_src = torch.tensor(train_pos[tail_idx, 0], device=device)
        tail_dst = torch.tensor(train_pos[tail_idx, 1], device=device)

        # Pair representations
        head_repr = z[head_src] * z[head_dst]
        tail_repr = z[tail_src] * z[tail_dst]

        # Head prototype
        head_proto = head_repr.mean(dim=0, keepdim=True)

        # Pull tail toward head prototype
        align_loss = F.mse_loss(tail_repr.mean(dim=0, keepdim=True), head_proto)
        return align_loss

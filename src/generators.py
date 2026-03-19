"""
Stronger Generator Architectures for QCNG.

Key insight: 59-73% of training edges have ZERO common neighbors.
The old reconstruction-based generator can only learn from the minority with CNs.
New generators are trained end-to-end with LP loss + contrastive objectives.

Three variants:
1. SubgraphTransformerGenerator: full attention over k-hop subgraph
2. ContrastiveGenerator: trained to maximize LP margin, not reconstruct CNs
3. TwoHopMiningGenerator: explicitly mines 2-hop neighbors as candidate pseudo-CNs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import defaultdict


class SubgraphTransformerGenerator(nn.Module):
    """
    Generates pseudo-CNs by processing the local subgraph around (u,v)
    with a Transformer encoder. Attends over ALL neighbors of both endpoints
    (not just common ones), then produces k pseudo-CN embeddings.

    Key advantage: can learn from edges with ZERO common neighbors by
    attending to the full local context.
    """

    def __init__(self, hidden_dim, k_pseudo_cn, n_heads=4, max_neighbors=15):
        super().__init__()
        self.k = k_pseudo_cn
        self.hidden_dim = hidden_dim
        self.max_neighbors = max_neighbors

        # Positional/role embeddings for nodes in the subgraph
        # 0=source, 1=target, 2=source_neighbor, 3=target_neighbor, 4=common_neighbor
        self.role_emb = nn.Embedding(5, hidden_dim)

        # Transformer encoder for subgraph processing
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # Learnable query tokens
        self.query_tokens = nn.Parameter(torch.randn(k_pseudo_cn, hidden_dim) * 0.02)

        # Cross-attention: queries attend to transformer output
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=n_heads,
            dropout=0.1, batch_first=True
        )

        # Output projection
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.diversity_weight = 0.1

    def forward(self, z_u, z_v, z_neighbors_u=None, z_neighbors_v=None,
                neighbor_roles_u=None, neighbor_roles_v=None):
        """
        z_u, z_v: [batch, hidden]
        z_neighbors_u: [batch, max_nb, hidden]
        z_neighbors_v: [batch, max_nb, hidden]
        """
        batch_size = z_u.shape[0]
        device = z_u.device

        # Build subgraph token sequence: [src, tgt, nb_u_1, ..., nb_v_1, ...]
        tokens = [z_u.unsqueeze(1) + self.role_emb(torch.zeros(batch_size, 1, dtype=torch.long, device=device)),
                  z_v.unsqueeze(1) + self.role_emb(torch.ones(batch_size, 1, dtype=torch.long, device=device))]

        if z_neighbors_u is not None:
            role_u = torch.full((batch_size, z_neighbors_u.shape[1]), 2, dtype=torch.long, device=device)
            tokens.append(z_neighbors_u + self.role_emb(role_u))

        if z_neighbors_v is not None:
            role_v = torch.full((batch_size, z_neighbors_v.shape[1]), 3, dtype=torch.long, device=device)
            tokens.append(z_neighbors_v + self.role_emb(role_v))

        subgraph_tokens = torch.cat(tokens, dim=1)  # [batch, 2+nb_u+nb_v, hidden]

        # Process with transformer
        encoded = self.transformer(subgraph_tokens)  # [batch, seq_len, hidden]

        # Cross-attention: query tokens attend to encoded subgraph
        queries = self.query_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        pseudo_cns, _ = self.cross_attn(queries, encoded, encoded)

        # Output projection
        pseudo_cns = self.out_proj(pseudo_cns)

        return pseudo_cns

    def diversity_loss(self, pseudo_cns):
        norm = F.normalize(pseudo_cns, dim=-1)
        sim = torch.bmm(norm, norm.transpose(1, 2))
        eye = torch.eye(self.k, device=sim.device).unsqueeze(0)
        return (sim * (1 - eye)).abs().mean() * self.diversity_weight


class TwoHopMiningGenerator(nn.Module):
    """
    Explicitly mines 2-hop neighbors as candidate pseudo-CNs.

    For each edge (u,v):
    1. Collect 2-hop neighbors (neighbors of neighbors that aren't direct neighbors)
    2. Score each candidate as a potential "missing CN" using attention
    3. Produce k pseudo-CN embeddings as weighted combinations of candidates

    Key advantage: produces pseudo-CNs that are grounded in actual graph nodes,
    not arbitrary embeddings. More interpretable and structurally meaningful.
    """

    def __init__(self, hidden_dim, k_pseudo_cn, n_heads=4, max_candidates=20):
        super().__init__()
        self.k = k_pseudo_cn
        self.hidden_dim = hidden_dim
        self.max_candidates = max_candidates

        # Scoring network: how likely is each candidate to be a missing CN?
        self.candidate_scorer = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )

        # Query-conditioned selection
        self.query_proj = nn.Linear(hidden_dim * 2, hidden_dim)

        # Mixing network: produce k pseudo-CNs from top candidates
        self.mix_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=n_heads,
            dropout=0.1, batch_first=True
        )
        self.mix_queries = nn.Parameter(torch.randn(k_pseudo_cn, hidden_dim) * 0.02)

        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.diversity_weight = 0.1

    def forward(self, z_u, z_v, z_candidates, candidate_mask=None):
        """
        z_u, z_v: [batch, hidden]
        z_candidates: [batch, max_cand, hidden] — 2-hop neighbor embeddings
        candidate_mask: [batch, max_cand] — True for valid candidates
        """
        batch_size = z_u.shape[0]
        device = z_u.device

        if z_candidates.shape[1] == 0:
            return torch.zeros(batch_size, self.k, self.hidden_dim, device=device)

        # Score each candidate
        query_ctx = self.query_proj(torch.cat([z_u, z_v], dim=-1))  # [batch, hidden]
        query_expanded = query_ctx.unsqueeze(1).expand_as(z_candidates)
        score_inp = torch.cat([z_candidates, query_expanded, z_candidates * query_expanded], dim=-1)
        scores = self.candidate_scorer(score_inp).squeeze(-1)  # [batch, max_cand]

        # Mask invalid candidates
        if candidate_mask is not None:
            scores = scores.masked_fill(~candidate_mask, float('-inf'))

        # Soft selection weights
        weights = F.softmax(scores, dim=-1)  # [batch, max_cand]

        # Weighted candidates as key-value for cross-attention
        weighted_cands = z_candidates * weights.unsqueeze(-1)

        # Generate k pseudo-CNs via cross-attention over weighted candidates
        queries = self.mix_queries.unsqueeze(0).expand(batch_size, -1, -1)

        key_padding = ~candidate_mask if candidate_mask is not None else None
        pseudo_cns, _ = self.mix_attn(queries, z_candidates, weighted_cands,
                                       key_padding_mask=key_padding)

        pseudo_cns = self.out_proj(pseudo_cns)
        return pseudo_cns

    def diversity_loss(self, pseudo_cns):
        norm = F.normalize(pseudo_cns, dim=-1)
        sim = torch.bmm(norm, norm.transpose(1, 2))
        eye = torch.eye(self.k, device=sim.device).unsqueeze(0)
        return (sim * (1 - eye)).abs().mean() * self.diversity_weight


class ContrastiveGenerator(nn.Module):
    """
    Generator trained with contrastive objective: generated pseudo-CNs should
    make positive edges score HIGHER and negative edges score LOWER.

    No reconstruction loss at all — purely LP-driven generation.
    Uses the same cross-attention architecture but with hard negative mining
    and margin-based contrastive loss.
    """

    def __init__(self, hidden_dim, k_pseudo_cn, n_heads=4):
        super().__init__()
        self.k = k_pseudo_cn
        self.hidden_dim = hidden_dim

        # Context encoding
        self.context_proj = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )

        # Learnable query tokens
        self.query_tokens = nn.Parameter(torch.randn(k_pseudo_cn, hidden_dim) * 0.02)

        # Cross-attention
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=n_heads,
            dropout=0.1, batch_first=True
        )

        # Conditional refinement: refine based on local neighborhood stats
        self.refine = nn.Sequential(
            nn.Linear(hidden_dim + 4, hidden_dim),  # +4 for deg_u, deg_v, cn_count, density
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.diversity_weight = 0.1

    def forward(self, z_u, z_v, z_neighbors_u=None, z_neighbors_v=None,
                local_stats=None):
        """
        z_u, z_v: [batch, hidden]
        z_neighbors_u/v: [batch, max_nb, hidden] or None
        local_stats: [batch, 4] — (deg_u, deg_v, cn_count, local_density) or None
        """
        batch_size = z_u.shape[0]
        device = z_u.device

        # Build context
        ctx = torch.cat([z_u, z_v, z_u * z_v, z_u - z_v], dim=-1)
        ctx = self.context_proj(ctx)  # [batch, hidden]

        # Key-value: context + neighbor embeddings
        kv = [ctx.unsqueeze(1)]
        if z_neighbors_u is not None:
            kv.append(z_neighbors_u)
        if z_neighbors_v is not None:
            kv.append(z_neighbors_v)
        kv = torch.cat(kv, dim=1)

        # Cross-attention
        queries = self.query_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        pseudo_cns, _ = self.cross_attn(queries, kv, kv)

        # Conditional refinement with local stats
        if local_stats is not None:
            stats_expanded = local_stats.unsqueeze(1).expand(-1, self.k, -1)
            refine_inp = torch.cat([pseudo_cns, stats_expanded], dim=-1)
            pseudo_cns = pseudo_cns + self.refine(refine_inp)

        pseudo_cns = self.out_proj(pseudo_cns)
        return pseudo_cns

    def diversity_loss(self, pseudo_cns):
        norm = F.normalize(pseudo_cns, dim=-1)
        sim = torch.bmm(norm, norm.transpose(1, 2))
        eye = torch.eye(self.k, device=sim.device).unsqueeze(0)
        return (sim * (1 - eye)).abs().mean() * self.diversity_weight

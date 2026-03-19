"""
QCNG: Query-Conditioned Common-Neighbor Generator for Tail-Node Link Prediction
================================================================================
Core modules:
  1. GNNEncoder — encodes node features + structure into embeddings
  2. CNGenerator — given (z_u, z_v), generates k pseudo-CN embeddings using
     cross-attention over both ego-nets
  3. CNAwareLinkPredictor — scores (u, v) using endpoint embeddings + aggregated
     real/pseudo CN embeddings
  4. Full pipeline: train encoder+predictor, then train generator, then fine-tune end-to-end
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv
from torch_geometric.utils import k_hop_subgraph, degree


class GNNEncoder(nn.Module):
    """Multi-layer GNN encoder with batch norm and skip connections."""

    def __init__(self, in_dim, hidden_dim, num_layers=2, gnn_type='sage', dropout=0.3):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        GNNLayer = {'gcn': GCNConv, 'sage': SAGEConv, 'gat': GATConv}[gnn_type]

        self.convs.append(GNNLayer(in_dim, hidden_dim))
        self.bns.append(nn.BatchNorm1d(hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(GNNLayer(hidden_dim, hidden_dim))
            self.bns.append(nn.BatchNorm1d(hidden_dim))

    def forward(self, x, edge_index):
        for i in range(self.num_layers):
            x_res = x if (i > 0 and x.shape[-1] == self.convs[i].out_channels) else None
            x = self.convs[i](x, edge_index)
            x = self.bns[i](x)
            if x_res is not None:
                x = x + x_res
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class CrossAttentionCNGenerator(nn.Module):
    """
    Generate k pseudo-common-neighbor embeddings conditioned on both endpoints.

    Architecture:
      1. Concatenate [z_u, z_v, z_u*z_v, z_u-z_v] as query context
      2. Use cross-attention over neighborhood embeddings (if available)
      3. Generate k pseudo-CN embeddings via learned projection

    For pairs with existing CNs, we can also attend over real CN embeddings
    to produce refinements.
    """

    def __init__(self, hidden_dim, k_pseudo_cn, n_heads=4):
        super().__init__()
        self.k = k_pseudo_cn
        self.hidden_dim = hidden_dim

        # Context encoder: [z_u || z_v || z_u*z_v || z_u-z_v] -> hidden
        self.context_proj = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        # Learnable query tokens for pseudo-CN generation
        self.query_tokens = nn.Parameter(torch.randn(k_pseudo_cn, hidden_dim) * 0.02)

        # Cross-attention: query tokens attend to context
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=n_heads,
            dropout=0.1, batch_first=True
        )

        # Output projection
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Diversity loss: encourage pseudo-CNs to be different from each other
        self.diversity_weight = 0.1

    def forward(self, z_u, z_v, z_neighbors_u=None, z_neighbors_v=None):
        """
        Args:
            z_u: [batch, hidden] — source node embeddings
            z_v: [batch, hidden] — target node embeddings
            z_neighbors_u: [batch, max_neighbors, hidden] or None
            z_neighbors_v: [batch, max_neighbors, hidden] or None
        Returns:
            pseudo_cns: [batch, k, hidden]
        """
        batch_size = z_u.shape[0]

        # Build context
        context = torch.cat([z_u, z_v, z_u * z_v, z_u - z_v], dim=-1)
        context = self.context_proj(context)  # [batch, hidden]

        # Build key-value sequence: context + neighbor embeddings (if available)
        kv_seq = [context.unsqueeze(1)]  # [batch, 1, hidden]

        if z_neighbors_u is not None:
            kv_seq.append(z_neighbors_u)
        if z_neighbors_v is not None:
            kv_seq.append(z_neighbors_v)

        kv = torch.cat(kv_seq, dim=1)  # [batch, 1+n_u+n_v, hidden]

        # Expand query tokens for the batch
        queries = self.query_tokens.unsqueeze(0).expand(batch_size, -1, -1)  # [batch, k, hidden]

        # Cross-attention
        pseudo_cns, _ = self.cross_attn(queries, kv, kv)  # [batch, k, hidden]

        # Output projection
        pseudo_cns = self.out_proj(pseudo_cns)

        return pseudo_cns

    def diversity_loss(self, pseudo_cns):
        """Encourage generated pseudo-CNs to be diverse."""
        # Cosine similarity between all pairs of pseudo-CNs
        norm = F.normalize(pseudo_cns, dim=-1)
        sim = torch.bmm(norm, norm.transpose(1, 2))  # [batch, k, k]
        # Mask diagonal
        eye = torch.eye(self.k, device=sim.device).unsqueeze(0)
        off_diag = sim * (1 - eye)
        return off_diag.abs().mean() * self.diversity_weight


class CNAwareLinkPredictor(nn.Module):
    """
    Link predictor with degree-adaptive fusion:
    - Endpoint branch: MLP([z_u || z_v || z_u*z_v])
    - CN branch: MLP([z_u || z_v || cn_agg])
    - Learned gate blends the two based on CN availability

    This ensures the model doesn't degrade when CNs are absent (tail nodes).
    """

    def __init__(self, hidden_dim, use_cn_attention=True):
        super().__init__()
        self.use_cn_attention = use_cn_attention
        self.hidden_dim = hidden_dim

        if use_cn_attention:
            self.cn_attn = nn.MultiheadAttention(
                embed_dim=hidden_dim, num_heads=4,
                dropout=0.1, batch_first=True
            )
            self.cn_query = nn.Linear(hidden_dim * 2, hidden_dim)

        # Endpoint-only branch (works well for tail nodes)
        self.endpoint_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
        )

        # CN-augmented branch (works well when CNs available)
        self.cn_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
        )

        # Learned gate: blends endpoint-only and CN-augmented scores
        # Input: [z_u || z_v || cn_count_feature || cn_agg_norm]
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, z_u, z_v, cn_embeddings, cn_mask=None):
        """
        Args:
            z_u: [batch, hidden]
            z_v: [batch, hidden]
            cn_embeddings: [batch, n_cn, hidden] — real + pseudo CNs
            cn_mask: [batch, n_cn] — True for valid CNs, False for padding
        Returns:
            scores: [batch]
        """
        # ---- Endpoint-only branch ----
        endpoint_inp = torch.cat([z_u, z_v, z_u * z_v], dim=-1)
        endpoint_score = self.endpoint_mlp(endpoint_inp).squeeze(-1)  # [batch]

        # ---- CN-augmented branch ----
        # Aggregate CN embeddings
        has_any_cn = cn_mask.any(dim=1).any() if cn_mask is not None else cn_embeddings.shape[1] > 0
        if self.use_cn_attention and cn_embeddings.shape[1] > 0 and has_any_cn:
            query = self.cn_query(torch.cat([z_u, z_v], dim=-1)).unsqueeze(1)
            if cn_mask is not None:
                key_padding_mask = ~cn_mask
                all_masked = ~cn_mask.any(dim=1)
                if all_masked.any():
                    key_padding_mask = key_padding_mask.clone()
                    key_padding_mask[all_masked, 0] = False
            else:
                key_padding_mask = None
                all_masked = torch.zeros(z_u.shape[0], dtype=torch.bool, device=z_u.device)
            cn_agg, _ = self.cn_attn(
                query, cn_embeddings, cn_embeddings,
                key_padding_mask=key_padding_mask
            )
            cn_agg = cn_agg.squeeze(1)
            if cn_mask is not None and all_masked.any():
                cn_agg[all_masked] = 0.0
        else:
            if cn_mask is not None:
                cn_embeddings = cn_embeddings * cn_mask.unsqueeze(-1).float()
                cn_agg = cn_embeddings.sum(1) / cn_mask.float().sum(1, keepdim=True).clamp(min=1)
            else:
                cn_agg = cn_embeddings.mean(1) if cn_embeddings.shape[1] > 0 else torch.zeros_like(z_u)
            all_masked = torch.ones(z_u.shape[0], dtype=torch.bool, device=z_u.device)

        cn_inp = torch.cat([z_u, z_v, cn_agg], dim=-1)
        cn_score = self.cn_mlp(cn_inp).squeeze(-1)  # [batch]

        # ---- Learned gate ----
        # CN availability features
        if cn_mask is not None:
            cn_count = cn_mask.float().sum(dim=1, keepdim=True)  # [batch, 1]
        else:
            cn_count = torch.ones(z_u.shape[0], 1, device=z_u.device) * cn_embeddings.shape[1]
        cn_agg_norm = cn_agg.norm(dim=-1, keepdim=True)  # [batch, 1]

        gate_inp = torch.cat([z_u, z_v, cn_count, cn_agg_norm], dim=-1)
        gate = self.gate(gate_inp).squeeze(-1)  # [batch] in [0, 1]

        # Blend: gate=1 → CN branch, gate=0 → endpoint branch
        score = gate * cn_score + (1 - gate) * endpoint_score
        return score


class QCNG(nn.Module):
    """
    Full QCNG model combining encoder, generator, and predictor.
    """

    def __init__(self, in_dim, hidden_dim, k_pseudo_cn=3, gnn_type='sage',
                 num_layers=2, dropout=0.3, n_heads=4):
        super().__init__()
        self.encoder = GNNEncoder(in_dim, hidden_dim, num_layers, gnn_type, dropout)
        self.generator = CrossAttentionCNGenerator(hidden_dim, k_pseudo_cn, n_heads)
        self.predictor = CNAwareLinkPredictor(hidden_dim, use_cn_attention=True)
        self.hidden_dim = hidden_dim
        self.k_pseudo_cn = k_pseudo_cn

    def encode(self, x, edge_index):
        return self.encoder(x, edge_index)

    def generate_pseudo_cns(self, z, src, dst, adj_list=None, max_neighbors=10):
        """Generate pseudo-CNs for given edges."""
        z_u = z[src]
        z_v = z[dst]

        # Optionally gather neighbor embeddings
        z_nb_u = None
        z_nb_v = None
        if adj_list is not None:
            batch_size = len(src)
            z_nb_u = torch.zeros(batch_size, max_neighbors, self.hidden_dim, device=z.device)
            z_nb_v = torch.zeros(batch_size, max_neighbors, self.hidden_dim, device=z.device)
            for i in range(batch_size):
                u, v = src[i].item(), dst[i].item()
                nb_u = list(adj_list.get(u, set()))[:max_neighbors]
                nb_v = list(adj_list.get(v, set()))[:max_neighbors]
                if nb_u:
                    nb_u_t = torch.tensor(nb_u, device=z.device)
                    z_nb_u[i, :len(nb_u)] = z[nb_u_t]
                if nb_v:
                    nb_v_t = torch.tensor(nb_v, device=z.device)
                    z_nb_v[i, :len(nb_v)] = z[nb_v_t]

        pseudo_cns = self.generator(z_u, z_v, z_nb_u, z_nb_v)
        return pseudo_cns

    def predict(self, z, src, dst, pseudo_cns, real_cn_embs=None, real_cn_mask=None):
        """Score edges using endpoint embeddings + real/pseudo CNs."""
        z_u = z[src]
        z_v = z[dst]

        # Combine real + pseudo CNs
        if real_cn_embs is not None:
            all_cns = torch.cat([real_cn_embs, pseudo_cns], dim=1)
            if real_cn_mask is not None:
                pseudo_mask = torch.ones(pseudo_cns.shape[:2], dtype=torch.bool, device=z.device)
                all_mask = torch.cat([real_cn_mask, pseudo_mask], dim=1)
            else:
                all_mask = None
        else:
            all_cns = pseudo_cns
            all_mask = None

        return self.predictor(z_u, z_v, all_cns, all_mask)

    def forward(self, x, edge_index, src, dst, adj_list=None):
        """Full forward: encode → generate → predict."""
        z = self.encode(x, edge_index)
        pseudo_cns = self.generate_pseudo_cns(z, src, dst, adj_list)
        scores = self.predict(z, src, dst, pseudo_cns)
        return scores, pseudo_cns


class BaselineLinkPredictor(nn.Module):
    """Simple GNN + hadamard/MLP baseline for comparison."""

    def __init__(self, in_dim, hidden_dim, gnn_type='sage', num_layers=2, dropout=0.3):
        super().__init__()
        self.encoder = GNNEncoder(in_dim, hidden_dim, num_layers, gnn_type, dropout)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, edge_index, src, dst):
        z = self.encoder(x, edge_index)
        z_u, z_v = z[src], z[dst]
        inp = torch.cat([z_u * z_v, z_u + z_v], dim=-1)
        return self.mlp(inp).squeeze(-1)


class NCNBaseline(nn.Module):
    """
    Neural Common Neighbor baseline (simplified NCNC-style).
    Uses real CN embeddings aggregated via attention.
    """

    def __init__(self, in_dim, hidden_dim, gnn_type='sage', num_layers=2, dropout=0.3):
        super().__init__()
        self.encoder = GNNEncoder(in_dim, hidden_dim, num_layers, gnn_type, dropout)
        self.predictor = CNAwareLinkPredictor(hidden_dim, use_cn_attention=True)

    def forward(self, x, edge_index, src, dst, cn_embs, cn_mask=None):
        z = self.encoder(x, edge_index)
        return self.predictor(z[src], z[dst], cn_embs, cn_mask)

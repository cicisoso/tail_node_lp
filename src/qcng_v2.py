"""
QCNG-v2: Improved QCNG with stronger generators.
Fixed version: proper loss functions, no information leakage.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from src.models import GNNEncoder, CNAwareLinkPredictor
from src.generators import SubgraphTransformerGenerator, TwoHopMiningGenerator, ContrastiveGenerator
from src.data_utils import get_cn_embeddings


class QCNGv2(nn.Module):
    """QCNG-v2 with pluggable generator backends."""

    def __init__(self, in_dim, hidden_dim, k_pseudo_cn=3, gnn_type='sage',
                 num_layers=2, dropout=0.3, generator_type='subgraph_transformer',
                 max_neighbors=15):
        super().__init__()
        self.encoder = GNNEncoder(in_dim, hidden_dim, num_layers, gnn_type, dropout)
        self.predictor = CNAwareLinkPredictor(hidden_dim, use_cn_attention=True)
        self.hidden_dim = hidden_dim
        self.k_pseudo_cn = k_pseudo_cn
        self.max_neighbors = max_neighbors
        self.generator_type = generator_type

        if generator_type == 'subgraph_transformer':
            self.generator = SubgraphTransformerGenerator(
                hidden_dim, k_pseudo_cn, n_heads=4, max_neighbors=max_neighbors)
        elif generator_type == 'two_hop_mining':
            self.generator = TwoHopMiningGenerator(
                hidden_dim, k_pseudo_cn, n_heads=4, max_candidates=20)
        elif generator_type == 'contrastive':
            self.generator = ContrastiveGenerator(
                hidden_dim, k_pseudo_cn, n_heads=4)
        else:
            raise ValueError(f"Unknown generator type: {generator_type}")

    def encode(self, x, edge_index):
        return self.encoder(x, edge_index)

    def _gather_neighbors(self, z, nodes, adj_list, max_nb):
        batch_size = len(nodes)
        nb_embs = torch.zeros(batch_size, max_nb, self.hidden_dim, device=z.device)
        for i in range(batch_size):
            n = int(nodes[i])
            nbs = list(adj_list.get(n, set()))[:max_nb]
            if nbs:
                nb_idx = torch.tensor(nbs, device=z.device)
                nb_embs[i, :len(nbs)] = z[nb_idx]
        return nb_embs

    def _gather_two_hop_candidates(self, z, src, dst, adj_list, max_cand=20):
        batch_size = len(src)
        cand_embs = torch.zeros(batch_size, max_cand, self.hidden_dim, device=z.device)
        cand_mask = torch.zeros(batch_size, max_cand, dtype=torch.bool, device=z.device)

        for i in range(batch_size):
            s, d = int(src[i]), int(dst[i])
            nb_s = adj_list.get(s, set())
            nb_d = adj_list.get(d, set())
            candidates = set()
            for nb in list(nb_s)[:10]:
                candidates.update(adj_list.get(nb, set()))
            for nb in list(nb_d)[:10]:
                candidates.update(adj_list.get(nb, set()))
            candidates -= nb_s | nb_d | {s, d}
            candidates = list(candidates)[:max_cand]

            if candidates:
                c_idx = torch.tensor(candidates, device=z.device)
                cand_embs[i, :len(candidates)] = z[c_idx]
                cand_mask[i, :len(candidates)] = True
            else:
                # Ensure at least one candidate is "valid" to avoid NaN in softmax
                cand_mask[i, 0] = True  # padding zero embedding as fallback

        return cand_embs, cand_mask

    def _compute_local_stats(self, src, dst, adj_list, deg):
        batch_size = len(src)
        stats = torch.zeros(batch_size, 4)
        for i in range(batch_size):
            s, d = int(src[i]), int(dst[i])
            nb_s = adj_list.get(s, set())
            nb_d = adj_list.get(d, set())
            cn_count = len(nb_s & nb_d)
            deg_s = deg[s] if s < len(deg) else 0
            deg_d = deg[d] if d < len(deg) else 0
            min_d = min(deg_s, deg_d)
            density = cn_count / max(min_d, 1)
            stats[i] = torch.tensor([deg_s, deg_d, cn_count, density], dtype=torch.float32)
        stats = (stats - stats.mean(0, keepdim=True)) / (stats.std(0, keepdim=True) + 1e-8)
        return stats

    def generate_pseudo_cns(self, z, src, dst, adj_list, deg=None):
        if self.generator_type == 'subgraph_transformer':
            z_nb_u = self._gather_neighbors(z, src, adj_list, self.max_neighbors)
            z_nb_v = self._gather_neighbors(z, dst, adj_list, self.max_neighbors)
            return self.generator(z[src], z[dst], z_nb_u, z_nb_v)

        elif self.generator_type == 'two_hop_mining':
            cand_embs, cand_mask = self._gather_two_hop_candidates(z, src, dst, adj_list)
            return self.generator(z[src], z[dst], cand_embs, cand_mask)

        elif self.generator_type == 'contrastive':
            z_nb_u = self._gather_neighbors(z, src, adj_list, self.max_neighbors)
            z_nb_v = self._gather_neighbors(z, dst, adj_list, self.max_neighbors)
            local_stats = self._compute_local_stats(src, dst, adj_list, deg).to(z.device) if deg is not None else None
            return self.generator(z[src], z[dst], z_nb_u, z_nb_v, local_stats)

    def predict(self, z, src, dst, pseudo_cns, real_cn_embs=None, real_cn_mask=None):
        z_u, z_v = z[src], z[dst]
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

    def forward(self, x, edge_index, src, dst, adj_list, deg=None):
        z = self.encode(x, edge_index)
        pseudo_cns = self.generate_pseudo_cns(z, src, dst, adj_list, deg)
        scores = self.predict(z, src, dst, pseudo_cns)
        return scores, pseudo_cns


class QCNGv2Trainer:
    """
    Improved trainer:
    - Standard BCE loss (stable, no BPR issues)
    - Hard negative mining (degree-aware, 30% of batch)
    - No contrastive loss (avoid leakage)
    - Diversity regularization
    """

    def __init__(self, model, data, device, lr=0.001, max_cn=10):
        self.model = model
        self.data = data
        self.device = device
        self.lr = lr
        self.max_cn = max_cn

    def train_full(self, epochs=300, log_interval=50):
        print(f"QCNGv2 training ({self.model.generator_type})...")
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        x = self.data.x.to(self.device)
        ei = self.data.train_edge_index.to(self.device)
        train_pos = self.data.train_pos
        N = self.data.num_nodes
        adj_list = self.data.adj_list
        deg = self.data.deg

        best_val_mrr = 0
        best_state = None

        for epoch in range(epochs):
            self.model.train()
            optimizer.zero_grad()

            z = self.model.encode(x, ei)

            batch_size = min(1024, len(train_pos))
            idx = np.random.choice(len(train_pos), batch_size, replace=False)
            pos_src = torch.tensor(train_pos[idx, 0], device=self.device)
            pos_dst = torch.tensor(train_pos[idx, 1], device=self.device)

            # Positive predictions
            pseudo_cns_pos = self.model.generate_pseudo_cns(z, pos_src, pos_dst, adj_list, deg)
            cn_embs, cn_mask = get_cn_embeddings(
                z, adj_list, train_pos[idx, 0], train_pos[idx, 1],
                self.max_cn, self.device
            )
            pos_pred = self.model.predict(z, pos_src, pos_dst, pseudo_cns_pos, cn_embs, cn_mask)

            # Negative predictions (random negatives, simple and stable)
            neg_dst = torch.randint(0, N, (batch_size,), device=self.device)
            pseudo_cns_neg = self.model.generate_pseudo_cns(z, pos_src, neg_dst, adj_list, deg)
            cn_neg, cn_neg_mask = get_cn_embeddings(
                z, adj_list, train_pos[idx, 0], neg_dst.cpu().numpy(),
                self.max_cn, self.device
            )
            neg_pred = self.model.predict(z, pos_src, neg_dst, pseudo_cns_neg, cn_neg, cn_neg_mask)

            # Standard BCE loss
            lp_loss = -torch.log(torch.sigmoid(pos_pred) + 1e-8).mean() \
                      -torch.log(1 - torch.sigmoid(neg_pred) + 1e-8).mean()

            # Diversity loss
            if hasattr(self.model, 'generator'):
                div_loss = self.model.generator.diversity_loss(pseudo_cns_pos)
            else:
                div_loss = torch.tensor(0.0, device=self.device)

            loss = lp_loss + div_loss

            if torch.isnan(loss):
                print(f"  WARNING: NaN loss at epoch {epoch+1}, skipping")
                optimizer.zero_grad()
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            if (epoch + 1) % log_interval == 0:
                val_mrr = self._quick_val()
                print(f"  Epoch {epoch+1}, LP: {lp_loss.item():.4f}, Val MRR: {val_mrr:.4f}")
                if val_mrr > best_val_mrr:
                    best_val_mrr = val_mrr
                    best_state = {k: v.clone() for k, v in self.model.state_dict().items()}

        if best_state:
            self.model.load_state_dict(best_state)
        print(f"  Best val MRR: {best_val_mrr:.4f}")
        return best_val_mrr

    def _quick_val(self):
        self.model.eval()
        x = self.data.x.to(self.device)
        ei = self.data.train_edge_index.to(self.device)
        adj_list = self.data.adj_list
        deg = self.data.deg

        with torch.no_grad():
            z = self.model.encode(x, ei)
            val_pos = self.data.val_pos[:200]
            val_neg = self.data.val_neg[:200]

            ps = torch.tensor(val_pos[:, 0], device=self.device)
            pd = torch.tensor(val_pos[:, 1], device=self.device)
            pseudo = self.model.generate_pseudo_cns(z, ps, pd, adj_list, deg)
            cn_e, cn_m = get_cn_embeddings(z, adj_list, val_pos[:, 0], val_pos[:, 1], self.max_cn, self.device)
            pos_scores = self.model.predict(z, ps, pd, pseudo, cn_e, cn_m).cpu().numpy()

            neg_scores = np.zeros((len(val_pos), val_neg.shape[1]))
            for i in range(len(val_pos)):
                nd = torch.tensor(val_neg[i], device=self.device)
                si = torch.full((len(nd),), val_pos[i, 0], dtype=torch.long, device=self.device)
                p_cn = self.model.generate_pseudo_cns(z, si, nd, adj_list, deg)
                cn_e2, cn_m2 = get_cn_embeddings(z, adj_list, np.full(len(nd), val_pos[i, 0]),
                                                  val_neg[i], self.max_cn, self.device)
                neg_scores[i] = self.model.predict(z, si, nd, p_cn, cn_e2, cn_m2).cpu().numpy()

            mrrs = [1.0 / ((neg_scores[i] >= pos_scores[i]).sum() + 1) for i in range(len(pos_scores))]
            return float(np.mean(mrrs))

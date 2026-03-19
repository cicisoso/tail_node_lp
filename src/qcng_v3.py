"""
QCNG-v3: The key fix for tail performance.

Insight: On CiteSeer/PubMed, 68-73% of edges have CN=0. The generator can't learn
from CN reconstruction because there are no CNs to reconstruct. Instead, train the
generator with a FEATURE-BASED auxiliary task: for CN=0 pairs, the pseudo-CNs should
be similar to the most feature-similar 2-hop neighbors.

This gives the generator a learning signal even for CN=0 pairs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from src.models import GNNEncoder, CNAwareLinkPredictor, CrossAttentionCNGenerator
from src.data_utils import get_cn_embeddings


class QCNGv3(nn.Module):
    """
    QCNG-v3: Original architecture + feature-similarity auxiliary loss for CN=0 pairs.
    """

    def __init__(self, in_dim, hidden_dim, k_pseudo_cn=3, gnn_type='sage',
                 num_layers=2, dropout=0.3):
        super().__init__()
        self.encoder = GNNEncoder(in_dim, hidden_dim, num_layers, gnn_type, dropout)
        self.generator = CrossAttentionCNGenerator(hidden_dim, k_pseudo_cn, n_heads=4)
        self.predictor = CNAwareLinkPredictor(hidden_dim, use_cn_attention=True)
        self.hidden_dim = hidden_dim
        self.k_pseudo_cn = k_pseudo_cn

    def encode(self, x, edge_index):
        return self.encoder(x, edge_index)

    def generate_pseudo_cns(self, z, src, dst, adj_list=None, max_neighbors=10):
        z_u, z_v = z[src], z[dst]
        z_nb_u, z_nb_v = None, None
        if adj_list is not None:
            batch_size = len(src)
            z_nb_u = torch.zeros(batch_size, max_neighbors, self.hidden_dim, device=z.device)
            z_nb_v = torch.zeros(batch_size, max_neighbors, self.hidden_dim, device=z.device)
            for i in range(batch_size):
                u, v = src[i].item(), dst[i].item()
                nb_u = list(adj_list.get(u, set()))[:max_neighbors]
                nb_v = list(adj_list.get(v, set()))[:max_neighbors]
                if nb_u:
                    z_nb_u[i, :len(nb_u)] = z[torch.tensor(nb_u, device=z.device)]
                if nb_v:
                    z_nb_v[i, :len(nb_v)] = z[torch.tensor(nb_v, device=z.device)]
        return self.generator(z_u, z_v, z_nb_u, z_nb_v)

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


class QCNGv3Trainer:
    """
    Trainer with feature-similarity auxiliary loss for CN=0 pairs.

    For edges with CNs: standard LP loss (pseudo-CNs + real CNs)
    For edges with CN=0: LP loss + feature-similarity loss
      (pseudo-CNs should be similar to the most feature-similar 2-hop neighbors)
    """

    def __init__(self, model, data, device, lr=0.001, max_cn=10, feat_aux_weight=0.2):
        self.model = model
        self.data = data
        self.device = device
        self.lr = lr
        self.max_cn = max_cn
        self.feat_aux_weight = feat_aux_weight

        # Pre-compute CN=0 and CN>0 edge indices
        adj_list = data.adj_list
        train_pos = data.train_pos
        self.cn0_idx = []
        self.cn_pos_idx = []
        for i, (s, d) in enumerate(train_pos):
            cns = adj_list.get(int(s), set()) & adj_list.get(int(d), set())
            if len(cns) == 0:
                self.cn0_idx.append(i)
            else:
                self.cn_pos_idx.append(i)
        print(f"  CN=0 edges: {len(self.cn0_idx)}/{len(train_pos)} ({100*len(self.cn0_idx)/len(train_pos):.1f}%)")
        print(f"  CN>0 edges: {len(self.cn_pos_idx)}/{len(train_pos)}")

        # Pre-compute 2-hop feature-similar neighbors for CN=0 pairs
        self._precompute_feat_targets(data)

    def _precompute_feat_targets(self, data):
        """For each CN=0 edge, find the most feature-similar 2-hop neighbor."""
        adj_list = data.adj_list
        train_pos = data.train_pos
        x = data.x  # raw features

        self.feat_targets = {}  # idx -> list of top-k similar 2-hop node indices
        for idx in self.cn0_idx[:2000]:  # limit for efficiency
            s, d = int(train_pos[idx, 0]), int(train_pos[idx, 1])
            nb_s = adj_list.get(s, set())
            nb_d = adj_list.get(d, set())

            # 2-hop candidates
            two_hop = set()
            for nb in list(nb_s)[:10]:
                two_hop.update(adj_list.get(nb, set()))
            for nb in list(nb_d)[:10]:
                two_hop.update(adj_list.get(nb, set()))
            two_hop -= nb_s | nb_d | {s, d}
            two_hop = list(two_hop)[:20]

            if two_hop:
                # Score by feature similarity to midpoint of (u,v)
                midpoint = (x[s] + x[d]) / 2
                sims = F.cosine_similarity(x[two_hop], midpoint.unsqueeze(0), dim=-1)
                top_k = min(3, len(two_hop))
                top_idx = sims.topk(top_k).indices
                self.feat_targets[idx] = [two_hop[j] for j in top_idx.tolist()]

    def train_full(self, epochs=300, log_interval=50):
        print("QCNGv3 training (LP + feature-similarity aux)...")
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        x = self.data.x.to(self.device)
        ei = self.data.train_edge_index.to(self.device)
        train_pos = self.data.train_pos
        N = self.data.num_nodes
        adj_list = self.data.adj_list

        best_val_mrr = 0
        best_state = None

        for epoch in range(epochs):
            self.model.train()
            optimizer.zero_grad()

            z = self.model.encode(x, ei)

            # ---- Standard LP loss ----
            batch_size = min(1024, len(train_pos))
            idx = np.random.choice(len(train_pos), batch_size, replace=False)
            pos_src = torch.tensor(train_pos[idx, 0], device=self.device)
            pos_dst = torch.tensor(train_pos[idx, 1], device=self.device)

            pseudo_cns = self.model.generate_pseudo_cns(z, pos_src, pos_dst, adj_list)
            cn_embs, cn_mask = get_cn_embeddings(
                z, adj_list, train_pos[idx, 0], train_pos[idx, 1],
                self.max_cn, self.device
            )
            pos_pred = self.model.predict(z, pos_src, pos_dst, pseudo_cns, cn_embs, cn_mask)

            neg_dst = torch.randint(0, N, (batch_size,), device=self.device)
            pseudo_neg = self.model.generate_pseudo_cns(z, pos_src, neg_dst, adj_list)
            cn_neg, cn_neg_m = get_cn_embeddings(
                z, adj_list, train_pos[idx, 0], neg_dst.cpu().numpy(),
                self.max_cn, self.device
            )
            neg_pred = self.model.predict(z, pos_src, neg_dst, pseudo_neg, cn_neg, cn_neg_m)

            lp_loss = -torch.log(torch.sigmoid(pos_pred) + 1e-8).mean() \
                      -torch.log(1 - torch.sigmoid(neg_pred) + 1e-8).mean()

            # ---- Feature-similarity auxiliary loss for CN=0 pairs ----
            feat_loss = torch.tensor(0.0, device=self.device)
            if self.feat_aux_weight > 0 and len(self.feat_targets) > 0:
                # Sample CN=0 pairs that have feature targets
                valid_cn0 = [i for i in self.cn0_idx if i in self.feat_targets]
                if len(valid_cn0) > 0:
                    feat_batch = min(256, len(valid_cn0))
                    feat_idx = np.random.choice(valid_cn0, feat_batch, replace=False)

                    f_src = torch.tensor(train_pos[feat_idx, 0], device=self.device)
                    f_dst = torch.tensor(train_pos[feat_idx, 1], device=self.device)
                    f_pseudo = self.model.generate_pseudo_cns(z, f_src, f_dst, adj_list)

                    # Target: embeddings of feature-similar 2-hop neighbors
                    targets = []
                    for fi in feat_idx:
                        t_nodes = self.feat_targets[fi]
                        t_idx = torch.tensor(t_nodes, device=self.device)
                        targets.append(z[t_idx].mean(0))
                    target_emb = torch.stack(targets)  # [feat_batch, hidden]

                    # Loss: at least one pseudo-CN should be similar to the target
                    sim = F.cosine_similarity(
                        f_pseudo, target_emb.unsqueeze(1).expand_as(f_pseudo), dim=-1
                    )  # [feat_batch, k]
                    feat_loss = 1 - sim.max(dim=1).values.mean()

            # ---- Diversity loss ----
            div_loss = self.model.generator.diversity_loss(pseudo_cns)

            loss = lp_loss + self.feat_aux_weight * feat_loss + div_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            if (epoch + 1) % log_interval == 0:
                val_mrr = self._quick_val()
                print(f"  Epoch {epoch+1}, LP: {lp_loss.item():.4f}, "
                      f"Feat: {feat_loss.item():.4f}, Val MRR: {val_mrr:.4f}")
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

        with torch.no_grad():
            z = self.model.encode(x, ei)
            val_pos = self.data.val_pos[:200]
            val_neg = self.data.val_neg[:200]

            ps = torch.tensor(val_pos[:, 0], device=self.device)
            pd = torch.tensor(val_pos[:, 1], device=self.device)
            pseudo = self.model.generate_pseudo_cns(z, ps, pd, adj_list)
            cn_e, cn_m = get_cn_embeddings(z, adj_list, val_pos[:, 0], val_pos[:, 1], self.max_cn, self.device)
            pos_scores = self.model.predict(z, ps, pd, pseudo, cn_e, cn_m).cpu().numpy()

            neg_scores = np.zeros((len(val_pos), val_neg.shape[1]))
            for i in range(len(val_pos)):
                nd = torch.tensor(val_neg[i], device=self.device)
                si = torch.full((len(nd),), val_pos[i, 0], dtype=torch.long, device=self.device)
                p_cn = self.model.generate_pseudo_cns(z, si, nd, adj_list)
                cn_e2, cn_m2 = get_cn_embeddings(z, adj_list, np.full(len(nd), val_pos[i, 0]),
                                                  val_neg[i], self.max_cn, self.device)
                neg_scores[i] = self.model.predict(z, si, nd, p_cn, cn_e2, cn_m2).cpu().numpy()

            mrrs = [1.0 / ((neg_scores[i] >= pos_scores[i]).sum() + 1) for i in range(len(pos_scores))]
            return float(np.mean(mrrs))

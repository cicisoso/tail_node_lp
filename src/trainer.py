"""
Training utilities for QCNG and baselines.
Revised: Joint end-to-end training with auxiliary CN reconstruction loss.
"""

import numpy as np
import torch
import torch.nn.functional as F
from src.data_utils import get_cn_embeddings


class QCNGTrainer:
    """
    Joint end-to-end training for QCNG.
    Loss = LP_loss + lambda * CN_reconstruction_loss + mu * diversity_loss
    """

    def __init__(self, model, data, device, lr=0.001, max_cn=10,
                 recon_weight=0.5, div_weight=0.1):
        self.model = model
        self.data = data
        self.device = device
        self.lr = lr
        self.max_cn = max_cn
        self.recon_weight = recon_weight
        self.div_weight = div_weight

        # Cache pairs with common neighbors for reconstruction loss
        adj_list = data.adj_list
        self.pairs_with_cn = []
        for s, d in data.train_pos:
            nb_s = adj_list.get(int(s), set())
            nb_d = adj_list.get(int(d), set())
            cns = list(nb_s & nb_d)
            if len(cns) >= 1:
                self.pairs_with_cn.append((int(s), int(d), cns))
        print(f"  Training pairs with CNs: {len(self.pairs_with_cn)}/{len(data.train_pos)}")

    def train_full(self, epochs=300, log_interval=50):
        """Joint training of encoder + generator + predictor."""
        print("Joint end-to-end training...")
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=1e-5
        )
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

            # ---- LP loss ----
            batch_size = min(2048, len(train_pos))
            idx = np.random.choice(len(train_pos), batch_size, replace=False)
            pos_src = torch.tensor(train_pos[idx, 0], device=self.device)
            pos_dst = torch.tensor(train_pos[idx, 1], device=self.device)

            # Generate pseudo-CNs for positive edges
            pseudo_cns_pos = self.model.generate_pseudo_cns(z, pos_src, pos_dst, adj_list)

            # Get real CN embeddings
            cn_embs, cn_mask = get_cn_embeddings(
                z, adj_list, train_pos[idx, 0], train_pos[idx, 1],
                self.max_cn, self.device
            )

            pos_pred = self.model.predict(z, pos_src, pos_dst, pseudo_cns_pos, cn_embs, cn_mask)

            # Negative edges
            neg_dst = torch.randint(0, N, (batch_size,), device=self.device)
            pseudo_cns_neg = self.model.generate_pseudo_cns(z, pos_src, neg_dst, adj_list)
            cn_embs_neg, cn_mask_neg = get_cn_embeddings(
                z, adj_list, train_pos[idx, 0], neg_dst.cpu().numpy(),
                self.max_cn, self.device
            )
            neg_pred = self.model.predict(z, pos_src, neg_dst, pseudo_cns_neg, cn_embs_neg, cn_mask_neg)

            lp_loss = -torch.log(torch.sigmoid(pos_pred) + 1e-8).mean() \
                      -torch.log(1 - torch.sigmoid(neg_pred) + 1e-8).mean()

            # ---- CN reconstruction loss ----
            recon_loss = torch.tensor(0.0, device=self.device)
            if len(self.pairs_with_cn) > 0 and self.recon_weight > 0:
                recon_batch_size = min(256, len(self.pairs_with_cn))
                r_idx = np.random.choice(len(self.pairs_with_cn), recon_batch_size, replace=False)
                r_batch = [self.pairs_with_cn[i] for i in r_idx]

                r_src = torch.tensor([p[0] for p in r_batch], device=self.device)
                r_dst = torch.tensor([p[1] for p in r_batch], device=self.device)
                r_pseudo = self.model.generate_pseudo_cns(z, r_src, r_dst, adj_list)

                # Target: one random real CN per pair
                target_cn = torch.tensor(
                    [np.random.choice(p[2]) for p in r_batch], device=self.device
                )
                target_emb = z[target_cn].detach()  # detach target to avoid collapse

                # Cosine similarity matching (more stable than L2)
                target_expanded = target_emb.unsqueeze(1).expand_as(r_pseudo)
                cos_sim = F.cosine_similarity(r_pseudo, target_expanded, dim=-1)  # [batch, k]
                recon_loss = 1 - cos_sim.max(dim=1).values.mean()  # best match per pair

            # ---- Diversity loss ----
            if hasattr(self.model, 'generator') and pseudo_cns_pos.shape[1] > 0:
                div_loss = self.model.generator.diversity_loss(pseudo_cns_pos)
            else:
                div_loss = torch.tensor(0.0, device=self.device)

            # ---- Total loss ----
            loss = lp_loss + self.recon_weight * recon_loss + div_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            if (epoch + 1) % log_interval == 0:
                val_mrr = self._quick_val()
                print(f"  Epoch {epoch+1}, LP: {lp_loss.item():.4f}, "
                      f"Recon: {recon_loss.item():.4f}, Val MRR: {val_mrr:.4f}")
                if val_mrr > best_val_mrr:
                    best_val_mrr = val_mrr
                    best_state = {k: v.clone() for k, v in self.model.state_dict().items()}

        if best_state:
            self.model.load_state_dict(best_state)
        print(f"  Best val MRR: {best_val_mrr:.4f}")
        return best_val_mrr

    # Keep old method name for compatibility
    def phase1_warmup(self, epochs=100, log_interval=25):
        pass

    def phase2_generator(self, epochs=100, log_interval=25):
        pass

    def phase3_finetune(self, epochs=50, log_interval=25):
        pass

    def _quick_val(self):
        """Quick validation using full QCNG pipeline."""
        self.model.eval()
        x = self.data.x.to(self.device)
        ei = self.data.train_edge_index.to(self.device)
        adj_list = self.data.adj_list

        with torch.no_grad():
            z = self.model.encode(x, ei)

            val_pos = self.data.val_pos[:200]
            val_neg = self.data.val_neg[:200]

            pos_src = torch.tensor(val_pos[:, 0], device=self.device)
            pos_dst = torch.tensor(val_pos[:, 1], device=self.device)

            pseudo_cns = self.model.generate_pseudo_cns(z, pos_src, pos_dst, adj_list)
            cn_embs, cn_mask = get_cn_embeddings(
                z, adj_list, val_pos[:, 0], val_pos[:, 1],
                self.max_cn, self.device
            )
            pos_scores = self.model.predict(z, pos_src, pos_dst, pseudo_cns, cn_embs, cn_mask).cpu().numpy()

            neg_scores = np.zeros((len(val_pos), val_neg.shape[1]))
            for i in range(len(val_pos)):
                nd = torch.tensor(val_neg[i], device=self.device)
                si = torch.full((len(nd),), val_pos[i, 0], dtype=torch.long, device=self.device)
                p_cn = self.model.generate_pseudo_cns(z, si, nd, adj_list)
                cn_e, cn_m = get_cn_embeddings(
                    z, adj_list, np.full(len(nd), val_pos[i, 0]),
                    val_neg[i], self.max_cn, self.device
                )
                ns = self.model.predict(z, si, nd, p_cn, cn_e, cn_m).cpu().numpy()
                neg_scores[i] = ns

            mrrs = []
            for i in range(len(pos_scores)):
                rank = (neg_scores[i] >= pos_scores[i]).sum() + 1
                mrrs.append(1.0 / rank)
            return float(np.mean(mrrs))

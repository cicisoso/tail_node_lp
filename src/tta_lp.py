"""
Test-Time Augmentation for Link Prediction (TTA-LP)
=====================================================
Key insight: Tail node LP fails because of missing local evidence.
Instead of trying to learn a generator (which struggles on CN=0 pairs),
augment the graph AT INFERENCE TIME with virtual edges/nodes.

This is "test-time compute scaling" for graphs: spend extra inference
compute on hard (tail) pairs while leaving head pairs unchanged.

Three strategies:
1. VirtualWitness: Optimize a virtual node embedding that acts as a
   common neighbor for the query pair (u,v)
2. NeighborhoodBorrowing: Find structurally similar head node pairs
   and temporarily borrow their neighborhood structure
3. GreedyEdgeAug: Greedily add the highest-impact virtual edges
   from the 2-hop neighborhood

All strategies work with ANY frozen LP model — no retraining needed.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import defaultdict
import time


class VirtualWitness:
    """
    Strategy 1: For each tail pair (u,v), optimize a virtual witness
    node w* whose embedding maximizes the LP score.

    The witness creates an artificial common neighbor:
      - z_w is optimized so that the LP model, when it sees w as a CN
        of (u,v), produces a higher score.
      - Only applied to pairs with few/no common neighbors.

    This is gradient-free (uses perturbation-based optimization) to
    work with any frozen model.
    """

    def __init__(self, n_witnesses=2, n_steps=10, lr=0.1, noise_scale=0.01):
        self.n_witnesses = n_witnesses
        self.n_steps = n_steps
        self.lr = lr
        self.noise_scale = noise_scale

    def augment_score(self, model, z, src, dst, base_cn_embs, base_cn_mask,
                      device, max_cn=10):
        """
        For a batch of edges, optimize virtual witness embeddings to
        maximize the LP score.

        Returns: augmented scores [batch]
        """
        batch_size = len(src)
        hidden = z.shape[1]

        # Initialize witnesses from midpoint of (u,v) + noise
        z_u = z[src]  # [batch, hidden]
        z_v = z[dst]
        witnesses = ((z_u + z_v) / 2).detach().clone()  # [batch, hidden]
        witnesses = witnesses.unsqueeze(1).expand(-1, self.n_witnesses, -1).clone()
        # Add diversity noise
        witnesses += torch.randn_like(witnesses) * self.noise_scale

        best_scores = torch.full((batch_size,), -float('inf'), device=device)
        best_witnesses = witnesses.clone()

        for step in range(self.n_steps):
            # Try current witnesses as additional CNs
            aug_cn = torch.cat([base_cn_embs, witnesses], dim=1)
            w_mask = torch.ones(batch_size, self.n_witnesses, dtype=torch.bool, device=device)
            if base_cn_mask is not None:
                aug_mask = torch.cat([base_cn_mask, w_mask], dim=1)
            else:
                aug_mask = None

            with torch.no_grad():
                scores = model.predictor(z_u, z_v, aug_cn, aug_mask)

            # Update best
            improved = scores > best_scores
            best_scores[improved] = scores[improved]
            best_witnesses[improved] = witnesses[improved]

            if step < self.n_steps - 1:
                # Perturbation-based gradient estimate
                noise = torch.randn_like(witnesses) * self.noise_scale
                witnesses_plus = witnesses + noise
                witnesses_minus = witnesses - noise

                aug_plus = torch.cat([base_cn_embs, witnesses_plus], dim=1)
                aug_minus = torch.cat([base_cn_embs, witnesses_minus], dim=1)

                with torch.no_grad():
                    s_plus = model.predictor(z_u, z_v, aug_plus, aug_mask)
                    s_minus = model.predictor(z_u, z_v, aug_minus, aug_mask)

                # Estimated gradient direction
                grad = (s_plus - s_minus).unsqueeze(-1).unsqueeze(-1) * noise
                witnesses = witnesses + self.lr * grad
                # Project: keep witnesses close to graph embedding space
                witnesses = F.normalize(witnesses, dim=-1) * z_u.norm(dim=-1, keepdim=True).unsqueeze(1)

        return best_scores


class NeighborhoodBorrowing:
    """
    Strategy 2: For tail pair (u,v), find structurally similar head
    pairs and borrow their CN embeddings.

    Similarity = cosine(z_u*z_v, z_u'*z_v') for head pairs (u',v').
    Transfer the CN embeddings of the most similar head pair.
    """

    def __init__(self, n_donors=3, min_cn_for_donor=2):
        self.n_donors = n_donors
        self.min_cn_for_donor = min_cn_for_donor
        self.donor_cache = None

    def build_donor_pool(self, z, train_pos, adj_list, deg, tail_threshold):
        """Pre-compute donor pool from head training edges with CNs."""
        self.donors_src = []
        self.donors_dst = []
        self.donors_repr = []
        self.donors_cn_idx = []

        for s, d in train_pos:
            s, d = int(s), int(d)
            min_deg = min(deg[s], deg[d])
            if min_deg <= tail_threshold:
                continue
            cns = list(adj_list.get(s, set()) & adj_list.get(d, set()))
            if len(cns) >= self.min_cn_for_donor:
                self.donors_src.append(s)
                self.donors_dst.append(d)
                self.donors_cn_idx.append(cns[:10])

        if not self.donors_src:
            return

        device = z.device
        ds = torch.tensor(self.donors_src, device=device)
        dd = torch.tensor(self.donors_dst, device=device)
        self.donors_repr = (z[ds] * z[dd]).detach()  # [n_donors, hidden]

        print(f"  NeighborhoodBorrowing: {len(self.donors_src)} donor pairs")

    def augment_cn(self, z, src, dst, base_cn_embs, base_cn_mask, device, max_borrow=5):
        """
        For each edge, find similar donors and borrow their CN embeddings.
        Returns: augmented cn_embs, cn_mask
        """
        if self.donors_repr is None or len(self.donors_repr) == 0:
            return base_cn_embs, base_cn_mask

        batch_size = len(src)
        hidden = z.shape[1]
        query_repr = z[src] * z[dst]  # [batch, hidden]

        # Find most similar donors
        sim = F.cosine_similarity(
            query_repr.unsqueeze(1),
            self.donors_repr.unsqueeze(0),
            dim=-1
        )  # [batch, n_donors_pool]

        topk = min(self.n_donors, sim.shape[1])
        top_sim, top_idx = sim.topk(topk, dim=1)  # [batch, topk]

        # Borrow CN embeddings from donors
        borrowed = torch.zeros(batch_size, max_borrow, hidden, device=device)
        borrow_mask = torch.zeros(batch_size, max_borrow, dtype=torch.bool, device=device)

        for i in range(batch_size):
            cn_list = []
            for j in range(topk):
                donor_j = top_idx[i, j].item()
                for cn_node in self.donors_cn_idx[donor_j][:2]:  # max 2 per donor
                    cn_list.append(cn_node)
                    if len(cn_list) >= max_borrow:
                        break
                if len(cn_list) >= max_borrow:
                    break
            if cn_list:
                cn_t = torch.tensor(cn_list, device=device)
                borrowed[i, :len(cn_list)] = z[cn_t].detach()
                # Weight by donor similarity (closer donor → stronger evidence)
                w = top_sim[i, 0].item()
                borrowed[i, :len(cn_list)] *= w
                borrow_mask[i, :len(cn_list)] = True

        # Concatenate with existing CNs
        aug_cn = torch.cat([base_cn_embs, borrowed], dim=1)
        if base_cn_mask is not None:
            aug_mask = torch.cat([base_cn_mask, borrow_mask], dim=1)
        else:
            aug_mask = borrow_mask
        return aug_cn, aug_mask


class GreedyEdgeAug:
    """
    Strategy 3: For tail pair (u,v), greedily add virtual edges that
    maximally increase the LP score.

    Candidates: 2-hop neighbors that could serve as "bridges."
    For each candidate w, temporarily add edges (u,w) and (w,v),
    re-encode, and check if the LP score improves.

    Efficient approximation: instead of re-encoding, just add w's
    embedding as a pseudo-CN and check score improvement.
    """

    def __init__(self, max_candidates=15, max_additions=3):
        self.max_candidates = max_candidates
        self.max_additions = max_additions

    def augment_score(self, model, z, src, dst, base_cn_embs, base_cn_mask,
                      adj_list, device):
        """Greedily add best pseudo-CNs from 2-hop neighbors."""
        batch_size = len(src)
        hidden = z.shape[1]

        z_u = z[src]
        z_v = z[dst]

        # Base score without augmentation
        with torch.no_grad():
            base_score = model.predictor(z_u, z_v, base_cn_embs, base_cn_mask)

        aug_cn = base_cn_embs.clone()
        aug_mask = base_cn_mask.clone() if base_cn_mask is not None else \
            torch.ones(batch_size, base_cn_embs.shape[1], dtype=torch.bool, device=device)

        for add_round in range(self.max_additions):
            best_improvement = torch.zeros(batch_size, device=device)
            best_candidate_emb = torch.zeros(batch_size, hidden, device=device)
            found_any = torch.zeros(batch_size, dtype=torch.bool, device=device)

            for i in range(batch_size):
                s, d = int(src[i]), int(dst[i])
                nb_s = adj_list.get(s, set())
                nb_d = adj_list.get(d, set())
                existing_cn = nb_s & nb_d

                # 2-hop candidates
                candidates = set()
                for nb in list(nb_s)[:10]:
                    candidates.update(adj_list.get(nb, set()))
                for nb in list(nb_d)[:10]:
                    candidates.update(adj_list.get(nb, set()))
                candidates -= nb_s | nb_d | existing_cn | {s, d}
                candidates = list(candidates)[:self.max_candidates]

                if not candidates:
                    continue

                # Score each candidate
                cand_t = torch.tensor(candidates, device=device)
                cand_embs = z[cand_t]  # [n_cand, hidden]

                best_cand_score = -float('inf')
                best_cand_emb = None

                for ci in range(len(candidates)):
                    # Add this candidate as a pseudo-CN
                    trial_cn = aug_cn[i:i+1].clone()  # [1, n_cn, hidden]
                    trial_mask = aug_mask[i:i+1].clone()  # [1, n_cn]

                    # Find first empty slot or append
                    empty_slots = (~trial_mask[0]).nonzero(as_tuple=True)[0]
                    if len(empty_slots) > 0:
                        slot = empty_slots[0]
                        trial_cn[0, slot] = cand_embs[ci]
                        trial_mask[0, slot] = True
                    else:
                        trial_cn = torch.cat([trial_cn, cand_embs[ci:ci+1].unsqueeze(0)], dim=1)
                        trial_mask = torch.cat([trial_mask, torch.ones(1, 1, dtype=torch.bool, device=device)], dim=1)

                    with torch.no_grad():
                        trial_score = model.predictor(
                            z_u[i:i+1], z_v[i:i+1], trial_cn, trial_mask
                        ).item()

                    if trial_score > best_cand_score:
                        best_cand_score = trial_score
                        best_cand_emb = cand_embs[ci]

                improvement = best_cand_score - base_score[i].item()
                if improvement > 0 and best_cand_emb is not None:
                    best_improvement[i] = improvement
                    best_candidate_emb[i] = best_cand_emb
                    found_any[i] = True

            # Apply best candidates
            if found_any.any():
                # Expand aug_cn if needed
                new_cn = torch.zeros(batch_size, 1, hidden, device=device)
                new_mask = torch.zeros(batch_size, 1, dtype=torch.bool, device=device)
                new_cn[found_any, 0] = best_candidate_emb[found_any]
                new_mask[found_any, 0] = True
                aug_cn = torch.cat([aug_cn, new_cn], dim=1)
                aug_mask = torch.cat([aug_mask, new_mask], dim=1)

                # Update base score
                with torch.no_grad():
                    base_score = model.predictor(z_u, z_v, aug_cn, aug_mask)

        return base_score


class TTALinkPredictor:
    """
    Unified test-time augmentation wrapper.
    Works with ANY frozen LP model.
    """

    def __init__(self, model, strategy='virtual_witness', cn_threshold=1,
                 deg_threshold=None, **kwargs):
        """
        model: frozen LP model (must have .encoder, .predictor)
        strategy: 'virtual_witness', 'neighborhood_borrowing', 'greedy_edge',
                  'ensemble' (combine all three)
        cn_threshold: only augment pairs with CN count <= this
        deg_threshold: only augment pairs where min(deg_u, deg_v) <= this
        """
        self.model = model
        self.cn_threshold = cn_threshold
        self.deg_threshold = deg_threshold

        if strategy == 'virtual_witness':
            self.augmenter = VirtualWitness(**kwargs)
        elif strategy == 'neighborhood_borrowing':
            self.augmenter = NeighborhoodBorrowing(**kwargs)
        elif strategy == 'greedy_edge':
            self.augmenter = GreedyEdgeAug(**kwargs)
        elif strategy == 'ensemble':
            self.vw = VirtualWitness(n_witnesses=2, n_steps=5)
            self.nb = NeighborhoodBorrowing(n_donors=3)
            self.ge = GreedyEdgeAug(max_candidates=10, max_additions=2)
            self.augmenter = None
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        self.strategy = strategy

    def setup(self, z, train_pos, adj_list, deg):
        """Pre-compute donor pools etc."""
        if self.strategy == 'neighborhood_borrowing':
            tail_th = self.deg_threshold or int(np.percentile(deg[deg > 0], 25))
            self.augmenter.build_donor_pool(z, train_pos, adj_list, deg, tail_th)
        elif self.strategy == 'ensemble':
            tail_th = self.deg_threshold or int(np.percentile(deg[deg > 0], 25))
            self.nb.build_donor_pool(z, train_pos, adj_list, deg, tail_th)

    def should_augment(self, src, dst, adj_list, deg):
        """Decide which pairs need augmentation."""
        batch_size = len(src)
        needs_aug = torch.zeros(batch_size, dtype=torch.bool)
        for i in range(batch_size):
            s, d = int(src[i]), int(dst[i])
            cn_count = len(adj_list.get(s, set()) & adj_list.get(d, set()))
            min_deg = min(deg[s], deg[d])

            if cn_count <= self.cn_threshold:
                needs_aug[i] = True
            if self.deg_threshold and min_deg <= self.deg_threshold:
                needs_aug[i] = True
        return needs_aug

    def predict(self, z, src, dst, cn_embs, cn_mask, adj_list, deg, device):
        """
        Score edges with selective test-time augmentation.
        Tail pairs get augmented; head pairs use standard scoring.
        """
        self.model.eval()
        z_u = z[src]
        z_v = z[dst]

        needs_aug = self.should_augment(src, dst, adj_list, deg)
        aug_idx = torch.where(needs_aug)[0]
        noaug_idx = torch.where(~needs_aug)[0]

        scores = torch.zeros(len(src), device=device)

        # Standard scoring for head pairs
        if len(noaug_idx) > 0:
            with torch.no_grad():
                scores[noaug_idx] = self.model.predictor(
                    z_u[noaug_idx], z_v[noaug_idx],
                    cn_embs[noaug_idx], cn_mask[noaug_idx] if cn_mask is not None else None
                )

        # Augmented scoring for tail pairs
        if len(aug_idx) > 0:
            aug_src = src[aug_idx]
            aug_dst = dst[aug_idx]
            aug_cn = cn_embs[aug_idx]
            aug_cn_m = cn_mask[aug_idx] if cn_mask is not None else None

            if self.strategy == 'virtual_witness':
                scores[aug_idx] = self.augmenter.augment_score(
                    self.model, z, aug_src, aug_dst, aug_cn, aug_cn_m, device
                )
            elif self.strategy == 'neighborhood_borrowing':
                new_cn, new_mask = self.augmenter.augment_cn(
                    z, aug_src, aug_dst, aug_cn, aug_cn_m, device
                )
                with torch.no_grad():
                    scores[aug_idx] = self.model.predictor(
                        z_u[aug_idx], z_v[aug_idx], new_cn, new_mask
                    )
            elif self.strategy == 'greedy_edge':
                scores[aug_idx] = self.augmenter.augment_score(
                    self.model, z, aug_src, aug_dst, aug_cn, aug_cn_m,
                    adj_list, device
                )
            elif self.strategy == 'ensemble':
                # Run all three and take the max
                s1 = self.vw.augment_score(
                    self.model, z, aug_src, aug_dst, aug_cn, aug_cn_m, device
                )
                new_cn, new_mask = self.nb.augment_cn(
                    z, aug_src, aug_dst, aug_cn, aug_cn_m, device
                )
                with torch.no_grad():
                    s2 = self.model.predictor(z_u[aug_idx], z_v[aug_idx], new_cn, new_mask)
                s3 = self.ge.augment_score(
                    self.model, z, aug_src, aug_dst, aug_cn, aug_cn_m,
                    adj_list, device
                )
                scores[aug_idx] = torch.stack([s1, s2, s3]).max(dim=0).values

        return scores

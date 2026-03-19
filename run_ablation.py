"""
Ablation study and CN-count stratified analysis for QCNG.
"""

import os
import sys
import json
import numpy as np
import torch

sys.path.insert(0, '/home/soso/test2')
from src.models import QCNG, GNNEncoder, CNAwareLinkPredictor, CrossAttentionCNGenerator
from src.data_utils import (
    load_dataset, get_cn_embeddings, evaluate_by_group, compute_mrr
)
from src.trainer import QCNGTrainer
import torch.nn as nn


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class QCNGNoGenerator(nn.Module):
    """Ablation: QCNG without generator — uses only real CNs + gated fusion."""
    def __init__(self, in_dim, hidden_dim, gnn_type='sage', num_layers=2):
        super().__init__()
        self.encoder = GNNEncoder(in_dim, hidden_dim, num_layers, gnn_type)
        self.predictor = CNAwareLinkPredictor(hidden_dim)
        self.hidden_dim = hidden_dim
        self.k_pseudo_cn = 0

    def encode(self, x, ei):
        return self.encoder(x, ei)

    def generate_pseudo_cns(self, z, src, dst, adj_list=None, max_neighbors=10):
        return torch.zeros(len(src), 0, self.hidden_dim, device=z.device)

    def predict(self, z, src, dst, pseudo_cns, cn_embs=None, cn_mask=None):
        all_cns = cn_embs if cn_embs is not None else torch.zeros(len(src), 0, self.hidden_dim, device=z.device)
        return self.predictor(z[src], z[dst], all_cns, cn_mask)


class QCNGNoRecon(QCNG):
    """Ablation marker: QCNG without reconstruction loss (set recon_weight=0)."""
    pass


class QCNGFixedTokens(QCNG):
    """Ablation: use fixed (non-query-conditioned) tokens instead of cross-attention."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Override generator with a simpler one that doesn't use query conditioning
        k = self.k_pseudo_cn
        h = self.hidden_dim
        self.generator = SimpleGenerator(h, k)


class SimpleGenerator(nn.Module):
    """Non-query-conditioned generator: just MLP from endpoint concat."""
    def __init__(self, hidden_dim, k):
        super().__init__()
        self.k = k
        self.hidden_dim = hidden_dim
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim * k),
        )
        self.diversity_weight = 0.1

    def forward(self, z_u, z_v, z_nb_u=None, z_nb_v=None):
        inp = torch.cat([z_u, z_v], dim=-1)
        out = self.mlp(inp)
        return out.view(-1, self.k, self.hidden_dim)

    def diversity_loss(self, pseudo_cns):
        import torch.nn.functional as F
        norm = F.normalize(pseudo_cns, dim=-1)
        sim = torch.bmm(norm, norm.transpose(1, 2))
        eye = torch.eye(self.k, device=sim.device).unsqueeze(0)
        return (sim * (1 - eye)).abs().mean() * self.diversity_weight


def eval_model(model, data, device, max_cn=10):
    """Evaluate a model and return per-group results + CN-count stratified results."""
    model.eval()
    x = data.x.to(device)
    ei = data.train_edge_index.to(device)
    adj_list = data.adj_list

    with torch.no_grad():
        z = model.encode(x, ei)
        test_pos = data.test_pos
        test_neg = data.test_neg

        ts = torch.tensor(test_pos[:, 0], device=device)
        td = torch.tensor(test_pos[:, 1], device=device)

        if hasattr(model, 'generate_pseudo_cns') and model.k_pseudo_cn > 0:
            pseudo_cns = model.generate_pseudo_cns(z, ts, td, adj_list)
        else:
            pseudo_cns = torch.zeros(len(test_pos), 0, model.hidden_dim, device=device)

        cn_embs, cn_mask = get_cn_embeddings(
            z, adj_list, test_pos[:, 0], test_pos[:, 1], max_cn, device
        )
        pos_scores = model.predict(z, ts, td, pseudo_cns, cn_embs, cn_mask).cpu().numpy()

        neg_scores = np.zeros((len(test_pos), test_neg.shape[1]))
        for i in range(len(test_pos)):
            nd = torch.tensor(test_neg[i], device=device)
            si = torch.full((len(nd),), test_pos[i, 0], dtype=torch.long, device=device)
            if model.k_pseudo_cn > 0:
                p_cn = model.generate_pseudo_cns(z, si, nd, adj_list)
            else:
                p_cn = torch.zeros(len(nd), 0, model.hidden_dim, device=device)
            cn_e, cn_m = get_cn_embeddings(
                z, adj_list, np.full(len(nd), test_pos[i, 0]),
                test_neg[i], max_cn, device
            )
            neg_scores[i] = model.predict(z, si, nd, p_cn, cn_e, cn_m).cpu().numpy()

    # Standard degree-based groups
    from src.data_utils import categorize_by_degree
    deg = data.deg
    p25 = max(int(np.percentile(deg[deg > 0], 25)), 2)
    p75 = max(int(np.percentile(deg[deg > 0], 75)), p25 + 2)
    groups = categorize_by_degree(test_pos, deg, p25, p75)
    degree_results = evaluate_by_group(pos_scores, neg_scores, groups)

    # CN-count stratified analysis
    cn_counts = np.array([
        len(adj_list.get(int(s), set()) & adj_list.get(int(d), set()))
        for s, d in test_pos
    ])
    cn_groups = {
        'cn=0': cn_counts == 0,
        'cn=1-2': (cn_counts >= 1) & (cn_counts <= 2),
        'cn>2': cn_counts > 2,
    }
    cn_results = evaluate_by_group(pos_scores, neg_scores, cn_groups)

    return degree_results, cn_results


def run_ablation(data, device, seed=42):
    """Run all ablations on a dataset."""
    set_seed(seed)
    in_dim = data.x.shape[1]
    hidden = 128
    results = {}

    ablations = {
        'QCNG_full': lambda: QCNG(in_dim, hidden, k_pseudo_cn=3, gnn_type='sage'),
        'no_generator': lambda: QCNGNoGenerator(in_dim, hidden, gnn_type='sage'),
        'no_recon': lambda: QCNG(in_dim, hidden, k_pseudo_cn=3, gnn_type='sage'),
        'fixed_tokens': lambda: QCNGFixedTokens(in_dim, hidden, k_pseudo_cn=3, gnn_type='sage'),
        'k=1': lambda: QCNG(in_dim, hidden, k_pseudo_cn=1, gnn_type='sage'),
        'k=5': lambda: QCNG(in_dim, hidden, k_pseudo_cn=5, gnn_type='sage'),
    }

    for name, model_fn in ablations.items():
        set_seed(seed)
        print(f"\n--- Ablation: {name} ---")
        model = model_fn().to(device)

        recon_w = 0.0 if name == 'no_recon' else 0.1
        if name == 'no_generator':
            recon_w = 0.0
        trainer = QCNGTrainer(model, data, device, lr=0.001, recon_weight=recon_w)

        trainer.train_full(epochs=300, log_interval=100)

        deg_res, cn_res = eval_model(model, data, device)
        results[name] = {'degree': deg_res, 'cn_count': cn_res}

        print(f"  Degree groups:")
        for g, v in deg_res.items():
            print(f"    {g}: MRR={v['mrr']}")
        print(f"  CN-count groups:")
        for g, v in cn_res.items():
            print(f"    {g}: MRR={v['mrr']}")

    return results


def main():
    device = torch.device('cuda:0')

    for ds_name in ['Cora', 'CiteSeer']:
        print(f"\n{'='*60}")
        print(f"Ablation Study: {ds_name}")
        print(f"{'='*60}")

        data = load_dataset(ds_name, seed=42)
        results = run_ablation(data, device, seed=42)

        # Summary table
        print(f"\n{'='*60}")
        print(f"ABLATION SUMMARY: {ds_name}")
        print(f"{'='*60}")
        print(f"{'Variant':<18} {'All MRR':<10} {'Tail MRR':<10} {'Head MRR':<10} {'CN=0 MRR':<10} {'CN>2 MRR':<10}")
        print("-" * 68)
        for name, r in results.items():
            a = r['degree'].get('all', {}).get('mrr', -1)
            t = r['degree'].get('tail', {}).get('mrr', -1)
            h = r['degree'].get('head', {}).get('mrr', -1)
            c0 = r['cn_count'].get('cn=0', {}).get('mrr', -1)
            c2 = r['cn_count'].get('cn>2', {}).get('mrr', -1)
            print(f"{name:<18} {a:<10.4f} {t:<10.4f} {h:<10.4f} {c0:<10.4f} {c2:<10.4f}")

        with open(f'results_v2/ablation_{ds_name}.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"Saved to results_v2/ablation_{ds_name}.json")


if __name__ == '__main__':
    main()

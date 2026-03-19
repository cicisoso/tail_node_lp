"""
Test-Time Augmentation for LP: evaluate all strategies on all datasets.
Uses a FROZEN GNN model (no retraining) — the augmentation is pure inference-time.
"""

import os, sys, json, time, argparse
import numpy as np
import torch

sys.path.insert(0, '/home/soso/test2')
from src.models import QCNG
from src.trainer import QCNGTrainer
from src.tta_lp import TTALinkPredictor
from src.data_utils import (
    load_dataset, categorize_by_degree, evaluate_by_group, get_cn_embeddings
)


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def auto_th(deg):
    p25 = max(int(np.percentile(deg[deg > 0], 25)), 2)
    return p25, max(int(np.percentile(deg[deg > 0], 75)), p25 + 2)


def train_base_model(data, device, hidden=128, epochs=300):
    """Train base QCNG model (will be frozen for TTA)."""
    model = QCNG(data.x.shape[1], hidden, k_pseudo_cn=3, gnn_type='sage').to(device)
    trainer = QCNGTrainer(model, data, device, lr=0.001, recon_weight=0.1)
    trainer.train_full(epochs=epochs, log_interval=150)
    return model


def eval_standard(model, data, device, groups, max_cn=10):
    """Standard evaluation (no TTA)."""
    model.eval()
    x = data.x.to(device)
    ei = data.train_edge_index.to(device)
    adj_list = data.adj_list

    with torch.no_grad():
        z = model.encode(x, ei)
        tp = data.test_pos; tn = data.test_neg
        ts = torch.tensor(tp[:, 0], device=device)
        td = torch.tensor(tp[:, 1], device=device)

        pseudo = model.generate_pseudo_cns(z, ts, td, adj_list)
        cn_e, cn_m = get_cn_embeddings(z, adj_list, tp[:, 0], tp[:, 1], max_cn, device)
        pos_s = model.predict(z, ts, td, pseudo, cn_e, cn_m).cpu().numpy()

        neg_s = np.zeros((len(tp), tn.shape[1]))
        for i in range(len(tp)):
            nd = torch.tensor(tn[i], device=device)
            si = torch.full((len(nd),), tp[i, 0], dtype=torch.long, device=device)
            p = model.generate_pseudo_cns(z, si, nd, adj_list)
            ce, cm = get_cn_embeddings(z, adj_list, np.full(len(nd), tp[i, 0]), tn[i], max_cn, device)
            neg_s[i] = model.predict(z, si, nd, p, ce, cm).cpu().numpy()
    return evaluate_by_group(pos_s, neg_s, groups)


def eval_with_tta(model, data, device, groups, strategy, max_cn=10, **kwargs):
    """Evaluate with test-time augmentation."""
    model.eval()
    x = data.x.to(device)
    ei = data.train_edge_index.to(device)
    adj_list = data.adj_list
    deg = data.deg

    with torch.no_grad():
        z = model.encode(x, ei)

    tail_th, _ = auto_th(deg)
    tta = TTALinkPredictor(model, strategy=strategy, cn_threshold=1,
                           deg_threshold=tail_th, **kwargs)
    tta.setup(z, data.train_pos, adj_list, deg)

    tp = data.test_pos; tn = data.test_neg
    ts = torch.tensor(tp[:, 0], device=device)
    td = torch.tensor(tp[:, 1], device=device)

    cn_e, cn_m = get_cn_embeddings(z, adj_list, tp[:, 0], tp[:, 1], max_cn, device)

    # Score positives with TTA
    pos_s = tta.predict(z, ts, td, cn_e, cn_m, adj_list, deg, device).cpu().numpy()

    # Score negatives with TTA
    neg_s = np.zeros((len(tp), tn.shape[1]))
    for i in range(len(tp)):
        nd = torch.tensor(tn[i], device=device)
        si = torch.full((len(nd),), tp[i, 0], dtype=torch.long, device=device)
        cn_neg, cn_neg_m = get_cn_embeddings(z, adj_list,
                                              np.full(len(nd), tp[i, 0]), tn[i], max_cn, device)
        neg_s[i] = tta.predict(z, si, nd, cn_neg, cn_neg_m, adj_list, deg, device).cpu().numpy()

    return evaluate_by_group(pos_s, neg_s, groups)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='Cora')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output_dir', default='results_tta')
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"{'='*60}")
    print(f"TTA-LP: {args.dataset}, seed={args.seed}")
    print(f"{'='*60}")

    data = load_dataset(args.dataset, seed=args.seed)
    tail_th, head_th = auto_th(data.deg)
    groups = categorize_by_degree(data.test_pos, data.deg, tail_th, head_th)

    # Also CN-count groups
    adj_list = data.adj_list
    cn_counts = np.array([
        len(adj_list.get(int(s), set()) & adj_list.get(int(d), set()))
        for s, d in data.test_pos
    ])
    cn_groups = {'cn=0': cn_counts == 0, 'cn=1-2': (cn_counts >= 1) & (cn_counts <= 2), 'cn>2': cn_counts > 2}

    for g, m in groups.items():
        print(f"  {g}: {m.sum()} test edges")

    # Train base model
    print("\n--- Training base QCNG model ---")
    model = train_base_model(data, device, epochs=args.epochs)

    results = {}

    # 1. Standard (no TTA)
    print("\n--- Standard (no TTA) ---")
    t0 = time.time()
    r_deg = eval_standard(model, data, device, groups)
    r_cn = eval_standard(model, data, device, cn_groups)
    results['standard'] = {'degree': r_deg, 'cn': r_cn}
    print(f"  Time: {time.time()-t0:.1f}s")
    print(f"  All={r_deg['all']['mrr']:.4f}, Tail={r_deg['tail']['mrr']:.4f}, CN=0={r_cn['cn=0']['mrr']:.4f}")

    # 2. Virtual Witness
    print("\n--- TTA: Virtual Witness ---")
    t0 = time.time()
    r_deg = eval_with_tta(model, data, device, groups, 'virtual_witness',
                          n_witnesses=2, n_steps=10, lr=0.1)
    r_cn = eval_with_tta(model, data, device, cn_groups, 'virtual_witness',
                         n_witnesses=2, n_steps=10, lr=0.1)
    results['virtual_witness'] = {'degree': r_deg, 'cn': r_cn}
    print(f"  Time: {time.time()-t0:.1f}s")
    print(f"  All={r_deg['all']['mrr']:.4f}, Tail={r_deg['tail']['mrr']:.4f}, CN=0={r_cn['cn=0']['mrr']:.4f}")

    # 3. Neighborhood Borrowing
    print("\n--- TTA: Neighborhood Borrowing ---")
    t0 = time.time()
    r_deg = eval_with_tta(model, data, device, groups, 'neighborhood_borrowing',
                          n_donors=3, min_cn_for_donor=2)
    r_cn = eval_with_tta(model, data, device, cn_groups, 'neighborhood_borrowing',
                         n_donors=3, min_cn_for_donor=2)
    results['neighborhood_borrowing'] = {'degree': r_deg, 'cn': r_cn}
    print(f"  Time: {time.time()-t0:.1f}s")
    print(f"  All={r_deg['all']['mrr']:.4f}, Tail={r_deg['tail']['mrr']:.4f}, CN=0={r_cn['cn=0']['mrr']:.4f}")

    # 4. Greedy Edge
    print("\n--- TTA: Greedy Edge ---")
    t0 = time.time()
    r_deg = eval_with_tta(model, data, device, groups, 'greedy_edge',
                          max_candidates=15, max_additions=3)
    r_cn = eval_with_tta(model, data, device, cn_groups, 'greedy_edge',
                         max_candidates=15, max_additions=3)
    results['greedy_edge'] = {'degree': r_deg, 'cn': r_cn}
    print(f"  Time: {time.time()-t0:.1f}s")
    print(f"  All={r_deg['all']['mrr']:.4f}, Tail={r_deg['tail']['mrr']:.4f}, CN=0={r_cn['cn=0']['mrr']:.4f}")

    # 5. Ensemble
    print("\n--- TTA: Ensemble ---")
    t0 = time.time()
    r_deg = eval_with_tta(model, data, device, groups, 'ensemble')
    r_cn = eval_with_tta(model, data, device, cn_groups, 'ensemble')
    results['ensemble'] = {'degree': r_deg, 'cn': r_cn}
    print(f"  Time: {time.time()-t0:.1f}s")
    print(f"  All={r_deg['all']['mrr']:.4f}, Tail={r_deg['tail']['mrr']:.4f}, CN=0={r_cn['cn=0']['mrr']:.4f}")

    # Summary
    print(f"\n{'='*80}")
    print(f"TTA SUMMARY: {args.dataset} (seed={args.seed})")
    print(f"{'='*80}")
    print(f"{'Strategy':<24} {'All MRR':<10} {'Tail MRR':<10} {'Head MRR':<10} {'CN=0 MRR':<10}")
    print("-" * 64)
    for name, r in results.items():
        a = r['degree']['all']['mrr']
        t = r['degree']['tail']['mrr']
        h = r['degree']['head']['mrr']
        c0 = r['cn']['cn=0']['mrr']
        print(f"{name:<24} {a:<10.4f} {t:<10.4f} {h:<10.4f} {c0:<10.4f}")

    out = os.path.join(args.output_dir, f'{args.dataset}_seed{args.seed}.json')
    with open(out, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved to {out}")


if __name__ == '__main__':
    main()

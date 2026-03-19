"""
Compare generator architectures: original QCNG vs v2 variants.
"""

import os, sys, json, time, argparse
import numpy as np
import torch

sys.path.insert(0, '/home/soso/test2')
from src.qcng_v2 import QCNGv2, QCNGv2Trainer
from src.models import QCNG
from src.trainer import QCNGTrainer
from src.data_utils import (
    load_dataset, categorize_by_degree, evaluate_by_group, get_cn_embeddings
)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def auto_thresholds(deg):
    p25 = max(int(np.percentile(deg[deg > 0], 25)), 2)
    p75 = max(int(np.percentile(deg[deg > 0], 75)), p25 + 2)
    return p25, p75


def eval_model(model, data, device, groups, adj_list, deg, max_cn=10, gen_type=None):
    model.eval()
    x = data.x.to(device)
    ei = data.train_edge_index.to(device)
    test_pos = data.test_pos
    test_neg = data.test_neg

    with torch.no_grad():
        z = model.encode(x, ei)
        ts = torch.tensor(test_pos[:, 0], device=device)
        td = torch.tensor(test_pos[:, 1], device=device)

        if hasattr(model, 'generate_pseudo_cns'):
            if gen_type and gen_type != 'original':
                pseudo = model.generate_pseudo_cns(z, ts, td, adj_list, deg)
            else:
                pseudo = model.generate_pseudo_cns(z, ts, td, adj_list)
        else:
            pseudo = torch.zeros(len(test_pos), 0, model.hidden_dim, device=device)

        cn_e, cn_m = get_cn_embeddings(z, adj_list, test_pos[:, 0], test_pos[:, 1], max_cn, device)
        pos_scores = model.predict(z, ts, td, pseudo, cn_e, cn_m).cpu().numpy()

        neg_scores = np.zeros((len(test_pos), test_neg.shape[1]))
        for i in range(len(test_pos)):
            nd = torch.tensor(test_neg[i], device=device)
            si = torch.full((len(nd),), test_pos[i, 0], dtype=torch.long, device=device)
            if hasattr(model, 'generate_pseudo_cns'):
                if gen_type and gen_type != 'original':
                    p_cn = model.generate_pseudo_cns(z, si, nd, adj_list, deg)
                else:
                    p_cn = model.generate_pseudo_cns(z, si, nd, adj_list)
            else:
                p_cn = torch.zeros(len(nd), 0, model.hidden_dim, device=device)
            cn_e2, cn_m2 = get_cn_embeddings(z, adj_list, np.full(len(nd), test_pos[i, 0]),
                                              test_neg[i], max_cn, device)
            neg_scores[i] = model.predict(z, si, nd, p_cn, cn_e2, cn_m2).cpu().numpy()

    return evaluate_by_group(pos_scores, neg_scores, groups)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='Cora')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output_dir', default='results_gen')
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"{'='*60}")
    print(f"Generator Comparison: {args.dataset}, seed={args.seed}")
    print(f"{'='*60}")

    data = load_dataset(args.dataset, seed=args.seed)
    tail_th, head_th = auto_thresholds(data.deg)
    groups = categorize_by_degree(data.test_pos, data.deg, tail_th, head_th)
    adj_list = data.adj_list
    deg = data.deg

    # Also compute CN-count groups
    cn_counts = np.array([
        len(adj_list.get(int(s), set()) & adj_list.get(int(d), set()))
        for s, d in data.test_pos
    ])
    cn_groups = {
        'cn=0': cn_counts == 0,
        'cn=1-2': (cn_counts >= 1) & (cn_counts <= 2),
        'cn>2': cn_counts > 2,
    }

    results = {}

    # 1. Original QCNG (v1, with recon)
    print("\n--- QCNG-v1 (original, recon=0.1) ---")
    set_seed(args.seed)
    model_v1 = QCNG(data.x.shape[1], args.hidden, k_pseudo_cn=3, gnn_type='sage').to(device)
    trainer_v1 = QCNGTrainer(model_v1, data, device, lr=0.001, recon_weight=0.1)
    trainer_v1.train_full(epochs=args.epochs, log_interval=100)
    r_deg = eval_model(model_v1, data, device, groups, adj_list, deg, gen_type='original')
    r_cn = eval_model(model_v1, data, device, cn_groups, adj_list, deg, gen_type='original')
    results['QCNG_v1'] = {'degree': r_deg, 'cn': r_cn}
    print(f"  All={r_deg['all']['mrr']:.4f}, Tail={r_deg['tail']['mrr']:.4f}, CN=0={r_cn['cn=0']['mrr']:.4f}")

    # 2. SubgraphTransformer generator
    print("\n--- QCNGv2-SubgraphTransformer ---")
    set_seed(args.seed)
    model_st = QCNGv2(data.x.shape[1], args.hidden, k_pseudo_cn=3, gnn_type='sage',
                       generator_type='subgraph_transformer').to(device)
    trainer_st = QCNGv2Trainer(model_st, data, device, lr=0.001)
    trainer_st.train_full(epochs=args.epochs, log_interval=100)
    r_deg = eval_model(model_st, data, device, groups, adj_list, deg, gen_type='subgraph_transformer')
    r_cn = eval_model(model_st, data, device, cn_groups, adj_list, deg, gen_type='subgraph_transformer')
    results['SubgraphTransformer'] = {'degree': r_deg, 'cn': r_cn}
    print(f"  All={r_deg['all']['mrr']:.4f}, Tail={r_deg['tail']['mrr']:.4f}, CN=0={r_cn['cn=0']['mrr']:.4f}")

    # 3. TwoHopMining generator
    print("\n--- QCNGv2-TwoHopMining ---")
    set_seed(args.seed)
    model_th = QCNGv2(data.x.shape[1], args.hidden, k_pseudo_cn=3, gnn_type='sage',
                       generator_type='two_hop_mining').to(device)
    trainer_th = QCNGv2Trainer(model_th, data, device, lr=0.001)
    trainer_th.train_full(epochs=args.epochs, log_interval=100)
    r_deg = eval_model(model_th, data, device, groups, adj_list, deg, gen_type='two_hop_mining')
    r_cn = eval_model(model_th, data, device, cn_groups, adj_list, deg, gen_type='two_hop_mining')
    results['TwoHopMining'] = {'degree': r_deg, 'cn': r_cn}
    print(f"  All={r_deg['all']['mrr']:.4f}, Tail={r_deg['tail']['mrr']:.4f}, CN=0={r_cn['cn=0']['mrr']:.4f}")

    # 4. Contrastive generator
    print("\n--- QCNGv2-Contrastive ---")
    set_seed(args.seed)
    model_ct = QCNGv2(data.x.shape[1], args.hidden, k_pseudo_cn=3, gnn_type='sage',
                       generator_type='contrastive').to(device)
    trainer_ct = QCNGv2Trainer(model_ct, data, device, lr=0.001)
    trainer_ct.train_full(epochs=args.epochs, log_interval=100)
    r_deg = eval_model(model_ct, data, device, groups, adj_list, deg, gen_type='contrastive')
    r_cn = eval_model(model_ct, data, device, cn_groups, adj_list, deg, gen_type='contrastive')
    results['Contrastive'] = {'degree': r_deg, 'cn': r_cn}
    print(f"  All={r_deg['all']['mrr']:.4f}, Tail={r_deg['tail']['mrr']:.4f}, CN=0={r_cn['cn=0']['mrr']:.4f}")

    # Summary
    print(f"\n{'='*80}")
    print(f"GENERATOR COMPARISON: {args.dataset} (seed={args.seed})")
    print(f"{'='*80}")
    print(f"{'Generator':<22} {'All MRR':<10} {'Tail MRR':<10} {'Head MRR':<10} {'CN=0 MRR':<10} {'CN>2 MRR':<10}")
    print("-" * 72)
    for name, r in results.items():
        a = r['degree']['all']['mrr']
        t = r['degree']['tail']['mrr']
        h = r['degree']['head']['mrr']
        c0 = r['cn']['cn=0']['mrr']
        c2 = r['cn']['cn>2']['mrr']
        print(f"{name:<22} {a:<10.4f} {t:<10.4f} {h:<10.4f} {c0:<10.4f} {c2:<10.4f}")

    # Save
    out = os.path.join(args.output_dir, f'{args.dataset}_seed{args.seed}.json')
    with open(out, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved to {out}")


if __name__ == '__main__':
    main()

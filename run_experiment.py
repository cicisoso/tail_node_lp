"""
Main experiment: QCNG vs baselines on multiple datasets.
Evaluates MRR, Hits@10, Hits@50 by degree group (tail/mid/head).
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch

sys.path.insert(0, '/home/soso/test2')
from src.models import QCNG, BaselineLinkPredictor, NCNBaseline
from src.data_utils import (
    load_dataset, categorize_by_degree, evaluate_by_group,
    get_cn_embeddings, compute_heuristic_scores
)
from src.trainer import QCNGTrainer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='Cora',
                        choices=['Cora', 'CiteSeer', 'PubMed', 'ogbl-collab', 'ogbl-citation2'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--k_pseudo_cn', type=int, default=3)
    parser.add_argument('--gnn_type', type=str, default='sage')
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--p1_epochs', type=int, default=200)
    parser.add_argument('--p2_epochs', type=int, default=100)
    parser.add_argument('--p3_epochs', type=int, default=100)
    parser.add_argument('--baseline_epochs', type=int, default=300)
    parser.add_argument('--max_cn', type=int, default=10)
    parser.add_argument('--tail_th', type=int, default=0, help='0 = auto')
    parser.add_argument('--head_th', type=int, default=0, help='0 = auto')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--output_dir', type=str, default='results')
    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def auto_thresholds(deg):
    """Auto-determine tail/head thresholds based on degree distribution."""
    p25 = np.percentile(deg[deg > 0], 25)
    p75 = np.percentile(deg[deg > 0], 75)
    tail_th = max(int(p25), 2)
    head_th = max(int(p75), tail_th + 2)
    return tail_th, head_th


def eval_heuristic(data, method, groups):
    """Evaluate heuristic baseline (CN or AA)."""
    pos_scores = compute_heuristic_scores(
        data.adj, data.test_pos[:, 0], data.test_pos[:, 1], method
    )
    neg_scores = np.zeros((len(data.test_pos), data.test_neg.shape[1]))
    for i in range(len(data.test_pos)):
        neg_scores[i] = compute_heuristic_scores(
            data.adj, np.full(data.test_neg.shape[1], data.test_pos[i, 0]),
            data.test_neg[i], method
        )
    return evaluate_by_group(pos_scores, neg_scores, groups)


def eval_gnn_baseline(data, device, args, groups):
    """Train and evaluate GNN + hadamard baseline."""
    x = data.x.to(device)
    ei = data.train_edge_index.to(device)
    N = data.num_nodes

    model = BaselineLinkPredictor(
        x.shape[1], args.hidden, args.gnn_type, args.num_layers
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    train_pos = data.train_pos
    src_t = torch.tensor(train_pos[:, 0], device=device)
    dst_t = torch.tensor(train_pos[:, 1], device=device)

    best_val_mrr = 0
    best_state = None

    for epoch in range(args.baseline_epochs):
        model.train()
        optimizer.zero_grad()

        batch_size = min(2048, len(train_pos))
        idx = np.random.choice(len(train_pos), batch_size, replace=False)
        b_src = src_t[idx]
        b_dst = dst_t[idx]

        pos_pred = model(x, ei, b_src, b_dst)
        neg_d = torch.randint(0, N, (batch_size,), device=device)
        neg_pred = model(x, ei, b_src, neg_d)

        loss = -torch.log(torch.sigmoid(pos_pred) + 1e-8).mean() \
               -torch.log(1 - torch.sigmoid(neg_pred) + 1e-8).mean()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 50 == 0:
            model.eval()
            with torch.no_grad():
                vp = data.val_pos[:200]
                vn = data.val_neg[:200]
                vs = model(x, ei, torch.tensor(vp[:, 0], device=device),
                           torch.tensor(vp[:, 1], device=device)).cpu().numpy()
                ns = np.zeros((len(vp), vn.shape[1]))
                for i in range(len(vp)):
                    nd = torch.tensor(vn[i], device=device)
                    si = torch.full((len(nd),), vp[i, 0], dtype=torch.long, device=device)
                    ns[i] = model(x, ei, si, nd).cpu().numpy()
                mrrs = [1.0 / ((ns[i] >= vs[i]).sum() + 1) for i in range(len(vs))]
                val_mrr = np.mean(mrrs)
            print(f"  GNN Epoch {epoch+1}, Loss: {loss.item():.4f}, Val MRR: {val_mrr:.4f}")
            if val_mrr > best_val_mrr:
                best_val_mrr = val_mrr
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)

    # Evaluate
    model.eval()
    with torch.no_grad():
        ts = torch.tensor(data.test_pos[:, 0], device=device)
        td = torch.tensor(data.test_pos[:, 1], device=device)
        pos_scores = model(x, ei, ts, td).cpu().numpy()

        neg_scores = np.zeros((len(data.test_pos), data.test_neg.shape[1]))
        for i in range(len(data.test_pos)):
            nd = torch.tensor(data.test_neg[i], device=device)
            si = torch.full((len(nd),), data.test_pos[i, 0], dtype=torch.long, device=device)
            neg_scores[i] = model(x, ei, si, nd).cpu().numpy()

    return evaluate_by_group(pos_scores, neg_scores, groups)


def eval_ncn_baseline(data, device, args, groups):
    """Train and evaluate NCN baseline (real CN only)."""
    x = data.x.to(device)
    ei = data.train_edge_index.to(device)
    N = data.num_nodes
    adj_list = data.adj_list

    model = NCNBaseline(
        x.shape[1], args.hidden, args.gnn_type, args.num_layers
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    train_pos = data.train_pos

    for epoch in range(args.baseline_epochs):
        model.train()
        optimizer.zero_grad()

        z = model.encoder(x, ei)

        batch_size = min(2048, len(train_pos))
        idx = np.random.choice(len(train_pos), batch_size, replace=False)
        b_src = torch.tensor(train_pos[idx, 0], device=device)
        b_dst = torch.tensor(train_pos[idx, 1], device=device)

        cn_embs, cn_mask = get_cn_embeddings(
            z, adj_list, train_pos[idx, 0], train_pos[idx, 1], args.max_cn, device
        )
        pos_pred = model.predictor(z[b_src], z[b_dst], cn_embs, cn_mask)

        neg_d = torch.randint(0, N, (batch_size,), device=device)
        cn_embs_neg, cn_mask_neg = get_cn_embeddings(
            z, adj_list, train_pos[idx, 0], neg_d.cpu().numpy(), args.max_cn, device
        )
        neg_pred = model.predictor(z[b_src], z[neg_d], cn_embs_neg, cn_mask_neg)

        loss = -torch.log(torch.sigmoid(pos_pred) + 1e-8).mean() \
               -torch.log(1 - torch.sigmoid(neg_pred) + 1e-8).mean()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 50 == 0:
            print(f"  NCN Epoch {epoch+1}, Loss: {loss.item():.4f}")

    # Evaluate
    model.eval()
    with torch.no_grad():
        z = model.encoder(x, ei)
        ts = torch.tensor(data.test_pos[:, 0], device=device)
        td = torch.tensor(data.test_pos[:, 1], device=device)

        cn_embs, cn_mask = get_cn_embeddings(
            z, adj_list, data.test_pos[:, 0], data.test_pos[:, 1], args.max_cn, device
        )
        pos_scores = model.predictor(z[ts], z[td], cn_embs, cn_mask).cpu().numpy()

        neg_scores = np.zeros((len(data.test_pos), data.test_neg.shape[1]))
        for i in range(len(data.test_pos)):
            nd = torch.tensor(data.test_neg[i], device=device)
            si = torch.full((len(nd),), data.test_pos[i, 0], dtype=torch.long, device=device)
            cn_e, cn_m = get_cn_embeddings(
                z, adj_list, np.full(len(nd), data.test_pos[i, 0]),
                data.test_neg[i], args.max_cn, device
            )
            neg_scores[i] = model.predictor(z[si], z[nd], cn_e, cn_m).cpu().numpy()

    return evaluate_by_group(pos_scores, neg_scores, groups)


def eval_qcng(data, device, args, groups):
    """Train and evaluate QCNG."""
    model = QCNG(
        in_dim=data.x.shape[1], hidden_dim=args.hidden,
        k_pseudo_cn=args.k_pseudo_cn, gnn_type=args.gnn_type,
        num_layers=args.num_layers
    ).to(device)

    trainer = QCNGTrainer(model, data, device, lr=args.lr, max_cn=args.max_cn,
                          recon_weight=0.0)  # No recon loss — pure LP-driven generation
    total_epochs = args.p1_epochs + args.p2_epochs + args.p3_epochs
    val_mrr = trainer.train_full(epochs=total_epochs, log_interval=50)

    # Evaluate
    model.eval()
    x = data.x.to(device)
    ei = data.train_edge_index.to(device)
    adj_list = data.adj_list

    with torch.no_grad():
        z = model.encode(x, ei)
        ts = torch.tensor(data.test_pos[:, 0], device=device)
        td = torch.tensor(data.test_pos[:, 1], device=device)

        pseudo_cns = model.generate_pseudo_cns(z, ts, td, adj_list)
        cn_embs, cn_mask = get_cn_embeddings(
            z, adj_list, data.test_pos[:, 0], data.test_pos[:, 1], args.max_cn, device
        )
        pos_scores = model.predict(z, ts, td, pseudo_cns, cn_embs, cn_mask).cpu().numpy()

        neg_scores = np.zeros((len(data.test_pos), data.test_neg.shape[1]))
        for i in range(len(data.test_pos)):
            nd = torch.tensor(data.test_neg[i], device=device)
            si = torch.full((len(nd),), data.test_pos[i, 0], dtype=torch.long, device=device)
            p_cn = model.generate_pseudo_cns(z, si, nd, adj_list)
            cn_e, cn_m = get_cn_embeddings(
                z, adj_list, np.full(len(nd), data.test_pos[i, 0]),
                data.test_neg[i], args.max_cn, device
            )
            neg_scores[i] = model.predict(z, si, nd, p_cn, cn_e, cn_m).cpu().numpy()

    return evaluate_by_group(pos_scores, neg_scores, groups)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    print(f"{'='*60}")
    print(f"Dataset: {args.dataset}, Seed: {args.seed}")
    print(f"Hidden: {args.hidden}, K pseudo-CN: {args.k_pseudo_cn}")
    print(f"{'='*60}")

    # Load data
    data = load_dataset(args.dataset, seed=args.seed)
    print(f"Nodes: {data.num_nodes}, Train edges: {len(data.train_pos)}")
    print(f"Test edges: {len(data.test_pos)}, Val edges: {len(data.val_pos)}")

    # Auto thresholds
    if args.tail_th == 0 or args.head_th == 0:
        args.tail_th, args.head_th = auto_thresholds(data.deg)
    print(f"Tail threshold: {args.tail_th}, Head threshold: {args.head_th}")

    # Degree groups
    groups = categorize_by_degree(data.test_pos, data.deg, args.tail_th, args.head_th)
    for g, m in groups.items():
        print(f"  {g}: {m.sum()} test edges")

    os.makedirs(args.output_dir, exist_ok=True)
    all_results = {'args': vars(args), 'methods': {}}

    # ============================================================
    # 1. Heuristic baselines
    # ============================================================
    print("\n--- CN Baseline ---")
    t0 = time.time()
    cn_results = eval_heuristic(data, 'cn', groups)
    all_results['methods']['CN'] = cn_results
    print(f"  Time: {time.time()-t0:.1f}s")
    for g, v in cn_results.items():
        print(f"  {g}: MRR={v['mrr']}, Hits@10={v.get('hits@10', -1)}")

    print("\n--- AA Baseline ---")
    t0 = time.time()
    aa_results = eval_heuristic(data, 'aa', groups)
    all_results['methods']['AA'] = aa_results
    print(f"  Time: {time.time()-t0:.1f}s")
    for g, v in aa_results.items():
        print(f"  {g}: MRR={v['mrr']}, Hits@10={v.get('hits@10', -1)}")

    # ============================================================
    # 2. GNN baseline
    # ============================================================
    print("\n--- GNN (SAGE+Hadamard) Baseline ---")
    t0 = time.time()
    gnn_results = eval_gnn_baseline(data, device, args, groups)
    all_results['methods']['GNN'] = gnn_results
    print(f"  Time: {time.time()-t0:.1f}s")
    for g, v in gnn_results.items():
        print(f"  {g}: MRR={v['mrr']}, Hits@10={v.get('hits@10', -1)}")

    # ============================================================
    # 3. NCN baseline (real CN only)
    # ============================================================
    print("\n--- NCN Baseline (Real CN) ---")
    t0 = time.time()
    ncn_results = eval_ncn_baseline(data, device, args, groups)
    all_results['methods']['NCN'] = ncn_results
    print(f"  Time: {time.time()-t0:.1f}s")
    for g, v in ncn_results.items():
        print(f"  {g}: MRR={v['mrr']}, Hits@10={v.get('hits@10', -1)}")

    # ============================================================
    # 4. QCNG (ours)
    # ============================================================
    print("\n--- QCNG (Ours) ---")
    t0 = time.time()
    qcng_results = eval_qcng(data, device, args, groups)
    all_results['methods']['QCNG'] = qcng_results
    print(f"  Time: {time.time()-t0:.1f}s")
    for g, v in qcng_results.items():
        print(f"  {g}: MRR={v['mrr']}, Hits@10={v.get('hits@10', -1)}")

    # ============================================================
    # Summary table
    # ============================================================
    print(f"\n{'='*80}")
    print(f"SUMMARY: {args.dataset} (seed={args.seed})")
    print(f"{'='*80}")
    print(f"{'Method':<12} {'All MRR':<10} {'Tail MRR':<10} {'Mid MRR':<10} {'Head MRR':<10} {'Tail H@10':<10}")
    print("-" * 62)
    for method_name in ['CN', 'AA', 'GNN', 'NCN', 'QCNG']:
        r = all_results['methods'].get(method_name, {})
        a = r.get('all', {}).get('mrr', -1)
        t = r.get('tail', {}).get('mrr', -1)
        m = r.get('mid', {}).get('mrr', -1)
        h = r.get('head', {}).get('mrr', -1)
        th = r.get('tail', {}).get('hits@10', -1)
        print(f"{method_name:<12} {a:<10.4f} {t:<10.4f} {m:<10.4f} {h:<10.4f} {th:<10.4f}")

    # Highlight improvement
    ncn_tail = all_results['methods'].get('NCN', {}).get('tail', {}).get('mrr', 0)
    qcng_tail = all_results['methods'].get('QCNG', {}).get('tail', {}).get('mrr', 0)
    if ncn_tail > 0:
        impr = (qcng_tail - ncn_tail) / ncn_tail * 100
        print(f"\nQCNG tail improvement over NCN: {impr:+.1f}%")

    gnn_tail = all_results['methods'].get('GNN', {}).get('tail', {}).get('mrr', 0)
    if gnn_tail > 0:
        impr = (qcng_tail - gnn_tail) / gnn_tail * 100
        print(f"QCNG tail improvement over GNN: {impr:+.1f}%")

    # Save
    out_file = os.path.join(args.output_dir, f'{args.dataset}_seed{args.seed}.json')
    with open(out_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_file}")


if __name__ == '__main__':
    main()

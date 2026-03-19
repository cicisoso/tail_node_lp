"""
Extended experiment: adds NCNC and LTLP baselines + OGB-scale datasets.
Builds on run_experiment.py with additional baselines.
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/home/soso/test2')
from src.models import QCNG, BaselineLinkPredictor
from src.baselines import NCNCModel, LTLPModel
from src.data_utils import (
    load_dataset, categorize_by_degree, evaluate_by_group,
    get_cn_embeddings, compute_heuristic_scores
)
from src.trainer import QCNGTrainer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='Cora')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--output_dir', type=str, default='results_final')
    parser.add_argument('--methods', type=str, default='CN,AA,GNN,NCN_real,NCNC,LTLP,QCNG',
                        help='Comma-separated list of methods to run')
    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def auto_thresholds(deg):
    p25 = np.percentile(deg[deg > 0], 25)
    p75 = np.percentile(deg[deg > 0], 75)
    return max(int(p25), 2), max(int(p75), max(int(p25), 2) + 2)


def eval_heuristic(data, method, groups):
    pos_scores = compute_heuristic_scores(
        data.adj, data.test_pos[:, 0], data.test_pos[:, 1], method)
    neg_scores = np.zeros((len(data.test_pos), data.test_neg.shape[1]))
    for i in range(len(data.test_pos)):
        neg_scores[i] = compute_heuristic_scores(
            data.adj, np.full(data.test_neg.shape[1], data.test_pos[i, 0]),
            data.test_neg[i], method)
    return evaluate_by_group(pos_scores, neg_scores, groups)


def train_and_eval_gnn(data, device, args, groups):
    x = data.x.to(device)
    ei = data.train_edge_index.to(device)
    N = data.num_nodes
    model = BaselineLinkPredictor(x.shape[1], args.hidden, 'sage', 2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    train_pos = data.train_pos

    best_val, best_state = 0, None
    for ep in range(args.epochs):
        model.train()
        opt.zero_grad()
        bs = min(2048, len(train_pos))
        idx = np.random.choice(len(train_pos), bs, replace=False)
        s = torch.tensor(train_pos[idx, 0], device=device)
        d = torch.tensor(train_pos[idx, 1], device=device)
        pp = model(x, ei, s, d)
        nd = torch.randint(0, N, (bs,), device=device)
        np_ = model(x, ei, s, nd)
        loss = -torch.log(torch.sigmoid(pp)+1e-8).mean() - torch.log(1-torch.sigmoid(np_)+1e-8).mean()
        loss.backward()
        opt.step()
        if (ep+1) % 100 == 0:
            model.eval()
            with torch.no_grad():
                vp = data.val_pos[:200]; vn = data.val_neg[:200]
                vs = model(x, ei, torch.tensor(vp[:, 0], device=device), torch.tensor(vp[:, 1], device=device)).cpu().numpy()
                ns = np.zeros((len(vp), vn.shape[1]))
                for i in range(len(vp)):
                    si = torch.full((vn.shape[1],), vp[i, 0], dtype=torch.long, device=device)
                    ns[i] = model(x, ei, si, torch.tensor(vn[i], device=device)).cpu().numpy()
                mrr = np.mean([1.0/((ns[i]>=vs[i]).sum()+1) for i in range(len(vs))])
            if mrr > best_val:
                best_val = mrr
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state: model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        ts = torch.tensor(data.test_pos[:, 0], device=device)
        td = torch.tensor(data.test_pos[:, 1], device=device)
        pos_s = model(x, ei, ts, td).cpu().numpy()
        neg_s = np.zeros((len(data.test_pos), data.test_neg.shape[1]))
        for i in range(len(data.test_pos)):
            si = torch.full((data.test_neg.shape[1],), data.test_pos[i, 0], dtype=torch.long, device=device)
            neg_s[i] = model(x, ei, si, torch.tensor(data.test_neg[i], device=device)).cpu().numpy()
    return evaluate_by_group(pos_s, neg_s, groups)


def train_and_eval_ncnc(data, device, args, groups):
    """Train and evaluate NCNC baseline."""
    x = data.x.to(device)
    ei = data.train_edge_index.to(device)
    N = data.num_nodes
    adj_list = data.adj_list

    model = NCNCModel(x.shape[1], args.hidden, num_layers=3, dropout=0.5, use_completion=True).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    train_pos = data.train_pos

    # Pre-compute soft CN weights (simple: use degree as proxy initially)
    cn_weight = torch.zeros(N, device=device)
    deg_t = torch.tensor(data.deg, dtype=torch.float32, device=device)
    cn_weight = torch.sigmoid(deg_t / deg_t.mean() - 1)  # higher degree → higher weight

    best_val, best_state = 0, None
    for ep in range(args.epochs):
        model.train()
        opt.zero_grad()
        bs = min(2048, len(train_pos))
        idx = np.random.choice(len(train_pos), bs, replace=False)
        s = torch.tensor(train_pos[idx, 0], device=device)
        d = torch.tensor(train_pos[idx, 1], device=device)
        pp = model(x, ei, s, d, adj_list, cn_weight)
        nd = torch.randint(0, N, (bs,), device=device)
        np_ = model(x, ei, s, nd, adj_list, cn_weight)
        loss = -torch.log(torch.sigmoid(pp)+1e-8).mean() - torch.log(1-torch.sigmoid(np_)+1e-8).mean()
        loss.backward()
        opt.step()

        # Update soft CN weights periodically using model predictions
        if (ep+1) % 50 == 0:
            model.eval()
            with torch.no_grad():
                z = model.encoder(x, ei)
                # Sample random edges and score them
                sample_s = torch.randint(0, N, (1000,), device=device)
                sample_d = torch.randint(0, N, (1000,), device=device)
                sample_scores = model.predictor(z, sample_s, sample_d, adj_list, None)
                # Update cn_weight using node participation in high-scoring pairs
                for i in range(len(sample_s)):
                    sc = torch.sigmoid(sample_scores[i]).item()
                    cn_weight[sample_s[i]] = 0.9 * cn_weight[sample_s[i]] + 0.1 * sc
                    cn_weight[sample_d[i]] = 0.9 * cn_weight[sample_d[i]] + 0.1 * sc

        if (ep+1) % 100 == 0:
            model.eval()
            with torch.no_grad():
                vp = data.val_pos[:200]; vn = data.val_neg[:200]
                vs_t = torch.tensor(vp[:, 0], device=device)
                vd_t = torch.tensor(vp[:, 1], device=device)
                vs = model(x, ei, vs_t, vd_t, adj_list, cn_weight).cpu().numpy()
                ns = np.zeros((len(vp), vn.shape[1]))
                for i in range(len(vp)):
                    si = torch.full((vn.shape[1],), vp[i, 0], dtype=torch.long, device=device)
                    nd_t = torch.tensor(vn[i], device=device)
                    ns[i] = model(x, ei, si, nd_t, adj_list, cn_weight).cpu().numpy()
                mrr = np.mean([1.0/((ns[i]>=vs[i]).sum()+1) for i in range(len(vs))])
            print(f"  NCNC Epoch {ep+1}, Val MRR: {mrr:.4f}")
            if mrr > best_val:
                best_val = mrr
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state: model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        ts = torch.tensor(data.test_pos[:, 0], device=device)
        td = torch.tensor(data.test_pos[:, 1], device=device)
        pos_s = model(x, ei, ts, td, adj_list, cn_weight).cpu().numpy()
        neg_s = np.zeros((len(data.test_pos), data.test_neg.shape[1]))
        for i in range(len(data.test_pos)):
            si = torch.full((data.test_neg.shape[1],), data.test_pos[i, 0], dtype=torch.long, device=device)
            nd_t = torch.tensor(data.test_neg[i], device=device)
            neg_s[i] = model(x, ei, si, nd_t, adj_list, cn_weight).cpu().numpy()
    return evaluate_by_group(pos_s, neg_s, groups)


def train_and_eval_ltlp(data, device, args, groups):
    """Train and evaluate LTLP baseline."""
    x = data.x.to(device)
    ei = data.train_edge_index.to(device)
    N = data.num_nodes
    adj_list = data.adj_list
    deg = data.deg

    model = LTLPModel(x.shape[1], args.hidden, num_layers=2, dropout=0.3).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    train_pos = data.train_pos

    best_val, best_state = 0, None
    for ep in range(args.epochs):
        model.train()
        opt.zero_grad()
        bs = min(2048, len(train_pos))
        idx = np.random.choice(len(train_pos), bs, replace=False)
        s = torch.tensor(train_pos[idx, 0], device=device)
        d = torch.tensor(train_pos[idx, 1], device=device)

        pp = model(x, ei, s, d, adj_list, deg)
        nd = torch.randint(0, N, (bs,), device=device)
        np_ = model(x, ei, s, nd, adj_list, deg)

        lp_loss = -torch.log(torch.sigmoid(pp)+1e-8).mean() - torch.log(1-torch.sigmoid(np_)+1e-8).mean()

        # REM: alignment loss
        z = model.encode(x, ei)
        align_loss = model.alignment_loss(z, train_pos, adj_list, deg, device)

        loss = lp_loss + 0.1 * align_loss
        loss.backward()
        opt.step()

        if (ep+1) % 100 == 0:
            model.eval()
            with torch.no_grad():
                vp = data.val_pos[:200]; vn = data.val_neg[:200]
                vs = model(x, ei, torch.tensor(vp[:, 0], device=device),
                          torch.tensor(vp[:, 1], device=device)).cpu().numpy()
                ns = np.zeros((len(vp), vn.shape[1]))
                for i in range(len(vp)):
                    si = torch.full((vn.shape[1],), vp[i, 0], dtype=torch.long, device=device)
                    ns[i] = model(x, ei, si, torch.tensor(vn[i], device=device)).cpu().numpy()
                mrr = np.mean([1.0/((ns[i]>=vs[i]).sum()+1) for i in range(len(vs))])
            print(f"  LTLP Epoch {ep+1}, Val MRR: {mrr:.4f}")
            if mrr > best_val:
                best_val = mrr
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state: model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        ts = torch.tensor(data.test_pos[:, 0], device=device)
        td = torch.tensor(data.test_pos[:, 1], device=device)
        pos_s = model(x, ei, ts, td).cpu().numpy()
        neg_s = np.zeros((len(data.test_pos), data.test_neg.shape[1]))
        for i in range(len(data.test_pos)):
            si = torch.full((data.test_neg.shape[1],), data.test_pos[i, 0], dtype=torch.long, device=device)
            neg_s[i] = model(x, ei, si, torch.tensor(data.test_neg[i], device=device)).cpu().numpy()
    return evaluate_by_group(pos_s, neg_s, groups)


def train_and_eval_qcng(data, device, args, groups):
    from src.models import QCNG
    model = QCNG(data.x.shape[1], args.hidden, k_pseudo_cn=3, gnn_type='sage').to(device)
    trainer = QCNGTrainer(model, data, device, lr=args.lr, recon_weight=0.1)
    trainer.train_full(epochs=args.epochs, log_interval=100)

    model.eval()
    x = data.x.to(device)
    ei = data.train_edge_index.to(device)
    adj_list = data.adj_list

    with torch.no_grad():
        z = model.encode(x, ei)
        ts = torch.tensor(data.test_pos[:, 0], device=device)
        td = torch.tensor(data.test_pos[:, 1], device=device)
        pseudo_cns = model.generate_pseudo_cns(z, ts, td, adj_list)
        cn_embs, cn_mask = get_cn_embeddings(z, adj_list, data.test_pos[:, 0], data.test_pos[:, 1], 10, device)
        pos_s = model.predict(z, ts, td, pseudo_cns, cn_embs, cn_mask).cpu().numpy()

        neg_s = np.zeros((len(data.test_pos), data.test_neg.shape[1]))
        for i in range(len(data.test_pos)):
            nd = torch.tensor(data.test_neg[i], device=device)
            si = torch.full((len(nd),), data.test_pos[i, 0], dtype=torch.long, device=device)
            p_cn = model.generate_pseudo_cns(z, si, nd, adj_list)
            cn_e, cn_m = get_cn_embeddings(z, adj_list, np.full(len(nd), data.test_pos[i, 0]), data.test_neg[i], 10, device)
            neg_s[i] = model.predict(z, si, nd, p_cn, cn_e, cn_m).cpu().numpy()
    return evaluate_by_group(pos_s, neg_s, groups)


def train_and_eval_ncn_real(data, device, args, groups):
    """NCN with real CNs only (no completion)."""
    x = data.x.to(device)
    ei = data.train_edge_index.to(device)
    N = data.num_nodes
    adj_list = data.adj_list

    model = NCNCModel(x.shape[1], args.hidden, num_layers=3, dropout=0.5, use_completion=False).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    train_pos = data.train_pos

    best_val, best_state = 0, None
    for ep in range(args.epochs):
        model.train()
        opt.zero_grad()
        bs = min(2048, len(train_pos))
        idx = np.random.choice(len(train_pos), bs, replace=False)
        s = torch.tensor(train_pos[idx, 0], device=device)
        d = torch.tensor(train_pos[idx, 1], device=device)
        pp = model(x, ei, s, d, adj_list, None)
        nd = torch.randint(0, N, (bs,), device=device)
        np_ = model(x, ei, s, nd, adj_list, None)
        loss = -torch.log(torch.sigmoid(pp)+1e-8).mean() - torch.log(1-torch.sigmoid(np_)+1e-8).mean()
        loss.backward()
        opt.step()

        if (ep+1) % 100 == 0:
            model.eval()
            with torch.no_grad():
                vp = data.val_pos[:200]; vn = data.val_neg[:200]
                vs = model(x, ei, torch.tensor(vp[:, 0], device=device),
                          torch.tensor(vp[:, 1], device=device), adj_list, None).cpu().numpy()
                ns = np.zeros((len(vp), vn.shape[1]))
                for i in range(len(vp)):
                    si = torch.full((vn.shape[1],), vp[i, 0], dtype=torch.long, device=device)
                    ns[i] = model(x, ei, si, torch.tensor(vn[i], device=device), adj_list, None).cpu().numpy()
                mrr = np.mean([1.0/((ns[i]>=vs[i]).sum()+1) for i in range(len(vs))])
            if mrr > best_val:
                best_val = mrr
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state: model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        ts = torch.tensor(data.test_pos[:, 0], device=device)
        td = torch.tensor(data.test_pos[:, 1], device=device)
        pos_s = model(x, ei, ts, td, adj_list, None).cpu().numpy()
        neg_s = np.zeros((len(data.test_pos), data.test_neg.shape[1]))
        for i in range(len(data.test_pos)):
            si = torch.full((data.test_neg.shape[1],), data.test_pos[i, 0], dtype=torch.long, device=device)
            neg_s[i] = model(x, ei, si, torch.tensor(data.test_neg[i], device=device), adj_list, None).cpu().numpy()
    return evaluate_by_group(pos_s, neg_s, groups)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    methods = args.methods.split(',')

    print(f"{'='*60}")
    print(f"Dataset: {args.dataset}, Seed: {args.seed}")
    print(f"Methods: {methods}")
    print(f"{'='*60}")

    data = load_dataset(args.dataset, seed=args.seed)
    print(f"Nodes: {data.num_nodes}, Train edges: {len(data.train_pos)}")

    tail_th, head_th = auto_thresholds(data.deg)
    print(f"Tail threshold: {tail_th}, Head threshold: {head_th}")

    groups = categorize_by_degree(data.test_pos, data.deg, tail_th, head_th)
    for g, m in groups.items():
        print(f"  {g}: {m.sum()} test edges")

    os.makedirs(args.output_dir, exist_ok=True)
    all_results = {'args': vars(args), 'methods': {}}

    method_fns = {
        'CN': lambda: eval_heuristic(data, 'cn', groups),
        'AA': lambda: eval_heuristic(data, 'aa', groups),
        'GNN': lambda: train_and_eval_gnn(data, device, args, groups),
        'NCN_real': lambda: train_and_eval_ncn_real(data, device, args, groups),
        'NCNC': lambda: train_and_eval_ncnc(data, device, args, groups),
        'LTLP': lambda: train_and_eval_ltlp(data, device, args, groups),
        'QCNG': lambda: train_and_eval_qcng(data, device, args, groups),
    }

    for method in methods:
        if method not in method_fns:
            print(f"  Unknown method: {method}, skipping")
            continue
        print(f"\n--- {method} ---")
        t0 = time.time()
        set_seed(args.seed)
        results = method_fns[method]()
        all_results['methods'][method] = results
        print(f"  Time: {time.time()-t0:.1f}s")
        for g, v in results.items():
            print(f"  {g}: MRR={v['mrr']}, H@10={v.get('hits@10', -1)}")

    # Summary
    print(f"\n{'='*90}")
    print(f"SUMMARY: {args.dataset} (seed={args.seed})")
    print(f"{'='*90}")
    print(f"{'Method':<12} {'All MRR':<10} {'Tail MRR':<10} {'Mid MRR':<10} {'Head MRR':<10} {'Tail H@10':<10}")
    print("-" * 62)
    for m in methods:
        r = all_results['methods'].get(m, {})
        a = r.get('all', {}).get('mrr', -1)
        t = r.get('tail', {}).get('mrr', -1)
        mid = r.get('mid', {}).get('mrr', -1)
        h = r.get('head', {}).get('mrr', -1)
        th = r.get('tail', {}).get('hits@10', -1)
        print(f"{m:<12} {a:<10.4f} {t:<10.4f} {mid:<10.4f} {h:<10.4f} {th:<10.4f}")

    out_file = os.path.join(args.output_dir, f'{args.dataset}_seed{args.seed}.json')
    with open(out_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_file}")


if __name__ == '__main__':
    main()

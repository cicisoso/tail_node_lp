"""
Pilot 1: Censored-Tail Benchmark
=================================
Diagnostic experiment: artificially censor head nodes into tail nodes by hiding
a fraction of their edges, then test whether existing LP methods still work.

If tail-LP gains from existing methods (NCNC-style CN completion, heuristics)
shrink sharply on censored tails vs natural tails, the gains are semantic/popularity
artifacts. If gains persist, methods genuinely solve sparse-evidence LP.

Datasets: ogbl-collab (collaborative network)
Method: Compare CN, AA, GCN+hadamard, and NCNC-style features on:
  - Natural tail nodes (degree <= 5)
  - Natural head nodes (degree > 20)
  - Censored head nodes (head nodes with edges hidden to match tail degree distribution)
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from ogb.linkproppred import PygLinkPropPredDataset, Evaluator
from torch_geometric.utils import to_undirected, degree
from torch_geometric.nn import GCNConv
from scipy.sparse import csr_matrix
from collections import defaultdict

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='ogbl-collab')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--batch_size', type=int, default=65536)
    parser.add_argument('--tail_threshold', type=int, default=5)
    parser.add_argument('--head_threshold', type=int, default=20)
    parser.add_argument('--censor_fraction', type=float, default=0.8,
                        help='Fraction of head node edges to hide for censoring')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--output', type=str, default='pilot1_results.json')
    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_cn_aa(adj, src, dst):
    """Compute Common Neighbors and Adamic-Adar for given edges."""
    cn_scores = []
    aa_scores = []
    for s, d in zip(src, dst):
        s_neighbors = set(adj[s].indices)
        d_neighbors = set(adj[d].indices)
        common = s_neighbors & d_neighbors
        cn_scores.append(len(common))
        aa_score = 0.0
        for c in common:
            deg_c = adj[c].nnz
            if deg_c > 1:
                aa_score += 1.0 / np.log(deg_c)
        aa_scores.append(aa_score)
    return np.array(cn_scores), np.array(aa_scores)


class GCNLinkPredictor(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        self.lin = torch.nn.Linear(hidden_channels, 1)

    def encode(self, x, edge_index):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=0.5, training=self.training)
        x = self.convs[-1](x, edge_index)
        return x

    def decode(self, z, src, dst):
        return (z[src] * z[dst]).sum(dim=-1)

    def forward(self, x, edge_index, src, dst):
        z = self.encode(x, edge_index)
        return self.decode(z, src, dst)


def censor_head_nodes(edge_index, num_nodes, head_mask, censor_fraction, seed=42):
    """
    For head nodes, randomly hide censor_fraction of their edges.
    Returns: censored_edge_index, hidden_edges
    """
    rng = np.random.RandomState(seed)
    edge_index_np = edge_index.cpu().numpy()
    src, dst = edge_index_np[0], edge_index_np[1]

    head_node_set = set(np.where(head_mask.cpu().numpy())[0])

    # Find edges incident to head nodes
    keep_mask = np.ones(len(src), dtype=bool)
    hidden_src, hidden_dst = [], []

    # Group edges by head node
    head_edges = defaultdict(list)
    for i, (s, d) in enumerate(zip(src, dst)):
        if s in head_node_set:
            head_edges[s].append(i)
        if d in head_node_set:
            head_edges[d].append(i)

    for node, edge_ids in head_edges.items():
        edge_ids = list(set(edge_ids))
        n_hide = int(len(edge_ids) * censor_fraction)
        if n_hide > 0:
            hide_ids = rng.choice(edge_ids, size=n_hide, replace=False)
            for idx in hide_ids:
                keep_mask[idx] = False
                hidden_src.append(src[idx])
                hidden_dst.append(dst[idx])

    censored_edge_index = torch.tensor(
        np.stack([src[keep_mask], dst[keep_mask]]), dtype=torch.long
    )

    return censored_edge_index


def evaluate_by_group(scores, labels, src_nodes, dst_nodes, deg, tail_th, head_th, head_mask_np):
    """Evaluate Hits@50 for different node groups."""
    from sklearn.metrics import roc_auc_score

    results = {}

    # Categorize edges by endpoint degree
    src_deg = deg[src_nodes]
    dst_deg = deg[dst_nodes]
    min_deg = np.minimum(src_deg, dst_deg)

    # Natural tail: both endpoints have degree <= tail_th
    tail_mask = min_deg <= tail_th
    # Natural head: both endpoints have degree > head_th
    head_mask_edges = min_deg > head_th
    # Censored head: at least one endpoint is a censored head node
    src_is_head = head_mask_np[src_nodes]
    dst_is_head = head_mask_np[dst_nodes]
    censored_mask = src_is_head | dst_is_head

    for name, mask in [('all', np.ones(len(scores), dtype=bool)),
                       ('natural_tail', tail_mask),
                       ('natural_head', head_mask_edges),
                       ('censored_head', censored_mask)]:
        if mask.sum() < 10:
            results[name] = {'count': int(mask.sum()), 'hits50': -1, 'auc': -1}
            continue
        s = scores[mask]
        l = labels[mask]
        # Hits@50
        if l.sum() > 0 and (1 - l).sum() > 0:
            auc = roc_auc_score(l, s)
        else:
            auc = -1
        # Simple hits@50: for each positive, count how many negatives score lower
        pos_scores = s[l == 1]
        neg_scores = s[l == 0]
        if len(pos_scores) > 0 and len(neg_scores) > 0:
            hits = 0
            for ps in pos_scores:
                rank = (neg_scores >= ps).sum()
                if rank < 50:
                    hits += 1
            hits50 = hits / len(pos_scores)
        else:
            hits50 = -1

        results[name] = {
            'count': int(mask.sum()),
            'n_pos': int(l.sum()),
            'n_neg': int((1 - l).sum()),
            'hits50': round(float(hits50), 4) if hits50 != -1 else -1,
            'auc': round(float(auc), 4) if auc != -1 else -1
        }

    return results


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    print(f"=== Pilot 1: Censored-Tail Benchmark ===")
    print(f"Dataset: {args.dataset}, Seed: {args.seed}")
    print(f"Tail threshold: degree <= {args.tail_threshold}")
    print(f"Head threshold: degree > {args.head_threshold}")
    print(f"Censor fraction: {args.censor_fraction}")

    # Load dataset
    print("\nLoading dataset...")
    dataset = PygLinkPropPredDataset(name=args.dataset, root='/home/soso/test2/data')
    data = dataset[0]

    # Use the latest year's edges for ogbl-collab
    split_edge = dataset.get_edge_split()
    train_edge = split_edge['train']
    valid_edge = split_edge['valid']
    test_edge = split_edge['test']

    num_nodes = data.num_nodes
    print(f"Nodes: {num_nodes}, Train edges: {train_edge['edge'].shape[0]}")

    # Build edge index
    train_src = train_edge['edge'][:, 0]
    train_dst = train_edge['edge'][:, 1]
    edge_index = torch.stack([
        torch.cat([train_src, train_dst]),
        torch.cat([train_dst, train_src])
    ])

    # Compute degree on original graph
    deg = degree(edge_index[0], num_nodes=num_nodes).cpu().numpy().astype(int)
    print(f"Degree stats: min={deg.min()}, max={deg.max()}, mean={deg.mean():.1f}, median={np.median(deg):.0f}")

    tail_mask = torch.tensor(deg <= args.tail_threshold)
    head_mask = torch.tensor(deg > args.head_threshold)
    print(f"Tail nodes (deg<={args.tail_threshold}): {tail_mask.sum().item()} ({100*tail_mask.float().mean():.1f}%)")
    print(f"Head nodes (deg>{args.head_threshold}): {head_mask.sum().item()} ({100*head_mask.float().mean():.1f}%)")

    # Create censored graph
    print(f"\nCensoring head nodes (hiding {args.censor_fraction*100:.0f}% of their edges)...")
    censored_edge_index = censor_head_nodes(
        edge_index, num_nodes, head_mask, args.censor_fraction, args.seed
    )
    censored_deg = degree(censored_edge_index[0], num_nodes=num_nodes).cpu().numpy().astype(int)
    head_idx = np.where(head_mask.numpy())[0]
    print(f"Head nodes original avg degree: {deg[head_idx].mean():.1f}")
    print(f"Head nodes censored avg degree: {censored_deg[head_idx].mean():.1f}")
    print(f"Tail nodes avg degree: {deg[np.where(tail_mask.numpy())[0]].mean():.1f}")

    # Build adjacency matrices
    edge_np = edge_index.numpy()
    adj_original = csr_matrix(
        (np.ones(edge_np.shape[1]), (edge_np[0], edge_np[1])),
        shape=(num_nodes, num_nodes)
    )
    cens_np = censored_edge_index.numpy()
    adj_censored = csr_matrix(
        (np.ones(cens_np.shape[1]), (cens_np[0], cens_np[1])),
        shape=(num_nodes, num_nodes)
    )

    # Prepare test edges
    test_src = test_edge['edge'][:, 0].numpy()
    test_dst = test_edge['edge'][:, 1].numpy()
    test_neg_dst = test_edge['edge_neg'][:, 1].numpy() if 'edge_neg' in test_edge else None

    # For evaluation, create positive + negative labels
    n_test = len(test_src)
    if test_neg_dst is not None:
        n_neg = test_edge['edge_neg'].shape[0]
        all_src = np.concatenate([test_src, test_edge['edge_neg'][:, 0].numpy()])
        all_dst = np.concatenate([test_dst, test_neg_dst])
        labels = np.concatenate([np.ones(n_test), np.zeros(n_neg)])
    else:
        # Generate random negatives
        rng = np.random.RandomState(args.seed + 1)
        neg_dst = rng.randint(0, num_nodes, size=n_test)
        all_src = np.concatenate([test_src, test_src])
        all_dst = np.concatenate([test_dst, neg_dst])
        labels = np.concatenate([np.ones(n_test), np.zeros(n_test)])

    head_mask_np = head_mask.numpy()

    print(f"\nTest edges: {n_test} positive, {len(labels) - n_test} negative")

    # ============================================================
    # Experiment 1: Heuristic methods (CN, AA) on original vs censored
    # ============================================================
    results = {}

    print("\n--- Heuristic Methods ---")
    for graph_name, adj in [('original', adj_original), ('censored', adj_censored)]:
        print(f"\nComputing CN/AA on {graph_name} graph...")
        cn_scores, aa_scores = compute_cn_aa(adj, all_src[:2000], all_dst[:2000])

        # Use subset for speed
        sub_labels = labels[:2000]
        sub_src = all_src[:2000]
        sub_dst = all_dst[:2000]

        for method_name, scores in [('CN', cn_scores), ('AA', aa_scores)]:
            key = f"{method_name}_{graph_name}"
            group_results = evaluate_by_group(
                scores, sub_labels, sub_src, sub_dst,
                deg if graph_name == 'original' else censored_deg,
                args.tail_threshold, args.head_threshold, head_mask_np
            )
            results[key] = group_results
            print(f"  {key}:")
            for g, v in group_results.items():
                print(f"    {g}: AUC={v['auc']}, Hits@50={v['hits50']}, count={v['count']}")

    # ============================================================
    # Experiment 2: GCN-based LP on original vs censored
    # ============================================================
    print("\n--- GCN Link Predictor ---")

    # Use node features if available, else use degree as feature
    if data.x is not None:
        x = data.x.float().to(device)
    else:
        x = torch.eye(min(num_nodes, 1000), device=device)
        # Use degree + random features for scalability
        x = torch.zeros(num_nodes, 128, device=device)
        x[:, 0] = torch.tensor(deg, dtype=torch.float32, device=device)
        torch.manual_seed(args.seed)
        x[:, 1:] = torch.randn(num_nodes, 127, device=device) * 0.01

    for graph_name, ei in [('original', edge_index), ('censored', censored_edge_index)]:
        print(f"\nTraining GCN on {graph_name} graph...")
        ei_device = ei.to(device)

        model = GCNLinkPredictor(x.shape[1], args.hidden).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        # Training
        model.train()
        train_src_t = train_src.to(device)
        train_dst_t = train_dst.to(device)

        for epoch in range(args.epochs):
            optimizer.zero_grad()

            # Positive edges
            pos_pred = model(x, ei_device, train_src_t, train_dst_t)

            # Random negative edges
            neg_dst_t = torch.randint(0, num_nodes, (len(train_src_t),), device=device)
            neg_pred = model(x, ei_device, train_src_t, neg_dst_t)

            loss = -torch.log(torch.sigmoid(pos_pred) + 1e-8).mean() \
                   -torch.log(1 - torch.sigmoid(neg_pred) + 1e-8).mean()
            loss.backward()
            optimizer.step()

            if (epoch + 1) % 20 == 0:
                print(f"  Epoch {epoch+1}/{args.epochs}, Loss: {loss.item():.4f}")

        # Evaluation
        model.eval()
        with torch.no_grad():
            z = model.encode(x, ei_device)
            test_src_t = torch.tensor(all_src[:2000], device=device)
            test_dst_t = torch.tensor(all_dst[:2000], device=device)
            scores = model.decode(z, test_src_t, test_dst_t).cpu().numpy()

        sub_labels = labels[:2000]
        key = f"GCN_{graph_name}"
        group_results = evaluate_by_group(
            scores, sub_labels, all_src[:2000], all_dst[:2000],
            deg if graph_name == 'original' else censored_deg,
            args.tail_threshold, args.head_threshold, head_mask_np
        )
        results[key] = group_results
        print(f"  {key}:")
        for g, v in group_results.items():
            print(f"    {g}: AUC={v['auc']}, Hits@50={v['hits50']}, count={v['count']}")

    # ============================================================
    # Summary & Analysis
    # ============================================================
    print("\n" + "=" * 70)
    print("SUMMARY: Head-Tail Gap Analysis")
    print("=" * 70)

    for method in ['CN', 'AA', 'GCN']:
        orig_key = f"{method}_original"
        cens_key = f"{method}_censored"
        if orig_key in results and cens_key in results:
            print(f"\n{method}:")
            for group in ['natural_tail', 'natural_head', 'censored_head']:
                orig_auc = results[orig_key].get(group, {}).get('auc', -1)
                cens_auc = results[cens_key].get(group, {}).get('auc', -1)
                print(f"  {group}: Original AUC={orig_auc}, Censored AUC={cens_auc}")

    # Key diagnostic: compare natural tail vs censored head
    print("\n" + "=" * 70)
    print("KEY DIAGNOSTIC: Natural Tail vs Censored Head")
    print("If censored head ≈ natural tail → tail failure is structural (sparse evidence)")
    print("If censored head >> natural tail → tail failure has semantic/popularity component")
    print("=" * 70)

    for method in ['CN', 'AA', 'GCN']:
        orig_key = f"{method}_original"
        cens_key = f"{method}_censored"
        if orig_key in results and cens_key in results:
            nat_tail = results[orig_key].get('natural_tail', {}).get('auc', -1)
            cens_head = results[cens_key].get('censored_head', {}).get('auc', -1)
            nat_head = results[orig_key].get('natural_head', {}).get('auc', -1)
            print(f"  {method}: NatTail={nat_tail}, CensHead={cens_head}, NatHead={nat_head}")
            if nat_tail > 0 and cens_head > 0:
                gap = cens_head - nat_tail
                print(f"    Gap (CensHead - NatTail): {gap:+.4f}")

    # Save results
    output = {
        'args': vars(args),
        'results': results,
        'degree_stats': {
            'min': int(deg.min()), 'max': int(deg.max()),
            'mean': float(deg.mean()), 'median': float(np.median(deg)),
            'n_tail': int(tail_mask.sum().item()),
            'n_head': int(head_mask.sum().item()),
        }
    }
    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()

"""
Pilot 2: Query-Conditioned Common-Neighbor Generator (QCNG)
============================================================
Core idea: Learn to generate pseudo-common-neighbor embeddings conditioned on
BOTH endpoints of a candidate link. Unlike NCNC which uses the LP model itself
to complete CN structure, we train a separate generator that, given (u, v),
produces k pseudo-CN embeddings that can be injected into the LP scorer.

Training: For positive edges with observed CNs, mask one shared neighbor and
train the generator to reconstruct its embedding from the enclosing subgraph.

Inference: For tail node pairs with zero/few CNs, generate pseudo-CNs and
inject them into a CN-based scorer.

Pilot experiment: Small-scale Cora/CiteSeer, compare GCN+CN baseline vs
GCN+QCNG on tail node pairs.
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import degree, to_undirected, k_hop_subgraph
from torch_geometric.nn import GCNConv, SAGEConv
from sklearn.metrics import roc_auc_score
from collections import defaultdict


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='Cora')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs_encoder', type=int, default=200)
    parser.add_argument('--epochs_generator', type=int, default=100)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--k_pseudo_cn', type=int, default=3,
                        help='Number of pseudo-CNs to generate')
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--tail_threshold', type=int, default=3)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--output', type=str, default='pilot2_results.json')
    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GCNEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class CNGenerator(nn.Module):
    """
    Given embeddings of two endpoints (u, v), generate k pseudo-CN embeddings.
    Architecture: MLP that takes [z_u || z_v || z_u * z_v] and outputs k * hidden_dim.
    """
    def __init__(self, hidden_dim, k_pseudo_cn):
        super().__init__()
        self.k = k_pseudo_cn
        self.hidden_dim = hidden_dim
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, hidden_dim * k_pseudo_cn),
        )

    def forward(self, z_u, z_v):
        """
        z_u, z_v: [batch, hidden_dim]
        Returns: [batch, k, hidden_dim]
        """
        inp = torch.cat([z_u, z_v, z_u * z_v], dim=-1)
        out = self.mlp(inp)
        return out.view(-1, self.k, self.hidden_dim)


class CNAwareLinkPredictor(nn.Module):
    """
    Link predictor that uses both endpoint embeddings and CN embeddings.
    Score = MLP([z_u || z_v || agg(z_cn)])
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z_u, z_v, z_cn_agg):
        """
        z_u, z_v: [batch, hidden_dim]
        z_cn_agg: [batch, hidden_dim] — aggregated CN embeddings
        """
        inp = torch.cat([z_u, z_v, z_cn_agg], dim=-1)
        return self.mlp(inp).squeeze(-1)


def get_common_neighbors(edge_index, num_nodes):
    """Build adjacency list and compute common neighbors for all node pairs."""
    adj = defaultdict(set)
    src, dst = edge_index[0].numpy(), edge_index[1].numpy()
    for s, d in zip(src, dst):
        adj[s].add(d)
        adj[d].add(s)
    return adj


def prepare_lp_data(edge_index, num_nodes, adj, seed=42):
    """Split edges into train/val/test and prepare positive/negative examples."""
    rng = np.random.RandomState(seed)
    src, dst = edge_index[0].numpy(), edge_index[1].numpy()

    # Only keep edges where src < dst (undirected)
    mask = src < dst
    edges = np.stack([src[mask], dst[mask]], axis=1)

    # Shuffle and split
    perm = rng.permutation(len(edges))
    edges = edges[perm]

    n_val = int(len(edges) * 0.1)
    n_test = int(len(edges) * 0.1)

    test_edges = edges[:n_test]
    val_edges = edges[n_test:n_test + n_val]
    train_edges = edges[n_test + n_val:]

    # Generate negative edges
    edge_set = set(map(tuple, np.sort(edge_index.numpy().T, axis=1).tolist()))

    def sample_neg(n, seed_offset=0):
        rng2 = np.random.RandomState(seed + seed_offset)
        neg = []
        while len(neg) < n:
            s = rng2.randint(0, num_nodes)
            d = rng2.randint(0, num_nodes)
            if s != d and (min(s, d), max(s, d)) not in edge_set:
                neg.append([s, d])
        return np.array(neg)

    test_neg = sample_neg(n_test, 1)
    val_neg = sample_neg(n_val, 2)
    train_neg = sample_neg(len(train_edges), 3)

    return train_edges, val_edges, test_edges, train_neg, val_neg, test_neg


def train_encoder_and_predictor(encoder, predictor, x, train_edge_index,
                                 train_pos, train_neg, val_pos, val_neg,
                                 device, args):
    """Train GCN encoder + link predictor (baseline without QCNG)."""
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(predictor.parameters()),
        lr=args.lr
    )

    train_edge_index = train_edge_index.to(device)
    x = x.to(device)

    best_val_auc = 0
    best_state = None

    for epoch in range(args.epochs_encoder):
        encoder.train()
        predictor.train()
        optimizer.zero_grad()

        z = encoder(x, train_edge_index)

        # Positive edges
        pos_src = torch.tensor(train_pos[:, 0], device=device)
        pos_dst = torch.tensor(train_pos[:, 1], device=device)
        # Use zero CN embedding for baseline
        zero_cn = torch.zeros(len(pos_src), args.hidden, device=device)
        pos_pred = predictor(z[pos_src], z[pos_dst], zero_cn)

        # Negative edges
        neg_src = torch.tensor(train_neg[:, 0], device=device)
        neg_dst = torch.tensor(train_neg[:, 1], device=device)
        neg_pred = predictor(z[neg_src], z[neg_dst], zero_cn)

        loss = -torch.log(torch.sigmoid(pos_pred) + 1e-8).mean() \
               -torch.log(1 - torch.sigmoid(neg_pred) + 1e-8).mean()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 50 == 0:
            encoder.eval()
            predictor.eval()
            with torch.no_grad():
                z = encoder(x, train_edge_index)
                val_pos_src = torch.tensor(val_pos[:, 0], device=device)
                val_pos_dst = torch.tensor(val_pos[:, 1], device=device)
                val_neg_src = torch.tensor(val_neg[:, 0], device=device)
                val_neg_dst = torch.tensor(val_neg[:, 1], device=device)
                zero_cn_v = torch.zeros(len(val_pos_src), args.hidden, device=device)
                zero_cn_vn = torch.zeros(len(val_neg_src), args.hidden, device=device)
                vp = predictor(z[val_pos_src], z[val_pos_dst], zero_cn_v)
                vn = predictor(z[val_neg_src], z[val_neg_dst], zero_cn_vn)
                scores = torch.cat([vp, vn]).cpu().numpy()
                labels = np.concatenate([np.ones(len(vp)), np.zeros(len(vn))])
                val_auc = roc_auc_score(labels, scores)
            print(f"  Epoch {epoch+1}, Loss: {loss.item():.4f}, Val AUC: {val_auc:.4f}")
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_state = {
                    'encoder': {k: v.clone() for k, v in encoder.state_dict().items()},
                    'predictor': {k: v.clone() for k, v in predictor.state_dict().items()}
                }

    if best_state:
        encoder.load_state_dict(best_state['encoder'])
        predictor.load_state_dict(best_state['predictor'])

    return best_val_auc


def train_cn_generator(generator, encoder, x, train_edge_index, adj,
                       train_pos, device, args):
    """
    Train the CN generator: for positive edges with CNs, mask one CN and
    train to reconstruct its embedding.
    """
    optimizer = torch.optim.Adam(generator.parameters(), lr=args.lr)
    train_edge_index_d = train_edge_index.to(device)
    x_d = x.to(device)

    # Find training pairs with common neighbors
    pairs_with_cn = []
    for s, d in train_pos:
        cns = adj[s] & adj[d]
        if len(cns) > 0:
            pairs_with_cn.append((s, d, list(cns)))

    if len(pairs_with_cn) == 0:
        print("  WARNING: No training pairs with common neighbors found!")
        return

    print(f"  Training CN generator on {len(pairs_with_cn)} pairs with CNs")

    for epoch in range(args.epochs_generator):
        generator.train()
        encoder.eval()  # Freeze encoder

        with torch.no_grad():
            z = encoder(x_d, train_edge_index_d)

        total_loss = 0
        n_batches = 0

        # Mini-batch
        rng = np.random.RandomState(args.seed + epoch)
        rng.shuffle(pairs_with_cn)

        batch_size = 128
        for i in range(0, len(pairs_with_cn), batch_size):
            batch = pairs_with_cn[i:i + batch_size]
            optimizer.zero_grad()

            src_idx = torch.tensor([p[0] for p in batch], device=device)
            dst_idx = torch.tensor([p[1] for p in batch], device=device)

            # For each pair, pick one CN as target
            target_cn_idx = torch.tensor(
                [rng.choice(p[2]) for p in batch], device=device
            )

            # Generate pseudo-CNs
            pseudo_cns = generator(z[src_idx], z[dst_idx])  # [batch, k, hidden]

            # Target: embedding of the masked CN
            target_emb = z[target_cn_idx]  # [batch, hidden]

            # Loss: minimize distance between closest pseudo-CN and target
            # (set matching: at least one generated CN should be close to real CN)
            dists = torch.cdist(pseudo_cns, target_emb.unsqueeze(1))  # [batch, k, 1]
            min_dist = dists.squeeze(-1).min(dim=1).values  # [batch]
            loss = min_dist.mean()

            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        if (epoch + 1) % 25 == 0:
            print(f"  Gen Epoch {epoch+1}, Loss: {total_loss/max(n_batches,1):.4f}")


def evaluate_with_generator(encoder, predictor, generator, x, train_edge_index,
                             test_pos, test_neg, adj, deg_np, args, device,
                             use_generator=True):
    """Evaluate LP with/without the CN generator, broken down by tail/head."""
    encoder.eval()
    predictor.eval()
    if generator:
        generator.eval()

    train_edge_index_d = train_edge_index.to(device)
    x_d = x.to(device)

    with torch.no_grad():
        z = encoder(x_d, train_edge_index_d)

        all_edges = np.concatenate([test_pos, test_neg])
        all_labels = np.concatenate([np.ones(len(test_pos)), np.zeros(len(test_neg))])

        src_t = torch.tensor(all_edges[:, 0], device=device)
        dst_t = torch.tensor(all_edges[:, 1], device=device)

        if use_generator and generator is not None:
            # Generate pseudo-CNs and aggregate (mean)
            pseudo_cns = generator(z[src_t], z[dst_t])  # [N, k, hidden]
            cn_agg = pseudo_cns.mean(dim=1)  # [N, hidden]
        else:
            # Also try using real CNs where available
            cn_agg = torch.zeros(len(all_edges), args.hidden, device=device)
            for i, (s, d) in enumerate(all_edges):
                cns = adj[s] & adj[d]
                if len(cns) > 0:
                    cn_idx = torch.tensor(list(cns), device=device)
                    cn_agg[i] = z[cn_idx].mean(dim=0)

        scores = predictor(z[src_t], z[dst_t], cn_agg).cpu().numpy()

    # Evaluate by degree group
    results = {}
    src_deg = deg_np[all_edges[:, 0]]
    dst_deg = deg_np[all_edges[:, 1]]
    min_deg = np.minimum(src_deg, dst_deg)

    tail_mask = min_deg <= args.tail_threshold
    head_mask = min_deg > args.tail_threshold * 3

    for name, mask in [('all', np.ones(len(scores), dtype=bool)),
                       ('tail', tail_mask), ('head', head_mask)]:
        if mask.sum() < 5:
            results[name] = {'count': int(mask.sum()), 'auc': -1}
            continue
        s = scores[mask]
        l = all_labels[mask]
        if l.sum() > 0 and (1 - l).sum() > 0:
            auc = roc_auc_score(l, s)
        else:
            auc = -1
        results[name] = {
            'count': int(mask.sum()),
            'n_pos': int(l.sum()),
            'auc': round(float(auc), 4) if auc != -1 else -1
        }

    return results


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    print(f"=== Pilot 2: Query-Conditioned Common-Neighbor Generator ===")
    print(f"Dataset: {args.dataset}, k_pseudo_cn: {args.k_pseudo_cn}")

    # Load dataset
    dataset = Planetoid(root='/home/soso/test2/data', name=args.dataset)
    data = dataset[0]
    edge_index = to_undirected(data.edge_index)
    num_nodes = data.num_nodes

    deg_np = degree(edge_index[0], num_nodes=num_nodes).numpy().astype(int)
    print(f"Nodes: {num_nodes}, Edges: {edge_index.shape[1]//2}")
    print(f"Degree: min={deg_np.min()}, max={deg_np.max()}, mean={deg_np.mean():.1f}")
    print(f"Tail nodes (deg<={args.tail_threshold}): {(deg_np <= args.tail_threshold).sum()}")

    # Build adjacency
    adj = get_common_neighbors(edge_index, num_nodes)

    # Prepare LP splits
    train_pos, val_pos, test_pos, train_neg, val_neg, test_neg = \
        prepare_lp_data(edge_index, num_nodes, adj, args.seed)

    # Build train edge index (only train edges)
    train_ei = torch.tensor(
        np.concatenate([train_pos, train_pos[:, ::-1]]).T, dtype=torch.long
    )

    x = data.x.float()

    # ============================================================
    # Baseline: GCN + CN-aware predictor (real CNs only)
    # ============================================================
    print("\n--- Baseline: GCN + Real CN Aggregation ---")
    encoder = GCNEncoder(x.shape[1], args.hidden).to(device)
    predictor = CNAwareLinkPredictor(args.hidden).to(device)

    train_encoder_and_predictor(
        encoder, predictor, x, train_ei,
        train_pos, train_neg, val_pos, val_neg, device, args
    )

    baseline_results = evaluate_with_generator(
        encoder, predictor, None, x, train_ei,
        test_pos, test_neg, adj, deg_np, args, device,
        use_generator=False
    )
    print("\nBaseline (real CNs):")
    for g, v in baseline_results.items():
        print(f"  {g}: AUC={v['auc']}, count={v['count']}")

    # ============================================================
    # QCNG: Train CN generator, then use it for tail nodes
    # ============================================================
    print("\n--- QCNG: Query-Conditioned CN Generator ---")
    generator = CNGenerator(args.hidden, args.k_pseudo_cn).to(device)
    train_cn_generator(generator, encoder, x, train_ei, adj, train_pos, device, args)

    qcng_results = evaluate_with_generator(
        encoder, predictor, generator, x, train_ei,
        test_pos, test_neg, adj, deg_np, args, device,
        use_generator=True
    )
    print("\nQCNG (generated pseudo-CNs):")
    for g, v in qcng_results.items():
        print(f"  {g}: AUC={v['auc']}, count={v['count']}")

    # ============================================================
    # Comparison
    # ============================================================
    print("\n" + "=" * 60)
    print("COMPARISON: Baseline (Real CN) vs QCNG (Generated CN)")
    print("=" * 60)
    for group in ['all', 'tail', 'head']:
        b_auc = baseline_results.get(group, {}).get('auc', -1)
        q_auc = qcng_results.get(group, {}).get('auc', -1)
        diff = q_auc - b_auc if (b_auc > 0 and q_auc > 0) else float('nan')
        print(f"  {group:6s}: Baseline={b_auc:.4f}, QCNG={q_auc:.4f}, Diff={diff:+.4f}")

    print("\nKEY QUESTION: Does QCNG help tail nodes more than head nodes?")
    tail_diff = qcng_results.get('tail', {}).get('auc', 0) - baseline_results.get('tail', {}).get('auc', 0)
    head_diff = qcng_results.get('head', {}).get('auc', 0) - baseline_results.get('head', {}).get('auc', 0)
    print(f"  Tail improvement: {tail_diff:+.4f}")
    print(f"  Head improvement: {head_diff:+.4f}")
    if tail_diff > head_diff + 0.01:
        print("  → POSITIVE SIGNAL: QCNG disproportionately helps tail nodes!")
    elif abs(tail_diff - head_diff) < 0.01:
        print("  → NEUTRAL: QCNG helps equally across groups (capacity effect)")
    else:
        print("  → NEGATIVE: QCNG doesn't specifically help tail nodes")

    # Save results
    output = {
        'args': vars(args),
        'baseline': baseline_results,
        'qcng': qcng_results,
        'degree_stats': {
            'min': int(deg_np.min()), 'max': int(deg_np.max()),
            'mean': float(deg_np.mean())
        }
    }
    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()

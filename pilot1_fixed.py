"""
Pilot 1 (Fixed): Censored-Tail Benchmark
==========================================
Fixed version: properly handles ogbl-collab's test format with edge_neg,
and evaluates CN/AA/GCN on natural-tail vs censored-head node pairs.
"""

import os
import json
import numpy as np
import torch
import torch.nn.functional as F
from ogb.linkproppred import PygLinkPropPredDataset, Evaluator
from torch_geometric.utils import degree
from torch_geometric.nn import GCNConv
from scipy.sparse import csr_matrix
from collections import defaultdict


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_cn_scores(adj, src, dst):
    """Compute Common Neighbor count for given edges."""
    scores = np.zeros(len(src))
    for i, (s, d) in enumerate(zip(src, dst)):
        s_nb = set(adj[s].indices)
        d_nb = set(adj[d].indices)
        scores[i] = len(s_nb & d_nb)
    return scores


def compute_aa_scores(adj, src, dst):
    """Compute Adamic-Adar for given edges."""
    scores = np.zeros(len(src))
    for i, (s, d) in enumerate(zip(src, dst)):
        s_nb = set(adj[s].indices)
        d_nb = set(adj[d].indices)
        for c in s_nb & d_nb:
            deg_c = adj[c].nnz
            if deg_c > 1:
                scores[i] += 1.0 / np.log(deg_c)
    return scores


class GCNEncoder(torch.nn.Module):
    def __init__(self, in_ch, hid_ch):
        super().__init__()
        self.c1 = GCNConv(in_ch, hid_ch)
        self.c2 = GCNConv(hid_ch, hid_ch)

    def forward(self, x, edge_index):
        x = F.relu(self.c1(x, edge_index))
        x = F.dropout(x, 0.5, training=self.training)
        return self.c2(x, edge_index)


def censor_head_nodes(edge_index, head_mask_np, censor_frac, seed=42):
    """Remove censor_frac of edges touching head nodes."""
    rng = np.random.RandomState(seed)
    src, dst = edge_index[0].numpy(), edge_index[1].numpy()
    head_set = set(np.where(head_mask_np)[0])

    # Group edges by head node
    node_edges = defaultdict(list)
    for i in range(len(src)):
        if src[i] in head_set:
            node_edges[src[i]].append(i)
        if dst[i] in head_set:
            node_edges[dst[i]].append(i)

    remove = set()
    for node, eids in node_edges.items():
        eids = list(set(eids))
        n_hide = int(len(eids) * censor_frac)
        if n_hide > 0:
            remove.update(rng.choice(eids, n_hide, replace=False))

    keep = np.array([i not in remove for i in range(len(src))])
    return torch.tensor(np.stack([src[keep], dst[keep]]), dtype=torch.long)


def eval_hits_at_k(pos_scores, neg_scores_per_pos, K=50):
    """Hits@K: fraction of positives ranked above K-th negative."""
    hits = 0
    for i, ps in enumerate(pos_scores):
        neg_s = neg_scores_per_pos[i]
        rank = (neg_s >= ps).sum() + 1
        if rank <= K:
            hits += 1
    return hits / max(len(pos_scores), 1)


def main():
    set_seed(42)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    TAIL_TH = 5
    HEAD_TH = 20
    CENSOR_FRAC = 0.8
    EPOCHS = 100
    HIDDEN = 256

    print("=== Pilot 1 (Fixed): Censored-Tail Benchmark ===")

    # Load dataset
    dataset = PygLinkPropPredDataset(name='ogbl-collab', root='/home/soso/test2/data')
    data = dataset[0]
    split = dataset.get_edge_split()
    num_nodes = data.num_nodes

    train_e = split['train']['edge']
    test_pos = split['test']['edge'].numpy()  # [N, 2]
    test_neg = split['test']['edge_neg'].numpy()  # [N, num_neg]

    # Build undirected edge index from train
    src, dst = train_e[:, 0], train_e[:, 1]
    edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])

    deg = degree(edge_index[0], num_nodes).numpy().astype(int)
    tail_mask = deg <= TAIL_TH
    head_mask = deg > HEAD_TH
    print(f"Nodes: {num_nodes}, Tail (deg<={TAIL_TH}): {tail_mask.sum()} ({100*tail_mask.mean():.1f}%)")
    print(f"Head (deg>{HEAD_TH}): {head_mask.sum()} ({100*head_mask.mean():.1f}%)")

    # Censor
    censored_ei = censor_head_nodes(edge_index, head_mask, CENSOR_FRAC)
    cens_deg = degree(censored_ei[0], num_nodes).numpy().astype(int)
    head_idx = np.where(head_mask)[0]
    print(f"Head avg deg: {deg[head_idx].mean():.1f} → censored: {cens_deg[head_idx].mean():.1f}")

    # Adjacency matrices
    ei_np = edge_index.numpy()
    adj_orig = csr_matrix((np.ones(ei_np.shape[1]), (ei_np[0], ei_np[1])),
                          shape=(num_nodes, num_nodes))
    cei_np = censored_ei.numpy()
    adj_cens = csr_matrix((np.ones(cei_np.shape[1]), (cei_np[0], cei_np[1])),
                          shape=(num_nodes, num_nodes))

    # Categorize test edges
    # For each test positive (u, v), categorize by min degree
    min_deg_test = np.minimum(deg[test_pos[:, 0]], deg[test_pos[:, 1]])
    is_tail_test = min_deg_test <= TAIL_TH
    is_head_test = min_deg_test > HEAD_TH
    # Censored-head: at least one endpoint is a head node
    is_censored = head_mask[test_pos[:, 0]] | head_mask[test_pos[:, 1]]

    N_EVAL = min(3000, len(test_pos))  # limit for speed
    print(f"\nEvaluating on {N_EVAL} test edges")
    print(f"  Tail pairs: {is_tail_test[:N_EVAL].sum()}")
    print(f"  Head pairs: {is_head_test[:N_EVAL].sum()}")
    print(f"  Censored-head pairs: {is_censored[:N_EVAL].sum()}")

    results = {}

    # ============================================================
    # Heuristic methods
    # ============================================================
    for graph_name, adj in [('original', adj_orig), ('censored', adj_cens)]:
        use_deg = deg if graph_name == 'original' else cens_deg
        min_d = np.minimum(use_deg[test_pos[:N_EVAL, 0]], use_deg[test_pos[:N_EVAL, 1]])
        tail_m = min_d <= TAIL_TH
        head_m = min_d > HEAD_TH
        cens_m = head_mask[test_pos[:N_EVAL, 0]] | head_mask[test_pos[:N_EVAL, 1]]

        for method_name, score_fn in [('CN', compute_cn_scores), ('AA', compute_aa_scores)]:
            print(f"\n{method_name} on {graph_name}...")
            # Score positives
            pos_s = score_fn(adj, test_pos[:N_EVAL, 0], test_pos[:N_EVAL, 1])

            # Score negatives (for each positive, score its negatives)
            # test_neg shape: [N, num_neg_per_pos] where neg gives dst nodes
            neg_scores_all = []
            for i in range(N_EVAL):
                neg_dsts = test_neg[i]
                ns = score_fn(adj, np.full(len(neg_dsts), test_pos[i, 0]), neg_dsts)
                neg_scores_all.append(ns)

            # Evaluate by group
            key = f"{method_name}_{graph_name}"
            results[key] = {}
            for gname, gmask in [('all', np.ones(N_EVAL, dtype=bool)),
                                  ('tail', tail_m), ('head', head_m),
                                  ('censored_head', cens_m)]:
                idx = np.where(gmask)[0]
                if len(idx) < 5:
                    results[key][gname] = {'count': len(idx), 'hits50': -1}
                    continue
                h50 = eval_hits_at_k(pos_s[idx], [neg_scores_all[j] for j in idx], K=50)
                results[key][gname] = {'count': len(idx), 'hits50': round(h50, 4)}
                print(f"  {gname}: Hits@50={h50:.4f} (n={len(idx)})")

    # ============================================================
    # GCN
    # ============================================================
    if data.x is not None:
        x = data.x.float().to(device)
    else:
        x = torch.zeros(num_nodes, 128, device=device)
        x[:, 0] = torch.tensor(deg, dtype=torch.float32, device=device)
        torch.manual_seed(42)
        x[:, 1:] = torch.randn(num_nodes, 127, device=device) * 0.01

    for graph_name, ei in [('original', edge_index), ('censored', censored_ei)]:
        print(f"\nGCN on {graph_name}...")
        ei_d = ei.to(device)
        use_deg = deg if graph_name == 'original' else cens_deg
        min_d = np.minimum(use_deg[test_pos[:N_EVAL, 0]], use_deg[test_pos[:N_EVAL, 1]])
        tail_m = min_d <= TAIL_TH
        head_m = min_d > HEAD_TH
        cens_m = head_mask[test_pos[:N_EVAL, 0]] | head_mask[test_pos[:N_EVAL, 1]]

        model = GCNEncoder(x.shape[1], HIDDEN).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)

        # Train
        model.train()
        for ep in range(EPOCHS):
            opt.zero_grad()
            z = model(x, ei_d)
            pos_pred = (z[src.to(device)] * z[dst.to(device)]).sum(-1)
            neg_d = torch.randint(0, num_nodes, (len(src),), device=device)
            neg_pred = (z[src.to(device)] * z[neg_d]).sum(-1)
            loss = -torch.log(torch.sigmoid(pos_pred) + 1e-8).mean() \
                   -torch.log(1 - torch.sigmoid(neg_pred) + 1e-8).mean()
            loss.backward()
            opt.step()
            if (ep + 1) % 50 == 0:
                print(f"  Epoch {ep+1}, Loss: {loss.item():.4f}")

        # Eval
        model.eval()
        with torch.no_grad():
            z = model(x, ei_d)
            t_src = torch.tensor(test_pos[:N_EVAL, 0], device=device)
            t_dst = torch.tensor(test_pos[:N_EVAL, 1], device=device)
            pos_s = (z[t_src] * z[t_dst]).sum(-1).cpu().numpy()

            neg_scores_all = []
            for i in range(N_EVAL):
                neg_d = torch.tensor(test_neg[i], device=device)
                s_emb = z[test_pos[i, 0]].unsqueeze(0).expand(len(neg_d), -1)
                ns = (s_emb * z[neg_d]).sum(-1).cpu().numpy()
                neg_scores_all.append(ns)

        key = f"GCN_{graph_name}"
        results[key] = {}
        for gname, gmask in [('all', np.ones(N_EVAL, dtype=bool)),
                              ('tail', tail_m), ('head', head_m),
                              ('censored_head', cens_m)]:
            idx = np.where(gmask)[0]
            if len(idx) < 5:
                results[key][gname] = {'count': len(idx), 'hits50': -1}
                continue
            h50 = eval_hits_at_k(pos_s[idx], [neg_scores_all[j] for j in idx], K=50)
            results[key][gname] = {'count': len(idx), 'hits50': round(h50, 4)}
            print(f"  {gname}: Hits@50={h50:.4f} (n={len(idx)})")

    # ============================================================
    # Summary
    # ============================================================
    print("\n" + "=" * 70)
    print("KEY DIAGNOSTIC: Does censoring head nodes make them behave like tail nodes?")
    print("=" * 70)
    for method in ['CN', 'AA', 'GCN']:
        okey = f"{method}_original"
        ckey = f"{method}_censored"
        if okey in results and ckey in results:
            nt = results[okey].get('tail', {}).get('hits50', -1)
            nh = results[okey].get('head', {}).get('hits50', -1)
            ch = results[ckey].get('censored_head', {}).get('hits50', -1)
            print(f"{method}: NatTail={nt:.4f}, NatHead={nh:.4f}, CensHead(on_cens_graph)={ch:.4f}")
            if nt >= 0 and ch >= 0:
                if abs(ch - nt) < 0.05:
                    print(f"  → CensHead ≈ NatTail: tail failure IS structural (sparse evidence)")
                elif ch > nt:
                    print(f"  → CensHead > NatTail: tail failure has popularity/semantic component too")
                else:
                    print(f"  → CensHead < NatTail: censoring hurts MORE than natural sparsity")

    with open('pilot1_results_v2.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to pilot1_results_v2.json")


if __name__ == '__main__':
    main()

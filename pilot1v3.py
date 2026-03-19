"""
Pilot 1v3: Censored-Tail Benchmark (Cora/CiteSeer — controlled)
================================================================
Use citation datasets where we can control the negative sampling difficulty
and properly measure MRR by degree bucket.
"""

import json
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import degree, to_undirected
from torch_geometric.nn import GCNConv
from scipy.sparse import csr_matrix
from collections import defaultdict


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_cn(adj, src, dst):
    scores = np.zeros(len(src))
    for i, (s, d) in enumerate(zip(src, dst)):
        scores[i] = len(set(adj[s].indices) & set(adj[d].indices))
    return scores


def compute_aa(adj, src, dst):
    scores = np.zeros(len(src))
    for i, (s, d) in enumerate(zip(src, dst)):
        for c in set(adj[s].indices) & set(adj[d].indices):
            deg_c = adj[c].nnz
            if deg_c > 1:
                scores[i] += 1.0 / np.log(deg_c)
    return scores


class GCNEncoder(torch.nn.Module):
    def __init__(self, in_ch, hid):
        super().__init__()
        self.c1 = GCNConv(in_ch, hid)
        self.c2 = GCNConv(hid, hid)

    def forward(self, x, ei):
        x = F.relu(self.c1(x, ei))
        x = F.dropout(x, 0.5, training=self.training)
        return self.c2(x, ei)


def split_edges(edge_index, num_nodes, seed=42):
    rng = np.random.RandomState(seed)
    src, dst = edge_index[0].numpy(), edge_index[1].numpy()
    mask = src < dst
    edges = np.stack([src[mask], dst[mask]], axis=1)
    perm = rng.permutation(len(edges))
    edges = edges[perm]
    n_test = int(len(edges) * 0.1)
    n_val = int(len(edges) * 0.1)
    test_e = edges[:n_test]
    val_e = edges[n_test:n_test+n_val]
    train_e = edges[n_test+n_val:]
    return train_e, val_e, test_e


def sample_negatives(pos_edges, num_nodes, edge_set, n_neg_per_pos=100, seed=42):
    """Sample hard negatives: for each positive edge (u,v), sample n_neg random nodes as dst."""
    rng = np.random.RandomState(seed)
    neg_dsts = []
    for u, v in pos_edges:
        negs = []
        while len(negs) < n_neg_per_pos:
            d = rng.randint(0, num_nodes)
            if d != u and (min(u, d), max(u, d)) not in edge_set:
                negs.append(d)
        neg_dsts.append(negs)
    return np.array(neg_dsts)


def compute_mrr(pos_scores, neg_scores_matrix):
    """MRR: for each positive, 1/(rank among negatives)."""
    mrrs = []
    for i in range(len(pos_scores)):
        rank = (neg_scores_matrix[i] >= pos_scores[i]).sum() + 1
        mrrs.append(1.0 / rank)
    return np.mean(mrrs)


def censor_head_nodes(edge_index, head_mask_np, frac, seed=42):
    rng = np.random.RandomState(seed)
    src, dst = edge_index[0].numpy(), edge_index[1].numpy()
    head_set = set(np.where(head_mask_np)[0])
    node_edges = defaultdict(set)
    for i in range(len(src)):
        if src[i] in head_set:
            node_edges[src[i]].add(i)
        if dst[i] in head_set:
            node_edges[dst[i]].add(i)
    remove = set()
    for node, eids in node_edges.items():
        eids = list(eids)
        n_hide = int(len(eids) * frac)
        if n_hide > 0:
            remove.update(rng.choice(eids, n_hide, replace=False))
    keep = np.array([i not in remove for i in range(len(src))])
    return torch.tensor(np.stack([src[keep], dst[keep]]), dtype=torch.long)


def main():
    set_seed(42)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    results_all = {}

    for ds_name in ['Cora', 'CiteSeer']:
        print(f"\n{'='*60}")
        print(f"Dataset: {ds_name}")
        print(f"{'='*60}")

        dataset = Planetoid(root='/home/soso/test2/data', name=ds_name)
        data = dataset[0]
        edge_index = to_undirected(data.edge_index)
        N = data.num_nodes

        deg = degree(edge_index[0], N).numpy().astype(int)
        TAIL_TH = 2  # stricter for small graphs
        HEAD_TH = 8

        tail_mask = deg <= TAIL_TH
        head_mask = deg > HEAD_TH
        print(f"Nodes: {N}, Tail (deg<={TAIL_TH}): {tail_mask.sum()}, Head (deg>{HEAD_TH}): {head_mask.sum()}")

        # Split
        train_e, val_e, test_e = split_edges(edge_index, N)
        edge_set = set(map(tuple, np.sort(np.concatenate([
            edge_index.numpy().T
        ]), axis=1).tolist()))

        # Build train edge index
        train_ei = torch.tensor(
            np.concatenate([train_e, train_e[:, ::-1]]).T, dtype=torch.long
        )

        # Sample hard negatives (100 per positive)
        neg_dsts = sample_negatives(test_e, N, edge_set, n_neg_per_pos=100, seed=42)

        # Build adj
        ei_np = train_ei.numpy()
        adj_orig = csr_matrix((np.ones(ei_np.shape[1]), (ei_np[0], ei_np[1])),
                              shape=(N, N))

        # Censor head nodes
        censored_ei = censor_head_nodes(train_ei, head_mask, 0.8)
        cei_np = censored_ei.numpy()
        adj_cens = csr_matrix((np.ones(cei_np.shape[1]), (cei_np[0], cei_np[1])),
                              shape=(N, N))

        cens_deg = degree(censored_ei[0], N).numpy().astype(int)
        head_idx = np.where(head_mask)[0]
        print(f"Head avg deg: {deg[head_idx].mean():.1f} → censored: {cens_deg[head_idx].mean():.1f}")

        # Classify test edges
        min_deg_test = np.minimum(deg[test_e[:, 0]], deg[test_e[:, 1]])
        is_tail = min_deg_test <= TAIL_TH
        is_head = min_deg_test > HEAD_TH
        is_cens = head_mask[test_e[:, 0]] | head_mask[test_e[:, 1]]

        print(f"Test: {len(test_e)} total, {is_tail.sum()} tail, {is_head.sum()} head, {is_cens.sum()} censored-head")

        ds_results = {}

        # ---- Heuristic methods ----
        for gname, adj, use_deg in [('original', adj_orig, deg), ('censored', adj_cens, cens_deg)]:
            min_d = np.minimum(use_deg[test_e[:, 0]], use_deg[test_e[:, 1]])
            tail_m = min_d <= TAIL_TH
            head_m = min_d > HEAD_TH
            cens_m = head_mask[test_e[:, 0]] | head_mask[test_e[:, 1]]

            for mname, sfn in [('CN', compute_cn), ('AA', compute_aa)]:
                pos_s = sfn(adj, test_e[:, 0], test_e[:, 1])
                neg_s = np.zeros((len(test_e), 100))
                for i in range(len(test_e)):
                    neg_s[i] = sfn(adj, np.full(100, test_e[i, 0]), neg_dsts[i])

                key = f"{mname}_{gname}"
                ds_results[key] = {}
                for group, mask in [('all', np.ones(len(test_e), bool)),
                                     ('tail', tail_m), ('head', head_m),
                                     ('censored_head', cens_m)]:
                    idx = np.where(mask)[0]
                    if len(idx) < 3:
                        ds_results[key][group] = {'n': len(idx), 'mrr': -1, 'h10': -1}
                        continue
                    mrr = compute_mrr(pos_s[idx], neg_s[idx])
                    # Hits@10
                    h10 = sum(1 for j in idx if (neg_s[j] >= pos_s[j]).sum() + 1 <= 10) / len(idx)
                    ds_results[key][group] = {'n': len(idx), 'mrr': round(mrr, 4), 'h10': round(h10, 4)}
                    print(f"  {key} {group}: MRR={mrr:.4f}, H@10={h10:.4f} (n={len(idx)})")

        # ---- GCN ----
        x = data.x.float().to(device)
        for gname, ei in [('original', train_ei), ('censored', censored_ei)]:
            use_deg = deg if gname == 'original' else cens_deg
            min_d = np.minimum(use_deg[test_e[:, 0]], use_deg[test_e[:, 1]])
            tail_m = min_d <= TAIL_TH
            head_m = min_d > HEAD_TH
            cens_m = head_mask[test_e[:, 0]] | head_mask[test_e[:, 1]]

            ei_d = ei.to(device)
            model = GCNEncoder(x.shape[1], 128).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=0.01)

            train_src = torch.tensor(train_e[:, 0], device=device)
            train_dst = torch.tensor(train_e[:, 1], device=device)

            model.train()
            for ep in range(200):
                opt.zero_grad()
                z = model(x, ei_d)
                pp = (z[train_src] * z[train_dst]).sum(-1)
                nd = torch.randint(0, N, (len(train_src),), device=device)
                np_ = (z[train_src] * z[nd]).sum(-1)
                loss = -torch.log(torch.sigmoid(pp)+1e-8).mean() - torch.log(1-torch.sigmoid(np_)+1e-8).mean()
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                z = model(x, ei_d)
                ts = torch.tensor(test_e[:, 0], device=device)
                td = torch.tensor(test_e[:, 1], device=device)
                pos_s = (z[ts] * z[td]).sum(-1).cpu().numpy()
                neg_s = np.zeros((len(test_e), 100))
                for i in range(len(test_e)):
                    nd = torch.tensor(neg_dsts[i], device=device)
                    se = z[test_e[i, 0]].unsqueeze(0).expand(100, -1)
                    neg_s[i] = (se * z[nd]).sum(-1).cpu().numpy()

            key = f"GCN_{gname}"
            ds_results[key] = {}
            for group, mask in [('all', np.ones(len(test_e), bool)),
                                 ('tail', tail_m), ('head', head_m),
                                 ('censored_head', cens_m)]:
                idx = np.where(mask)[0]
                if len(idx) < 3:
                    ds_results[key][group] = {'n': len(idx), 'mrr': -1, 'h10': -1}
                    continue
                mrr = compute_mrr(pos_s[idx], neg_s[idx])
                h10 = sum(1 for j in idx if (neg_s[j] >= pos_s[j]).sum() + 1 <= 10) / len(idx)
                ds_results[key][group] = {'n': len(idx), 'mrr': round(mrr, 4), 'h10': round(h10, 4)}
                print(f"  {key} {group}: MRR={mrr:.4f}, H@10={h10:.4f} (n={len(idx)})")

        # Summary
        print(f"\n--- {ds_name} DIAGNOSTIC ---")
        for m in ['CN', 'AA', 'GCN']:
            ok = f"{m}_original"
            ck = f"{m}_censored"
            if ok in ds_results and ck in ds_results:
                nt = ds_results[ok].get('tail', {}).get('mrr', -1)
                nh = ds_results[ok].get('head', {}).get('mrr', -1)
                ch = ds_results[ck].get('censored_head', {}).get('mrr', -1)
                print(f"  {m}: NatTail_MRR={nt:.4f}, NatHead_MRR={nh:.4f}, CensHead_MRR={ch:.4f}")
                if nt >= 0 and ch >= 0:
                    gap = abs(ch - nt)
                    if gap < 0.05:
                        print(f"    → GAP={gap:.4f} — CensHead ≈ NatTail → structural cause")
                    elif ch > nt:
                        print(f"    → GAP={gap:.4f} — CensHead > NatTail → popularity/semantic component")
                    else:
                        print(f"    → GAP={gap:.4f} — CensHead < NatTail → censoring hurts MORE")

        results_all[ds_name] = ds_results

    with open('pilot1_results_v3.json', 'w') as f:
        json.dump(results_all, f, indent=2)
    print(f"\nResults saved to pilot1_results_v3.json")


if __name__ == '__main__':
    main()

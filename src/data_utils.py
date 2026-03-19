"""
Data utilities: loading, splitting, CN computation, degree-based grouping.
"""

import numpy as np
import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import degree, to_undirected
from ogb.linkproppred import PygLinkPropPredDataset
from scipy.sparse import csr_matrix
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class LinkPredData:
    """Container for all data needed for link prediction experiments."""
    name: str
    num_nodes: int
    x: torch.Tensor                  # [N, feat_dim]
    train_edge_index: torch.Tensor   # [2, E_train] (undirected)
    train_pos: np.ndarray            # [N_train, 2]
    val_pos: np.ndarray              # [N_val, 2]
    val_neg: np.ndarray              # [N_val, n_neg]
    test_pos: np.ndarray             # [N_test, 2]
    test_neg: np.ndarray             # [N_test, n_neg]
    deg: np.ndarray                  # [N] node degrees on train graph
    adj: csr_matrix                  # sparse adjacency on train graph
    adj_list: Dict[int, set] = field(default_factory=dict)


def load_planetoid(name, root='/home/soso/test2/data', seed=42, n_neg=100):
    """Load Cora/CiteSeer/PubMed with random LP splits."""
    dataset = Planetoid(root=root, name=name)
    data = dataset[0]
    edge_index = to_undirected(data.edge_index)
    N = data.num_nodes

    # Split edges
    rng = np.random.RandomState(seed)
    src, dst = edge_index[0].numpy(), edge_index[1].numpy()
    mask = src < dst
    edges = np.stack([src[mask], dst[mask]], axis=1)
    perm = rng.permutation(len(edges))
    edges = edges[perm]

    n_test = int(len(edges) * 0.1)
    n_val = int(len(edges) * 0.1)
    test_e = edges[:n_test]
    val_e = edges[n_test:n_test + n_val]
    train_e = edges[n_test + n_val:]

    # Build edge set for negative sampling
    edge_set = set()
    for s, d in zip(src, dst):
        edge_set.add((min(s, d), max(s, d)))

    def sample_neg_dsts(pos, n, seed_off):
        r = np.random.RandomState(seed + seed_off)
        neg_dsts = np.zeros((len(pos), n), dtype=np.int64)
        for i, (u, v) in enumerate(pos):
            negs = []
            while len(negs) < n:
                d = r.randint(0, N)
                if d != u and (min(u, d), max(u, d)) not in edge_set:
                    negs.append(d)
            neg_dsts[i] = negs
        return neg_dsts

    test_neg = sample_neg_dsts(test_e, n_neg, 1)
    val_neg = sample_neg_dsts(val_e, n_neg, 2)

    # Build train edge index (undirected)
    train_ei = torch.tensor(
        np.concatenate([train_e, train_e[:, ::-1]]).T, dtype=torch.long
    )

    deg = degree(train_ei[0], N).numpy().astype(int)

    # Adjacency
    ei_np = train_ei.numpy()
    adj = csr_matrix((np.ones(ei_np.shape[1]), (ei_np[0], ei_np[1])), shape=(N, N))

    # Adjacency list
    adj_list = defaultdict(set)
    for s, d in zip(ei_np[0], ei_np[1]):
        adj_list[s].add(d)

    return LinkPredData(
        name=name, num_nodes=N, x=data.x.float(),
        train_edge_index=train_ei, train_pos=train_e,
        val_pos=val_e, val_neg=val_neg,
        test_pos=test_e, test_neg=test_neg,
        deg=deg, adj=adj, adj_list=dict(adj_list),
    )


def load_ogbl(name, root='/home/soso/test2/data'):
    """Load OGB link prediction dataset."""
    dataset = PygLinkPropPredDataset(name=name, root=root)
    data = dataset[0]
    split = dataset.get_edge_split()
    N = data.num_nodes

    train_e = split['train']['edge'].numpy()
    val_pos = split['valid']['edge'].numpy()
    test_pos = split['test']['edge'].numpy()

    # Handle negatives
    if 'edge_neg' in split['valid']:
        val_neg = split['valid']['edge_neg'].numpy()
        test_neg = split['test']['edge_neg'].numpy()
    else:
        # Sample negatives
        rng = np.random.RandomState(42)
        val_neg = rng.randint(0, N, (len(val_pos), 100))
        test_neg = rng.randint(0, N, (len(test_pos), 100))

    # Build edge index
    src, dst = train_e[:, 0], train_e[:, 1]
    train_ei = torch.stack([
        torch.tensor(np.concatenate([src, dst])),
        torch.tensor(np.concatenate([dst, src]))
    ])

    deg = degree(train_ei[0], N).numpy().astype(int)

    ei_np = train_ei.numpy()
    adj = csr_matrix((np.ones(ei_np.shape[1]), (ei_np[0], ei_np[1])), shape=(N, N))

    adj_list = defaultdict(set)
    for s, d in zip(ei_np[0], ei_np[1]):
        adj_list[s].add(int(d))

    # Node features
    if data.x is not None:
        x = data.x.float()
    else:
        x = torch.zeros(N, 128)
        x[:, 0] = torch.tensor(deg, dtype=torch.float32)
        torch.manual_seed(42)
        x[:, 1:] = torch.randn(N, 127) * 0.01

    return LinkPredData(
        name=name, num_nodes=N, x=x,
        train_edge_index=train_ei, train_pos=train_e,
        val_pos=val_pos, val_neg=val_neg,
        test_pos=test_pos, test_neg=test_neg,
        deg=deg, adj=adj, adj_list=dict(adj_list),
    )


def load_dataset(name, root='/home/soso/test2/data', seed=42):
    """Unified dataset loader."""
    if name in ['Cora', 'CiteSeer', 'PubMed']:
        return load_planetoid(name, root, seed)
    elif name.startswith('ogbl-'):
        return load_ogbl(name, root)
    else:
        raise ValueError(f"Unknown dataset: {name}")


def get_common_neighbors(adj_list, src, dst):
    """Get common neighbor sets for edge pairs."""
    cn_sets = []
    for s, d in zip(src, dst):
        nb_s = adj_list.get(int(s), set())
        nb_d = adj_list.get(int(d), set())
        cn_sets.append(nb_s & nb_d)
    return cn_sets


def get_cn_embeddings(z, adj_list, src, dst, max_cn=10, device='cpu'):
    """
    For each edge (u,v), gather embeddings of their common neighbors.
    Returns: cn_embs [batch, max_cn, hidden], cn_mask [batch, max_cn]
    """
    batch_size = len(src)
    hidden = z.shape[1]
    cn_embs = torch.zeros(batch_size, max_cn, hidden, device=device)
    cn_mask = torch.zeros(batch_size, max_cn, dtype=torch.bool, device=device)

    for i in range(batch_size):
        s, d = int(src[i]), int(dst[i])
        nb_s = adj_list.get(s, set())
        nb_d = adj_list.get(d, set())
        cns = list(nb_s & nb_d)[:max_cn]
        if cns:
            cn_idx = torch.tensor(cns, device=device)
            cn_embs[i, :len(cns)] = z[cn_idx]
            cn_mask[i, :len(cns)] = True

    return cn_embs, cn_mask


def compute_heuristic_scores(adj, src, dst, method='cn'):
    """Compute CN or AA scores."""
    scores = np.zeros(len(src))
    for i, (s, d) in enumerate(zip(src, dst)):
        s_nb = set(adj[s].indices)
        d_nb = set(adj[d].indices)
        common = s_nb & d_nb
        if method == 'cn':
            scores[i] = len(common)
        elif method == 'aa':
            for c in common:
                deg_c = adj[c].nnz
                if deg_c > 1:
                    scores[i] += 1.0 / np.log(deg_c)
    return scores


def categorize_by_degree(pos_edges, deg, tail_th, head_th):
    """Categorize test edges by minimum endpoint degree."""
    src_deg = deg[pos_edges[:, 0]]
    dst_deg = deg[pos_edges[:, 1]]
    min_deg = np.minimum(src_deg, dst_deg)

    groups = {
        'all': np.ones(len(pos_edges), dtype=bool),
        'tail': min_deg <= tail_th,
        'mid': (min_deg > tail_th) & (min_deg <= head_th),
        'head': min_deg > head_th,
    }
    return groups


def compute_mrr(pos_scores, neg_scores_matrix):
    """MRR: for each positive, 1/(rank among negatives)."""
    mrrs = []
    for i in range(len(pos_scores)):
        rank = (neg_scores_matrix[i] >= pos_scores[i]).sum() + 1
        mrrs.append(1.0 / rank)
    return float(np.mean(mrrs))


def compute_hits_at_k(pos_scores, neg_scores_matrix, K):
    """Hits@K: fraction of positives ranked in top-K among negatives."""
    hits = 0
    for i in range(len(pos_scores)):
        rank = (neg_scores_matrix[i] >= pos_scores[i]).sum() + 1
        if rank <= K:
            hits += 1
    return hits / max(len(pos_scores), 1)


def evaluate_by_group(pos_scores, neg_scores_matrix, groups, ks=[10, 50]):
    """Evaluate MRR and Hits@K for each degree group."""
    results = {}
    for gname, gmask in groups.items():
        idx = np.where(gmask)[0]
        if len(idx) < 3:
            results[gname] = {'n': len(idx), 'mrr': -1}
            for k in ks:
                results[gname][f'hits@{k}'] = -1
            continue
        mrr = compute_mrr(pos_scores[idx], neg_scores_matrix[idx])
        results[gname] = {'n': len(idx), 'mrr': round(mrr, 4)}
        for k in ks:
            hk = compute_hits_at_k(pos_scores[idx], neg_scores_matrix[idx], k)
            results[gname][f'hits@{k}'] = round(hk, 4)
    return results

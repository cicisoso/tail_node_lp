#!/bin/bash
# Run all experiments: 3 datasets x 3 seeds
set -e
eval "$(conda shell.bash hook)"
conda activate research
cd /home/soso/test2
mkdir -p results

DATASETS="Cora CiteSeer PubMed"
SEEDS="42 123 456"

for ds in $DATASETS; do
    for seed in $SEEDS; do
        echo ""
        echo "========================================"
        echo "Running: $ds seed=$seed  $(date)"
        echo "========================================"
        python run_experiment.py \
            --dataset "$ds" \
            --seed "$seed" \
            --hidden 128 \
            --k_pseudo_cn 3 \
            --gnn_type sage \
            --num_layers 2 \
            --lr 0.001 \
            --p1_epochs 100 \
            --p2_epochs 100 \
            --p3_epochs 100 \
            --baseline_epochs 200 \
            --output_dir results \
            2>&1 | tee -a "results/full_run.log"
    done
done

echo ""
echo "========================================"
echo "All experiments complete! $(date)"
echo "========================================"

# Aggregate results
python -c "
import json, os, glob
import numpy as np

files = sorted(glob.glob('results/*.json'))
print('\n' + '='*90)
print('AGGREGATED RESULTS (mean ± std across seeds)')
print('='*90)

by_dataset = {}
for f in files:
    with open(f) as fh:
        r = json.load(fh)
    ds = r['args']['dataset']
    if ds not in by_dataset:
        by_dataset[ds] = {}
    for method, groups in r['methods'].items():
        if method not in by_dataset[ds]:
            by_dataset[ds][method] = {'all_mrr': [], 'tail_mrr': [], 'head_mrr': [], 'tail_h10': []}
        by_dataset[ds][method]['all_mrr'].append(groups.get('all', {}).get('mrr', -1))
        by_dataset[ds][method]['tail_mrr'].append(groups.get('tail', {}).get('mrr', -1))
        by_dataset[ds][method]['head_mrr'].append(groups.get('head', {}).get('mrr', -1))
        by_dataset[ds][method]['tail_h10'].append(groups.get('tail', {}).get('hits@10', -1))

for ds, methods in sorted(by_dataset.items()):
    print(f'\n{ds}:')
    print(f\"{'Method':<10} {'All MRR':<16} {'Tail MRR':<16} {'Head MRR':<16} {'Tail H@10':<16}\")
    print('-'*74)
    for m in ['CN', 'AA', 'GNN', 'NCN', 'QCNG']:
        if m in methods:
            d = methods[m]
            def fmt(vals):
                vals = [v for v in vals if v >= 0]
                if not vals: return 'N/A'
                return f'{np.mean(vals):.4f}±{np.std(vals):.4f}'
            print(f\"{m:<10} {fmt(d['all_mrr']):<16} {fmt(d['tail_mrr']):<16} {fmt(d['head_mrr']):<16} {fmt(d['tail_h10']):<16}\")
" 2>&1 | tee -a results/full_run.log

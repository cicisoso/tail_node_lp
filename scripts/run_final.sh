#!/bin/bash
# Run extended experiments: Planetoid + OGB datasets, all methods including NCNC and LTLP
set -e
eval "$(conda shell.bash hook)"
conda activate research
cd /home/soso/test2
mkdir -p results_final

# Planetoid datasets: all methods, 3 seeds
PLANET_DS="Cora CiteSeer PubMed"
SEEDS="42 123 456"
METHODS="CN,AA,GNN,NCN_real,NCNC,LTLP,QCNG"

for ds in $PLANET_DS; do
    for seed in $SEEDS; do
        echo ""
        echo "========================================"
        echo "Running: $ds seed=$seed  $(date)"
        echo "========================================"
        python run_extended.py \
            --dataset "$ds" \
            --seed "$seed" \
            --hidden 128 \
            --lr 0.001 \
            --epochs 300 \
            --methods "$METHODS" \
            --output_dir results_final \
            2>&1 | tee -a "results_final/run.log"
    done
done

# OGB dataset: ogbl-collab (1 seed due to cost, fewer methods for speed)
echo ""
echo "========================================"
echo "Running: ogbl-collab seed=42  $(date)"
echo "========================================"
python run_extended.py \
    --dataset ogbl-collab \
    --seed 42 \
    --hidden 256 \
    --lr 0.001 \
    --epochs 200 \
    --methods "CN,AA,GNN,LTLP,QCNG" \
    --output_dir results_final \
    2>&1 | tee -a "results_final/run.log"

echo ""
echo "All experiments complete! $(date)"

# Aggregate results
python -c "
import json, glob, numpy as np

files = sorted(glob.glob('results_final/*.json'))
print('\n' + '='*100)
print('FINAL AGGREGATED RESULTS')
print('='*100)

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
    print(f\"{'Method':<12} {'All MRR':<18} {'Tail MRR':<18} {'Head MRR':<18} {'Tail H@10':<18}\")
    print('-'*78)
    for m in ['CN', 'AA', 'GNN', 'NCN_real', 'NCNC', 'LTLP', 'QCNG']:
        if m in methods:
            d = methods[m]
            def fmt(vals):
                vals = [v for v in vals if v >= 0]
                if not vals: return 'N/A'
                if len(vals) == 1: return f'{vals[0]:.4f}'
                return f'{np.mean(vals):.4f}+/-{np.std(vals):.4f}'
            print(f\"{m:<12} {fmt(d['all_mrr']):<18} {fmt(d['tail_mrr']):<18} {fmt(d['head_mrr']):<18} {fmt(d['tail_h10']):<18}\")
" 2>&1 | tee -a results_final/run.log

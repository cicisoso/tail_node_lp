#!/bin/bash
# Compare QCNGv3 (feature-similarity aux) vs v1 and baselines across all datasets
set -e
eval "$(conda shell.bash hook)"
conda activate research
cd /home/soso/test2
mkdir -p results_v3_gen

python -c "
import sys, json, numpy as np, torch
sys.path.insert(0, '/home/soso/test2')
from src.qcng_v3 import QCNGv3, QCNGv3Trainer
from src.models import QCNG, BaselineLinkPredictor
from src.trainer import QCNGTrainer
from src.data_utils import load_dataset, categorize_by_degree, evaluate_by_group, get_cn_embeddings

def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def auto_th(deg):
    p25 = max(int(np.percentile(deg[deg>0], 25)), 2)
    return p25, max(int(np.percentile(deg[deg>0], 75)), p25+2)

def eval_m(model, data, device, groups, adj_list, max_cn=10, is_v3=False):
    model.eval(); x=data.x.to(device); ei=data.train_edge_index.to(device)
    tp=data.test_pos; tn=data.test_neg
    with torch.no_grad():
        z=model.encode(x,ei)
        ts=torch.tensor(tp[:,0],device=device); td=torch.tensor(tp[:,1],device=device)
        pc=model.generate_pseudo_cns(z,ts,td,adj_list)
        ce,cm=get_cn_embeddings(z,adj_list,tp[:,0],tp[:,1],max_cn,device)
        ps=model.predict(z,ts,td,pc,ce,cm).cpu().numpy()
        ns=np.zeros((len(tp),tn.shape[1]))
        for i in range(len(tp)):
            nd=torch.tensor(tn[i],device=device)
            si=torch.full((len(nd),),tp[i,0],dtype=torch.long,device=device)
            p=model.generate_pseudo_cns(z,si,nd,adj_list)
            ce2,cm2=get_cn_embeddings(z,adj_list,np.full(len(nd),tp[i,0]),tn[i],max_cn,device)
            ns[i]=model.predict(z,si,nd,p,ce2,cm2).cpu().numpy()
    return evaluate_by_group(ps,ns,groups)

device=torch.device('cuda:0')
all_results={}

for ds in ['Cora','CiteSeer','PubMed']:
    print(f'\n{\"=\"*60}')
    print(f'Dataset: {ds}')
    ds_results={}
    for seed in [42,123,456]:
        set_seed(seed)
        data=load_dataset(ds,seed=seed)
        t,h=auto_th(data.deg)
        groups=categorize_by_degree(data.test_pos,data.deg,t,h)
        adj=data.adj_list

        # GNN baseline
        set_seed(seed)
        gnn=BaselineLinkPredictor(data.x.shape[1],128,'sage',2).to(device)
        opt=torch.optim.Adam(gnn.parameters(),lr=0.001,weight_decay=1e-5)
        x_d=data.x.to(device); ei_d=data.train_edge_index.to(device); N=data.num_nodes
        tp=data.train_pos
        for ep in range(300):
            gnn.train(); opt.zero_grad()
            bs=min(2048,len(tp)); idx=np.random.choice(len(tp),bs,replace=False)
            s=torch.tensor(tp[idx,0],device=device); d=torch.tensor(tp[idx,1],device=device)
            pp=gnn(x_d,ei_d,s,d); nd=torch.randint(0,N,(bs,),device=device)
            np_=gnn(x_d,ei_d,s,nd)
            loss=-torch.log(torch.sigmoid(pp)+1e-8).mean()-torch.log(1-torch.sigmoid(np_)+1e-8).mean()
            loss.backward(); opt.step()
        gnn.eval()
        with torch.no_grad():
            z=gnn.encoder(x_d,ei_d)
            ts=torch.tensor(data.test_pos[:,0],device=device);td=torch.tensor(data.test_pos[:,1],device=device)
            pss=gnn(x_d,ei_d,ts,td).cpu().numpy()
            nss=np.zeros((len(data.test_pos),data.test_neg.shape[1]))
            for i in range(len(data.test_pos)):
                si=torch.full((data.test_neg.shape[1],),data.test_pos[i,0],dtype=torch.long,device=device)
                nss[i]=gnn(x_d,ei_d,si,torch.tensor(data.test_neg[i],device=device)).cpu().numpy()
        gnn_r=evaluate_by_group(pss,nss,groups)

        # QCNG v1
        set_seed(seed)
        v1=QCNG(data.x.shape[1],128,k_pseudo_cn=3,gnn_type='sage').to(device)
        tr1=QCNGTrainer(v1,data,device,lr=0.001,recon_weight=0.1)
        tr1.train_full(epochs=300,log_interval=150)
        v1_r=eval_m(v1,data,device,groups,adj)

        # QCNG v3
        set_seed(seed)
        v3=QCNGv3(data.x.shape[1],128,k_pseudo_cn=3,gnn_type='sage').to(device)
        tr3=QCNGv3Trainer(v3,data,device,lr=0.001,feat_aux_weight=0.2)
        tr3.train_full(epochs=300,log_interval=150)
        v3_r=eval_m(v3,data,device,groups,adj,is_v3=True)

        for m,r in [('GNN',gnn_r),('QCNGv1',v1_r),('QCNGv3',v3_r)]:
            k=f'{ds}_{m}'
            if k not in ds_results: ds_results[k]=[]
            ds_results[k].append({'all':r['all']['mrr'],'tail':r['tail']['mrr'],'head':r['head']['mrr']})
        print(f'  seed={seed}: GNN tail={gnn_r[\"tail\"][\"mrr\"]:.4f}, v1 tail={v1_r[\"tail\"][\"mrr\"]:.4f}, v3 tail={v3_r[\"tail\"][\"mrr\"]:.4f}')

    # Aggregate
    print(f'\n{ds} SUMMARY:')
    print(f'{\"Method\":<10} {\"All MRR\":<16} {\"Tail MRR\":<16} {\"Head MRR\":<16}')
    for m in ['GNN','QCNGv1','QCNGv3']:
        k=f'{ds}_{m}'
        vals=ds_results[k]
        a=np.mean([v['all'] for v in vals])
        t=np.mean([v['tail'] for v in vals])
        h=np.mean([v['head'] for v in vals])
        sa=np.std([v['all'] for v in vals])
        st=np.std([v['tail'] for v in vals])
        sh=np.std([v['head'] for v in vals])
        print(f'{m:<10} {a:.4f}+/-{sa:.4f}   {t:.4f}+/-{st:.4f}   {h:.4f}+/-{sh:.4f}')
    all_results[ds]=ds_results

with open('results_v3_gen/all_results.json','w') as f:
    json.dump(all_results,f,indent=2,default=str)
print('\nSaved to results_v3_gen/all_results.json')
" 2>&1 | tee results_v3_gen/run.log
echo "V3_DONE"

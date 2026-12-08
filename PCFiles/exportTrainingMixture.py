#!/usr/bin/env python3
"""Materialize a source-tagged SNN training view; the O, A, S pools stay separate."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
from trainingDataSources import ROOT,BUILD,A_PATH,S_PATH,load,nested

BASE=ROOT/'trainingData_mixed'

def read_csv(path):
    return list(csv.DictReader(path.open()))

def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)

def fingerprint(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--counts',nargs=3,type=int,required=True,metavar=('O','A','S'))
    p.add_argument('--fractions',nargs=3,type=float,required=True,metavar=('O','A','S'))
    p.add_argument('--clean-original',action='store_true')
    p.add_argument('--steps-per-epoch',type=int,default=48)
    p.add_argument('--output',type=Path,default=BUILD/'trainingData_OAS')
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if min(args.counts)<0 or min(args.fractions)<0 or not np.isclose(sum(args.fractions),1):p.error('Invalid mixture')
    if any(f>0 and n==0 for n,f in zip(args.counts,args.fractions)):p.error('Positive fraction requires a source pool')
    if args.steps_per_epoch<1:p.error('steps-per-epoch must be positive')
    o,a,s,v=load()
    oo=nested(o[1],777)
    if args.clean_original:oo=oo[~o[3][oo]]
    aa=nested(a[1],778)
    sl={r['id']:r for r in read_csv(S_PATH/'lineage.csv')}
    ss=nested(s[1],779,np.array([sl[i]['source_pool'] for i in s[2]]))
    selected={}
    for cat,d,order,n in zip('OAS',(o,a,s),(oo,aa,ss),args.counts):
        if len(order)<n:p.error(f'Not enough recordings for {cat}')
        selected[cat]=d[2][order[:n]].tolist()
    with np.load(BASE/'dataset.npz') as f:base={k:f[k] for k in f.files}
    val_ids=base['recording_ids'][base['splits']=='validation'].tolist()
    assert len(set(val_ids)&set(selected['O']))==0
    selected['O']+=val_ids
    al={r['id']:r for r in read_csv(A_PATH/'lineage.csv')}
    orig_train=set(base['recording_ids'][(base['splits']=='train')&~base['training_only']])
    assert all(al[r]['parent'] in orig_train and al[r]['parent'] in set(selected['O']) for r in selected['A'])
    assert all(not sl[r]['parent'] for r in selected['S'])
    sources={'O':BASE/'dataset.npz','A':A_PATH/'dataset.npz','S':S_PATH/'synthetic_only.npz'}
    static={'classes','channels','modes','decimation','window_samples'}
    arrays={k:[] for k in base if k not in static}
    manifest=[];lineage=[]
    for cat,path in sources.items():
        with np.load(path) as f:
            lookup={r:i for i,r in enumerate(f['recording_ids'])}
            ix=np.array([lookup[r] for r in selected[cat]],dtype=int)
            for key in static:assert np.array_equal(f[key],base[key])
            for key in arrays:arrays[key].append(f[key][ix])
        mr={r['recording_id']:r for r in read_csv(path.parent/'manifest.csv')}
        for rid in selected[cat]:
            row=dict(mr[rid]);row['category']=cat
            assert cat=='O' or row['split']=='train'
            manifest.append(row)
            if cat!='O':
                parent=(al if cat=='A' else sl)[rid]
                lineage.append({**parent,'category':cat})
    out={**{k:np.concatenate(v,axis=0) for k,v in arrays.items()},**{k:base[k] for k in static}}
    ids=out['recording_ids']
    assert len(set(ids))==len(ids)==sum(args.counts)+len(val_ids)
    assert ids.tolist()==[r['recording_id'] for r in manifest]
    for k in arrays:
        b=out[k][out['splits']=='validation']
        assert np.array_equal(b,base[k][base['splits']=='validation']),k
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output/'dataset.npz',**out)
    write_csv(args.output/'manifest.csv',manifest);write_csv(args.output/'lineage.csv',lineage)
    (args.output/'normalization.json').write_bytes((A_PATH/'normalization.json').read_bytes())
    conf=json.loads((A_PATH/'export_config.json').read_text())
    conf.pop('selection',None);conf.pop('recommended_synthetic_sampling_fraction',None)
    conf['training_mixture']={'counts':dict(zip('OAS',args.counts)),
          'fractions':dict(zip('OAS',args.fractions)),'steps_per_epoch':args.steps_per_epoch,
          'clean_original':args.clean_original,'original_nn_rate_hz':float(np.median(base['nn_rate_hz'][base['splits']=='train'])),'sampling':'source quota with replacement',
          'source_paths':{k:str(v.relative_to(ROOT)) for k,v in sources.items()},
          'source_hashes':{k:fingerprint(v) for k,v in sources.items()},
          'validation':'unchanged original-only holdout'}
    conf['split_policy']='fixed original holdout; all A/S train-only'
    (args.output/'export_config.json').write_text(json.dumps(conf,indent=2)+'\n')
    print(json.dumps(conf['training_mixture'],indent=2),flush=True)

if __name__=='__main__':main()

#!/usr/bin/env python3
"""Verify separation and novelty of independent S, without changing O or A.

Raw exact hashes and mixed-Q12 exact hashes are checked against all O, against
A, and across the tested S archives. Invariant novelty is measured relative
to clean O training only; no validation inputs affect S selection.
"""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from independentNovelty import descriptor,fit_reference

ROOT=Path(__file__).resolve().parents[1]
BUILD=ROOT/'.build'
BASE=ROOT/'trainingData_mixed/dataset.npz'

def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x,dtype='<i2').tobytes()).digest()

def hashes(x):
    return {digest(v) for v in x}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sources',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--export-pure',action='store_true',help='Create a standalone S-only archive with no O rows')
    args=p.parse_args()
    with np.load(BASE,allow_pickle=False) as src:
        base={k:src[k] for k in src.files}
    ids=base['recording_ids'];n=len(ids)
    clean=(base['splits']=='train')&~base['training_only']
    classes=base['classes']
    refs={}
    for c in range(len(classes)):
        refs[c]=fit_reference(base['FIR_q6'][clean&(base['labels']==c)])
    print('Hashing original and augmented raw measurements',flush=True)
    oh=set()
    for rid in ids:
        path=ROOT/'Data'/(rid+'.csv')
        v=np.loadtxt(path,delimiter=',',skiprows=1,usecols=(1,2,3,4,5,6))
        assert np.isfinite(v).all() and np.all(v==np.rint(v)) and np.all(np.abs(v.astype(np.int64))<=32768)
        oh.add(digest(v))
    oq=hashes(base['mixed_q12'])
    aug=BUILD/'trainingData_augmented_4k'
    with np.load(aug/'dataset.npz',allow_pickle=False) as src:
        aq=hashes(src['mixed_q12'][n:])
    ah=set()
    for row in csv.DictReader((aug/'lineage.csv').open()):
        with np.load(ROOT/row['raw_archive'],allow_pickle=False) as f:
            ah.add(digest(f['raw_counts']))
    sh=set();sq=set();sids=set();report={}
    for folder in args.sources:
        with np.load(folder/'dataset.npz',allow_pickle=False) as src:
            arrays={k:src[k] for k in src.files}
        keys=[k for k,v in base.items() if v.ndim and len(v)==n]
        for k,v in base.items():
            assert np.array_equal(v,arrays[k][:n] if k in keys else arrays[k]),f'Changed O: {k}'
        pure={k:v[n:] if k in keys else v for k,v in arrays.items()}
        si=pure['recording_ids'];sy=pure['labels']
        assert len(set(si))==len(si) and not set(si)&sids
        sids.update(si)
        assert np.all(pure['splits']=='train') and np.all(pure['training_only'])
        rows={r['id']:r for r in csv.DictReader((folder/'lineage.csv').open())}
        assert set(rows)==set(si)
        assert all(not r['parent'] and r['source_kind']=='independent_synthetic' for r in rows.values())
        exact=dict(raw_original=0,raw_augmented=0,raw_synthetic=0,
                   mixed_original=0,mixed_augmented=0,mixed_synthetic=0)
        for rid,window in zip(si,pure['mixed_q12']):
            row=rows[rid]
            with np.load(folder/'raw'/f"independent_{row['seed']}.npz",allow_pickle=False) as f:
                raw=f['raw_counts']
                assert raw.dtype==np.int16 and raw.ndim==2 and raw.shape[1]==6
                assert not np.any(np.abs(raw.astype(np.int32))>=32700)
                h=digest(raw)
            q=digest(window)
            exact['raw_original']+=int(h in oh);exact['raw_augmented']+=int(h in ah);exact['raw_synthetic']+=int(h in sh)
            exact['mixed_original']+=int(q in oq);exact['mixed_augmented']+=int(q in aq);exact['mixed_synthetic']+=int(q in sq)
            sh.add(h);sq.add(q)
        stats={}
        for c,label in enumerate(classes):
            ref,floor,natural=refs[c]
            v=np.stack([descriptor(r) for r in pure['FIR_q6'][sy==c]])
            dist=(cdist(v,ref)/np.sqrt(v.shape[1])).min(1)
            stats[str(label)]=dict(count=len(dist),floor=floor,real_nearest_p05_p10_p50_p90=natural.tolist(),
                                   generated_nearest_min_p10_p50_p90=np.quantile(dist,[0,.1,.5,.9]).tolist(),
                                   below_floor=int((dist<floor-1e-10).sum()))
        result=dict(count=len(si),exact_matches=exact,classes=stats,unchanged_original_count=n)
        report[folder.name]=result
        print(folder.name,'exact matches',exact,'near-copy floor violations',sum(v['below_floor'] for v in stats.values()),flush=True)
        if args.export_pure:
            dest=folder/'synthetic_only.npz'
            np.savez_compressed(dest,**pure)
            print('Saved pure S archive',dest,flush=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        assert not any(exact.values()),'Exact match detected'
        assert not sum(v['below_floor'] for v in stats.values()),'Near-copy check failed'
    print('All separation checks passed',flush=True)

if __name__=='__main__':main()

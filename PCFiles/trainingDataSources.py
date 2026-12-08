"""Shared deterministic data pool selection and export utilities (O/A/S)."""
import csv
import json
import hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BUILD=ROOT/'.build'
BASE=ROOT/'trainingData_mixed/dataset.npz'

def load_original():
    with np.load(BASE,allow_pickle=False) as a:
        x=a['mixed_q12']; y=a['labels']; ids=a['recording_ids']; splits=a['splits']
        restricted=a['training_only']
    return x,y,ids,splits,restricted

def load_augmented(folder,base):
    bx,by,bids,bs,br=base
    with np.load(folder/'dataset.npz',allow_pickle=False) as a:
        n=len(bids)
        assert np.array_equal(a['mixed_q12'][:n],bx)
        assert np.array_equal(a['labels'][:n],by)
        assert np.array_equal(a['recording_ids'][:n],bids)
        assert np.array_equal(a['splits'][:n],bs)
        assert np.all(a['splits'][n:]=='train') and np.all(a['training_only'][n:])
        x=a['mixed_q12'][n:]; y=a['labels'][n:]; ids=a['recording_ids'][n:]
    lineage={r['id']:r for r in csv.DictReader((folder/'lineage.csv').open())}
    assert set(ids)==set(lineage)
    clean=set(bids[(bs=='train') & ~br])
    assert all(r['parent'] in clean for r in lineage.values())
    method=np.array([lineage[i]['method'] for i in ids])
    return x,y,ids,method

def balanced_order(y,m,seed):
    # Interleave five classes and both methods, keeping a nested ordering.
    rng=np.random.default_rng(seed)
    groups=[rng.permutation(np.flatnonzero((y==label)&(m==method))).tolist()
            for label in range(5) for method in ('noise','motion')]
    out=[]
    while any(groups):
        for group in groups:
            if group: out.append(group.pop())
    return np.array(out,dtype=int)

def export_selected(output, size=4000):
    """Export the exact nested pool used by the benchmark; preserve real rows."""
    base=load_original()
    x,y,ids,splits,restricted=base
    n=len(ids)
    folders=[BUILD/'trainingData_augmented',BUILD/'trainingData_augmented_5k']
    chosen=[]
    remaining=size
    for folder,seed in zip(folders,(886,887)):
        sx,sy,si,sm=load_augmented(folder,base)
        order=balanced_order(sy,sm,seed)[:remaining]
        chosen.append((folder,order,si[order]))
        remaining-=len(order)
    if remaining:
        raise ValueError('Requested pool exceeds accepted augmented samples')
    all_ids=[str(i) for _,_,selected in chosen for i in selected]
    assert len(set(all_ids))==size
    if output.exists():
        raise FileExistsError(output)
    with np.load(BASE,allow_pickle=False) as a:
        arrays={k:a[k] for k in a.files}
    record_keys=[k for k,v in arrays.items() if v.ndim and len(v)==n]
    manifest=list(csv.DictReader((BASE.parent/'manifest.csv').open()))
    assert [r['recording_id'] for r in manifest]==ids.tolist()
    lineage=[]
    for folder,order,selected in chosen:
        with np.load(folder/'dataset.npz',allow_pickle=False) as a:
            for k in record_keys:
                arrays[k]=np.concatenate([arrays[k],a[k][n+order]])
        rows={r['recording_id']:r for r in csv.DictReader((folder/'manifest.csv').open())}
        sources={r['id']:r for r in csv.DictReader((folder/'lineage.csv').open())}
        for rid in selected:
            manifest.append(rows[rid])
            lineage.append({**sources[rid],
                            'raw_archive':str((folder/'raw'/(rid.split('/')[1]+'.npz')).relative_to(ROOT))})
    assert np.array_equal(arrays['recording_ids'][n:],all_ids)
    assert np.all(arrays['training_only'][n:]) and np.all(arrays['splits'][n:]=='train')
    output.mkdir(parents=True)
    np.savez_compressed(output/'dataset.npz',**arrays)
    for name,rows in [('manifest',manifest),('lineage',lineage)]:
        with (output/(name+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
    (output/'normalization.json').write_bytes((folders[0]/'normalization.json').read_bytes())
    config=json.loads((folders[0]/'export_config.json').read_text())
    config['selection']={'policy':'nested balanced class/method subset','count':size,'seeds':[886,887],
                         'source_archives':{str(f.relative_to(ROOT)):hashlib.sha256((f/'dataset.npz').read_bytes()).hexdigest() for f in folders}}
    config['recommended_synthetic_sampling_fraction']=.95
    (output/'export_config.json').write_text(json.dumps(config,indent=2)+'\n')
    print(f'Exported {size} augmented and {n} original recordings to {output}',flush=True)


A_PATH=BUILD/'trainingData_augmented_4k'
S_PATH=BUILD/'trainingData_independent_synthetic_7k'
def load():
    base=load_original()
    x,y,ids,split,restricted=base
    tr=split=='train';va=split=='validation'
    ax,ay,ai,am=load_augmented(A_PATH,base)
    with np.load(S_PATH/'synthetic_only.npz') as s:
        sx,sy,si=s['mixed_q12'],s['labels'],s['recording_ids']
        assert np.all(s['splits']=='train') and np.all(s['training_only'])
    assert not(set(ids)&set(si) or set(ai)&set(si))
    lineage={r['id']:r for r in csv.DictReader((S_PATH/'lineage.csv').open())}
    assert set(lineage)==set(si) and all(not r['parent'] and r['source_kind']=='independent_synthetic' for r in lineage.values())
    return (x[tr],y[tr],ids[tr],restricted[tr]),(ax,ay,ai),(sx,sy,si),(x[va],y[va])

def nested(y,seed,groups=None):
    rng=np.random.default_rng(seed)
    if groups is None:groups=np.zeros(len(y),int)
    bins=[list(rng.permutation(np.flatnonzero((y==c)&(groups==g)))) for c in range(5) for g in np.unique(groups)]
    # Weighted fair selection preserves generator proportions as well as classes.
    sizes=np.array([len(v) for v in bins]);used=np.zeros(len(bins),int);out=[]
    for i in range(len(y)):
        candidates=np.where(used<sizes)[0]
        j=candidates[np.argmin((used[candidates]+.5)/sizes[candidates])]
        out.append(bins[j][used[j]]);used[j]+=1
    return np.array(out)

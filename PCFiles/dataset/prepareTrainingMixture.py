#!/usr/bin/env python3
"""Download exact processed A/S pools, or regenerate them, then build O/A/S."""
import argparse,csv,hashlib,json,os,shutil,subprocess,sys,tarfile,tempfile,urllib.request
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/'.build'
BASE=ROOT/'trainingData_mixed/dataset.npz'

def read_csv(path):
    with path.open() as f:return list(csv.DictReader(f))

def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)

def fingerprint(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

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
    lineage={r['id']:r for r in read_csv(folder/'lineage.csv')}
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

def export_selected(output):
    """Export the exact tested augmented pool; preserve real rows."""
    size=4000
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
    manifest=read_csv(BASE.parent/'manifest.csv')
    assert [r['recording_id'] for r in manifest]==ids.tolist()
    lineage=[]
    for folder,order,selected in chosen:
        with np.load(folder/'dataset.npz',allow_pickle=False) as a:
            for k in record_keys:
                arrays[k]=np.concatenate([arrays[k],a[k][n+order]])
        rows={r['recording_id']:r for r in read_csv(folder/'manifest.csv')}
        sources={r['id']:r for r in read_csv(folder/'lineage.csv')}
        for rid in selected:
            manifest.append(rows[rid])
            lineage.append({**sources[rid],
                            'raw_archive':str((folder/'raw'/(rid.split('/')[1]+'.npz')).relative_to(ROOT))})
    assert np.array_equal(arrays['recording_ids'][n:],all_ids)
    assert np.all(arrays['training_only'][n:]) and np.all(arrays['splits'][n:]=='train')
    output.mkdir(parents=True)
    np.savez_compressed(output/'dataset.npz',**arrays)
    write_csv(output/'manifest.csv',manifest);write_csv(output/'lineage.csv',lineage)
    (output/'normalization.json').write_bytes((folders[0]/'normalization.json').read_bytes())
    config=json.loads((folders[0]/'export_config.json').read_text())
    config['selection']={'policy':'nested balanced class/method subset','count':size,'seeds':[886,887],
                         'source_archives':{str(f.relative_to(ROOT)):fingerprint(f/'dataset.npz') for f in folders}}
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
    lineage={r['id']:r for r in read_csv(S_PATH/'lineage.csv')}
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

def export_synthetic_pool(sources,out):
    """Combine independently synthetic (S) archives only; never include O or A."""
    out=out.resolve()
    if out.exists():raise FileExistsError(out)
    arrays=[];lineage=[];manifests=[];fingerprints={}
    for source in sources:
        source=source.resolve()
        path=source/'synthetic_only.npz'
        with np.load(path,allow_pickle=False) as f:
            a={k:f[k] for k in f.files}
        ids=a['recording_ids']
        assert np.all(a['splits']=='train') and np.all(a['training_only'])
        rows={r['id']:r for r in read_csv(source/'lineage.csv')}
        assert set(rows)==set(ids)
        assert all(not r['parent'] and r['source_kind']=='independent_synthetic' for r in rows.values())
        mr={r['recording_id']:r for r in read_csv(source/'manifest.csv')}
        for rid in ids:
            row=dict(rows[rid])
            raw=source/'raw'/f"independent_{row['seed']}.npz"
            assert raw.is_file()
            row['raw_archive']=str(raw.relative_to(ROOT))
            row['source_pool']=source.name
            lineage.append(row)
            manifest=dict(mr[rid])
            assert manifest['source']=='independent_synthetic'
            manifests.append(manifest)
        fingerprints[source.name]=fingerprint(path)
        arrays.append(a)
    static={'classes','channels','modes','decimation','window_samples'}
    result={}
    for k in arrays[0]:
        if k in static:
            assert all(np.array_equal(a[k],arrays[0][k]) for a in arrays)
            result[k]=arrays[0][k]
        else:
            assert all(len(a[k])==len(a['recording_ids']) for a in arrays)
            result[k]=np.concatenate([a[k] for a in arrays],axis=0)
    ids=result['recording_ids']
    assert len(set(ids))==len(ids)==len(lineage)==len(manifests)
    assert ids.tolist()==[r['id'] for r in lineage]==[r['recording_id'] for r in manifests]
    out.mkdir(parents=True)
    np.savez_compressed(out/'synthetic_only.npz',**result)
    write_csv(out/'lineage.csv',lineage);write_csv(out/'manifest.csv',manifests)
    conf=dict(category='S',original_count=0,augmented_count=0,synthetic_count=len(ids),
              class_counts=dict(zip(result['classes'].tolist(),np.bincount(result['labels'],minlength=len(result['classes'])).tolist())),
              source_archives=fingerprints,source_paths=[str(p.resolve().relative_to(ROOT)) for p in sources],
              validation='Use original validation separately; this archive has no validation or original rows.')
    (out/'pool_config.json').write_text(json.dumps(conf,indent=2)+'\n')
    print(json.dumps(conf,indent=2),flush=True)

def export_mixture(output):
    """Materialize a source-tagged training view; the O, A, S pools stay separate."""
    counts=(475,2000,7000);fractions=(.046875,.75,.203125)
    if output.exists():raise FileExistsError(output)
    o,a,s,_=load()
    oo=nested(o[1],777)
    oo=oo[~o[3][oo]]
    aa=nested(a[1],778)
    sl={r['id']:r for r in read_csv(S_PATH/'lineage.csv')}
    ss=nested(s[1],779,np.array([sl[i]['source_pool'] for i in s[2]]))
    selected={}
    for cat,d,order,n in zip('OAS',(o,a,s),(oo,aa,ss),counts):
        if len(order)<n:raise ValueError(f'Not enough recordings for {cat}')
        selected[cat]=d[2][order[:n]].tolist()
    with np.load(BASE) as f:base={k:f[k] for k in f.files}
    val_ids=base['recording_ids'][base['splits']=='validation'].tolist()
    assert len(set(val_ids)&set(selected['O']))==0
    selected['O']+=val_ids
    al={r['id']:r for r in read_csv(A_PATH/'lineage.csv')}
    orig_train=set(base['recording_ids'][(base['splits']=='train')&~base['training_only']])
    assert all(al[r]['parent'] in orig_train and al[r]['parent'] in set(selected['O']) for r in selected['A'])
    assert all(not sl[r]['parent'] for r in selected['S'])
    sources={'O':BASE,'A':A_PATH/'dataset.npz','S':S_PATH/'synthetic_only.npz'}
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
    assert len(set(ids))==len(ids)==sum(counts)+len(val_ids)
    assert ids.tolist()==[r['recording_id'] for r in manifest]
    for k in arrays:
        b=out[k][out['splits']=='validation']
        assert np.array_equal(b,base[k][base['splits']=='validation']),k
    output.mkdir(parents=True)
    np.savez_compressed(output/'dataset.npz',**out)
    write_csv(output/'manifest.csv',manifest);write_csv(output/'lineage.csv',lineage)
    (output/'normalization.json').write_bytes((A_PATH/'normalization.json').read_bytes())
    conf=json.loads((A_PATH/'export_config.json').read_text())
    conf.pop('selection',None);conf.pop('recommended_synthetic_sampling_fraction',None)
    conf['training_mixture']={'counts':dict(zip('OAS',counts)),
          'fractions':dict(zip('OAS',fractions)),'steps_per_epoch':48,
          'clean_original':True,'original_nn_rate_hz':float(np.median(base['nn_rate_hz'][base['splits']=='train'])),'sampling':'source quota with replacement',
          'source_paths':{k:str(v.relative_to(ROOT)) for k,v in sources.items()},
          'source_hashes':{k:fingerprint(v) for k,v in sources.items()},
          'validation':'unchanged original-only holdout'}
    conf['split_policy']='fixed original holdout; all A/S train-only'
    (output/'export_config.json').write_text(json.dumps(conf,indent=2)+'\n')
    print(json.dumps(conf['training_mixture'],indent=2),flush=True)

def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x,dtype='<i2').tobytes()).digest()

def hashes(x):
    return {digest(v) for v in x}

def audit_synthetic(sources, output):
    """Check exact duplicates and near-copies; export pure S rows."""
    from generateIndependentSynthetic import descriptor, fit_reference
    from scipy.spatial.distance import cdist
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
    for folder in sources:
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
        dest=folder/'synthetic_only.npz'
        np.savez_compressed(dest,**pure)
        output.write_text(json.dumps(report,indent=2)+'\n')
        assert not any(exact.values()),'Exact match detected'
        assert not sum(v['below_floor'] for v in stats.values()),'Near-copy check failed'
    print('All separation checks passed',flush=True)



RELEASE='gesture-training-data-v1'
URL='https://github.com/PascalBjorstorp/EmbeddedFinalAssignment/releases/download/'+RELEASE+'/'
ASSETS={
 'augmented-4k.tar':(A_PATH,'cfa671cec12e1711148670c5f07852114f39703cf2b52f21143b61ab3bf22fe8'),
 'synthetic-7k.tar':(S_PATH,'687ad8cbdd69f90a394c69d2dafd2fc6b32406915b8125b9eed440ec9060eb39'),
}

def run(script,*args):
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    subprocess.run([sys.executable,str(Path(__file__).resolve().parent/script),*map(str,args)],cwd=ROOT,env=env,check=True)

def download():
    BUILD.mkdir(exist_ok=True)
    for name,(dest,expected) in ASSETS.items():
        if dest.exists():
            print('Retaining existing',dest,flush=True);continue
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            archive=Path(tmp)/name
            print('Downloading',name,flush=True)
            urllib.request.urlretrieve(URL+name,archive)
            if fingerprint(archive)!=expected:raise ValueError('Dataset release checksum mismatch: '+name)
            stage=Path(tmp)/dest.name;stage.mkdir()
            with tarfile.open(archive) as tar:
                for m in tar.getmembers():
                    parts=Path(m.name).parts
                    if m.isdir() and parts==(dest.name,):continue
                    if not m.isfile() or len(parts)!=2 or parts[0]!=dest.name or parts[1] in ('.','..'):
                        raise ValueError('Unexpected dataset archive member: '+m.name)
                    with tar.extractfile(m) as src,(stage/parts[1]).open('wb') as dst:
                        shutil.copyfileobj(src,dst)
            stage.rename(dest)

def regenerate(jobs):
    if sys.platform!='linux':raise RuntimeError('Raw-domain generation currently requires Linux (fork process pools). Use download on other systems.')
    jobs=['--jobs',jobs]
    if not A_PATH.exists():
        for name,n,seed in [('trainingData_augmented',200,20261208),('trainingData_augmented_5k',1000,20262000)]:
            if not (BUILD/name).exists():
                run('generateSensorDataset.py','--per-class',n,'--seed',seed,'--output',BUILD/name,*jobs)
        export_selected(A_PATH)
    if not S_PATH.exists():
        folders=[]
        for name,n,seed,flags in [('trainingData_independent_synthetic_v4_4k',800,46000000,()),('trainingData_independent_synthetic_v6',400,47000000,('--local-mixture',)),('trainingData_independent_synthetic_v7',200,48000000,('--world-frame',))]:
            f=BUILD/name;folders.append(f)
            if not f.exists():run('generateIndependentSynthetic.py','--per-class',n,'--seed',seed,'--output',f,*flags,*jobs)
        audit_synthetic(folders,BUILD/'independent_synthetic_novelty_audit.json')
        export_synthetic_pool(folders,S_PATH)

V2_RELEASE = 'gesture-training-data-v2'
V2_ASSET = 'gesture-training-data-v2.tar'
V2_SHA256 = '6057008cad53e4b0e51be47037708e7394aa0e1b5b848a2b4084525eb50d8ab5'
V2_FOLDER = 'trainingData_OAS_v2'
V2_FILES = {'dataset.npz','manifest.csv','lineage.csv','normalization.json','export_config.json'}

def prepare_v2(output, archive=None):
    """Install exact versioned training data, without touching older caches."""
    output=output.resolve()
    if output.exists():
        config=json.loads((output/'export_config.json').read_text())
        if config.get('dataset_version')!=V2_RELEASE or not all((output/k).is_file() for k in V2_FILES):
            raise ValueError(f'Existing directory is not the v2 dataset: {output}')
        print('Using existing v2 mixture:',output,flush=True)
        return
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        tmp=Path(tmp)
        if archive is None:
            archive=tmp/V2_ASSET
            url=f'https://github.com/PascalBjorstorp/EmbeddedFinalAssignment/releases/download/{V2_RELEASE}/{V2_ASSET}'
            print('Downloading',url,flush=True)
            urllib.request.urlretrieve(url,archive)
        if fingerprint(archive)!=V2_SHA256:raise ValueError('Dataset release checksum mismatch')
        stage=tmp/'stage';stage.mkdir();seen=set()
        with tarfile.open(archive) as tar:
            for m in tar.getmembers():
                parts=Path(m.name).parts
                if not m.isfile() or len(parts)!=2 or parts[0]!=V2_FOLDER or parts[1] not in V2_FILES or parts[1] in seen:
                    raise ValueError('Unexpected archive member: '+m.name)
                seen.add(parts[1])
                with tar.extractfile(m) as src,(stage/parts[1]).open('wb') as dst:shutil.copyfileobj(src,dst)
        if seen!=V2_FILES:raise ValueError('Incomplete training dataset')
        stage.rename(output)
    print('Installed',output,flush=True)

def main():
    p=argparse.ArgumentParser(description='Install the shared v2 gesture training dataset.')
    p.add_argument('--output',type=Path,default=BUILD/V2_FOLDER)
    p.add_argument('--archive',type=Path,help='Install from a local copy of the exact release archive')
    args=p.parse_args()
    prepare_v2(args.output,args.archive)
if __name__=='__main__':main()

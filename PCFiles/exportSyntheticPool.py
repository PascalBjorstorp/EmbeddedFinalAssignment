#!/usr/bin/env python3
"""Combine independently synthetic (S) archives only; never include O or A."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sources',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    out=args.output.resolve()
    if out.exists():raise FileExistsError(out)
    arrays=[];lineage=[];manifests=[];fingerprints={}
    for source in args.sources:
        source=source.resolve()
        path=source/'synthetic_only.npz'
        with np.load(path,allow_pickle=False) as f:
            a={k:f[k] for k in f.files}
        ids=a['recording_ids'];n=len(ids)
        assert np.all(a['splits']=='train') and np.all(a['training_only'])
        rows={r['id']:r for r in csv.DictReader((source/'lineage.csv').open())}
        assert set(rows)==set(ids)
        assert all(not r['parent'] and r['source_kind']=='independent_synthetic' for r in rows.values())
        mr={r['recording_id']:r for r in csv.DictReader((source/'manifest.csv').open())}
        for rid in ids:
            row=dict(rows[rid])
            raw=source/'raw'/f"independent_{row['seed']}.npz"
            assert raw.is_file()
            row['raw_archive']=str(raw.relative_to(root))
            row['source_pool']=source.name
            lineage.append(row)
            manifest=dict(mr[rid])
            assert manifest['source']=='independent_synthetic'
            manifests.append(manifest)
        fingerprints[source.name]=hashlib.sha256(path.read_bytes()).hexdigest()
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
    for name,rows in [('lineage',lineage),('manifest',manifests)]:
        keys=list(dict.fromkeys(k for row in rows for k in row))
        with (out/(name+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    conf=dict(category='S',original_count=0,augmented_count=0,synthetic_count=len(ids),
              class_counts=dict(zip(result['classes'].tolist(),np.bincount(result['labels'],minlength=len(result['classes'])).tolist())),
              source_archives=fingerprints,source_paths=[str(p.resolve().relative_to(root)) for p in args.sources],
              validation='Use original validation separately; this archive has no validation or original rows.')
    (out/'pool_config.json').write_text(json.dumps(conf,indent=2)+'\n')
    print(json.dumps(conf,indent=2),flush=True)
if __name__=='__main__':main()

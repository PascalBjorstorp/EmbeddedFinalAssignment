#!/usr/bin/env python3
"""Download exact processed A/S pools, or regenerate them, then build O/A/S."""
import argparse,hashlib,subprocess,sys,tarfile,tempfile,urllib.request,os
from pathlib import Path
from trainingDataSources import ROOT,BUILD,A_PATH,S_PATH

RELEASE='gesture-training-data-v1'
URL='https://github.com/PascalBjorstorp/EmbeddedFinalAssignment/releases/download/'+RELEASE+'/'
ASSETS={
 'augmented-4k.tar':(A_PATH,'cfa671cec12e1711148670c5f07852114f39703cf2b52f21143b61ab3bf22fe8'),
 'synthetic-7k.tar':(S_PATH,'687ad8cbdd69f90a394c69d2dafd2fc6b32406915b8125b9eed440ec9060eb39'),
}

def run(script,*args):
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    subprocess.run([sys.executable,str(ROOT/'PCFiles'/script),*map(str,args)],cwd=ROOT,env=env,check=True)

def download():
    BUILD.mkdir(exist_ok=True)
    for name,(dest,expected) in ASSETS.items():
        if dest.exists():
            print('Retaining existing',dest,flush=True);continue
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            archive=Path(tmp)/name
            print('Downloading',name,flush=True)
            urllib.request.urlretrieve(URL+name,archive)
            with archive.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
            if actual!=expected:raise ValueError('Dataset release checksum mismatch: '+name)
            stage=Path(tmp)/dest.name;stage.mkdir()
            with tarfile.open(archive) as tar:
                for m in tar.getmembers():
                    parts=Path(m.name).parts
                    if m.isdir() and parts==(dest.name,):continue
                    if not m.isfile() or len(parts)!=2 or parts[0]!=dest.name or parts[1] in ('.','..'):
                        raise ValueError('Unexpected dataset archive member: '+m.name)
                    with tar.extractfile(m) as src,(stage/parts[1]).open('wb') as dst:
                        import shutil
                        shutil.copyfileobj(src,dst)
            stage.rename(dest)

def regenerate(jobs):
    if sys.platform!='linux':raise RuntimeError('Raw-domain generation currently requires Linux (fork process pools). Use download on other systems.')
    jobs=['--jobs',jobs]
    if not A_PATH.exists():
        for name,n,seed in [('trainingData_augmented',200,20261208),('trainingData_augmented_5k',1000,20262000)]:
            if not (BUILD/name).exists():
                run('generateSensorDataset.py','--per-class',n,'--seed',seed,'--output',BUILD/name,*jobs)
        from trainingDataSources import export_selected
        export_selected(A_PATH,4000)
    if not S_PATH.exists():
        folders=[]
        for name,n,seed,flags in [('trainingData_independent_synthetic_v4_4k',800,46000000,()),('trainingData_independent_synthetic_v6',400,47000000,('--local-mixture',)),('trainingData_independent_synthetic_v7',200,48000000,('--world-frame',))]:
            f=BUILD/name;folders.append(f)
            if not f.exists():run('generateIndependentSynthetic.py','--per-class',n,'--seed',seed,'--output',f,*flags,*jobs)
        run('auditIndependentSynthetic.py','--sources',*folders,'--output',BUILD/'independent_synthetic_novelty_audit.json','--export-pure')
        run('exportSyntheticPool.py','--sources',*folders,'--output',S_PATH)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--regenerate',action='store_true',help='Generate from tracked original recordings instead of downloading')
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--output',type=Path,default=BUILD/'trainingData_OAS')
    args=p.parse_args()
    if args.regenerate:regenerate(args.jobs)
    else:download()
    if args.output.exists():print('Retaining existing mixture:',args.output);return
    run('exportTrainingMixture.py','--counts',475,2000,7000,'--fractions',.046875,.75,.203125,'--clean-original','--output',args.output)
if __name__=='__main__':main()

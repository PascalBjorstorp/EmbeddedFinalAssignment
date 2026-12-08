"""Reproducible source-balanced minibatches (O, A, S are never conflated)."""
import numpy as np
import torch

CATEGORIES=("O","A","S")

class SourceBatchSampler:
    """Draw with replacement from source pools; carry fractional quotas across batches.

    Epoch length is fixed independently of the size of the generated datasets.
    Small batches need not contain all sources, but long-run proportions match
    the requested fractions to within rounding of a few examples.
    """
    def __init__(self, sources, fractions, batch_size, steps, seed):
        self.fractions=np.asarray([fractions.get(c,0.) for c in CATEGORIES],dtype=float)
        if set(fractions)-set(CATEGORIES) or not np.isfinite(self.fractions).all() or np.any(self.fractions<0) or not np.isclose(self.fractions.sum(),1):
            raise ValueError("O/A/S fractions must be nonnegative and sum to one")
        self.batch_size=int(batch_size)
        self.steps=int(steps)
        if self.batch_size<1 or self.steps<1:raise ValueError("Positive batch size and steps required")
        sources=np.asarray(sources)
        if not np.isin(sources,CATEGORIES).all():raise ValueError("Unknown source category")
        self.pools=[torch.from_numpy(np.flatnonzero(sources==c)) for c in CATEGORIES]
        if any(f>0 and not len(p) for f,p in zip(self.fractions,self.pools)):
            raise ValueError("Requested training source is empty")
        self.rng=torch.Generator().manual_seed(seed)
        self.drawn=np.zeros(3,dtype=np.int64)
        self.total=0

    def __len__(self):return self.steps

    def __iter__(self):
        active=np.flatnonzero(self.fractions>0)
        for _ in range(self.steps):
            self.total+=self.batch_size
            expected=self.total*self.fractions
            quota=np.maximum(0,np.floor(expected+1e-10).astype(np.int64)-self.drawn)
            # Resolve rounding with cumulative deficit, retaining source
            # fractions even for a batch of 16 at e.g. 5% O.
            while quota.sum()<self.batch_size:
                j=active[np.argmax((expected-self.drawn-quota)[active])]
                quota[j]+=1
            while quota.sum()>self.batch_size:
                valid=np.flatnonzero(quota>0)
                j=valid[np.argmin((expected-self.drawn-quota)[valid])]
                quota[j]-=1
            self.drawn+=quota
            indices=torch.cat([p[torch.randint(len(p),(int(n),),generator=self.rng)] for p,n in zip(self.pools,quota) if n])
            yield indices[torch.randperm(len(indices),generator=self.rng)].tolist()

    def audit(self):
        return dict(zip(CATEGORIES,self.drawn.tolist()))

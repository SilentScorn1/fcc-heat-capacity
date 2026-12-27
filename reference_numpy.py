"""Optional local reference. Explicit primitive-cell force matrices and LAPACK eigenvalues."""
import json
from pathlib import Path
import argparse
import numpy as np
import worker
import verify

def reference(job):
    worker.validate(job)
    n=job['mesh'];t=job['shear_permille']/1000
    primitive=np.ones((3,3))-np.eye(3)
    edges=np.array([(1,0,0),(0,1,0),(0,0,1),(1,-1,0),(1,0,-1),(0,1,-1)])
    vectors=edges@primitive
    directions=vectors/np.linalg.norm(vectors,axis=1)[:,None]
    blocks=np.array([t*np.eye(3)+(1-t)*np.outer(d,d) for d in directions]).reshape(6,9)
    ij=np.indices((n,n)).reshape(2,-1).T
    samples=np.column_stack([ij,np.zeros(len(ij))])
    heat=np.zeros(len(worker.TEMPERATURES));zpe=0.
    for k in range(n):
        samples[:,2]=k
        qs=(samples+.5)/n
        weight=2-2*np.cos(2*np.pi*(qs@edges.T))
        D=(weight@blocks).reshape(-1,3,3)
        lam=np.linalg.eigvalsh(D)
        if lam.min()<=0:raise ValueError('Reference eigenvalue is not positive')
        w=np.sqrt(lam)
        zpe+=np.sum(w)*.5
        for j,temp in enumerate(worker.TEMPERATURES):
            x=w/temp
            heat[j]+=np.sum(x*x*np.exp(-x)/np.expm1(-x)**2)
    return dict(id=worker.validate(job),input_sha256=worker.digest(job),q_count=n**3,
                mean_zero_point=float(zpe/n**3),heat_capacity=(heat/n**3).tolist(),numpy=np.__version__)


def check(job,result,ref):
    d=verify.invariants(job,result)
    for key in ('input_sha256','id','q_count'):
        verify.require(d[key]==ref[key],'Reference belongs to a different model')
    err=max(abs(a-b) for a,b in zip([d['mean_zero_point'],*d['heat_capacity']],
                                   [ref['mean_zero_point'],*ref['heat_capacity']],strict=True))
    verify.require(err<1e-9,'Numerical disagreement')
    return dict(status='verified',maximum_absolute_error=err,values_sha256=result['values_sha256'],reference=ref)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('job',type=Path);p.add_argument('result',type=Path)
    args=p.parse_args()
    job=worker.decode(args.job.read_bytes())
    result=worker.decode(args.result.read_bytes())
    print(json.dumps(check(job,result,reference(job)),indent=2))

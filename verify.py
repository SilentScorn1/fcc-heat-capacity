"""Independent assembly and rotations plus exact local replay of FCC benchmark results."""
import argparse
import itertools
import math
from pathlib import Path
import worker


def require(value,message):
    if not value:
        raise ValueError(message)


def invariants(job,result):
    name=worker.validate(job)
    require(type(result) is dict and set(result)=={'values','values_sha256'},'result schema')
    d=result['values']
    require(type(d) is dict and set(d)=={'id','input_sha256','q_count','mean_trace',
            'mean_trace_square_matrix','mean_zero_point','temperature','heat_capacity'},'values schema')
    require(worker.digest(d)==result['values_sha256'],'output digest disagreement')
    require(d['id']==name and d['input_sha256']==worker.digest(job),'wrong work unit')
    require(d['q_count']==job['mesh']**3,'wrong mesh coverage')
    require(d['temperature']==list(worker.TEMPERATURES),'wrong temperature grid')
    t=job['shear_permille']/1000
    # Discrete Fourier orthogonality on the full grid gives the first two moments.
    trace=12*(1+2*t)
    second=48*(1+2*t)**2+12*(1+2*t**2)
    require(abs(d['mean_trace']-trace)<1e-8,'first moment disagreement')
    require(abs(d['mean_trace_square_matrix']-second)<1e-8,'second moment disagreement')
    require(0<d['mean_zero_point']<=.5*math.sqrt(3*trace)+1e-10,'zero point bound exceeded')
    values=d['heat_capacity']
    require(type(values) is list and len(values)==len(worker.TEMPERATURES),'heat array length')
    require(all(type(y) in (int,float) and math.isfinite(y) and 0<=y<=3 for y in values)
            and values==sorted(values),'invalid heat capacities')
    return d


def frequencies(q,shear):
    # Assemble from primitive translations in Cartesian space instead of scalar components.
    primitive=((0,1,1),(1,0,1),(1,1,0))
    offsets=((1,0,0),(0,1,0),(0,0,1),(1,-1,0),(1,0,-1),(0,1,-1))
    matrix=[[0.]*3 for _ in range(3)]
    for offset in offsets:
        d=[sum(offset[j]*primitive[j][i] for j in range(3)) for i in range(3)]
        angle=2*math.pi*sum(a*b for a,b in zip(offset,q))
        amplitude=2*(1-math.cos(angle))
        for i in range(3):
            for j in range(3):
                matrix[i][j]+=amplitude*(shear*(i==j)+(1-shear)*d[i]*d[j]/2)
    # Real Jacobi rotations. Each update annihilates the largest off-diagonal entry.
    pairs=((0,1),(0,2),(1,2))
    for _ in range(36):
        i,j=max(pairs,key=lambda p:abs(matrix[p[0]][p[1]]))
        if abs(matrix[i][j])<1e-13:break
        a,b,c=matrix[i][i],matrix[j][j],matrix[i][j]
        angle=.5*math.atan2(2*c,b-a)
        C=math.cos(angle);S=math.sin(angle);k=3-i-j
        m,n=matrix[i][k],matrix[j][k]
        matrix[i][k]=matrix[k][i]=C*m-S*n
        matrix[j][k]=matrix[k][j]=S*m+C*n
        matrix[i][j]=matrix[j][i]=0.
        matrix[i][i]=C*C*a-2*S*C*c+S*S*b
        matrix[j][j]=S*S*a+2*S*C*c+C*C*b
    else:raise ArithmeticError('Rotation solver did not converge')
    return [math.sqrt(max(0.,matrix[i][i])) for i in range(3)]


def independent(job):
    n=job['mesh']
    require(n<=40,'Jacobi replay limited to pilot meshes through 40')
    t=job['shear_permille']/1000
    totals=[0.]*len(worker.TEMPERATURES);ground=0.
    # A translated reciprocal parallelepiped, physically equivalent by periodicity.
    for idx in itertools.product(range(n),repeat=3):
        q=[(i+.5)/n for i in idx]
        for w in frequencies(q,t):
            ground+=w/2
            for j,temp in enumerate(worker.TEMPERATURES):
                x=w/temp
                totals[j]+=x*x*math.exp(-x)/(-math.expm1(-x))**2 if x else 1.
    return [v/n**3 for v in [ground,*totals]]


def verify(job,result,jacobi=False):
    d=invariants(job,result)
    expected=worker.calculate(job)
    require(worker.canonical(result)==worker.canonical(expected),'output differs from full deterministic replay')
    error=None
    if jacobi:
        ref=independent(job)
        error=max(abs(a-b) for a,b in zip(ref,[d['mean_zero_point'],*d['heat_capacity']]))
        require(error<=1e-9,'independent Jacobi check failed')
    return dict(id=d['id'],status='verified',jacobi_max_error=error)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job',type=Path)
    parser.add_argument('result',type=Path)
    parser.add_argument('--jacobi',action='store_true')
    args=parser.parse_args()
    print(worker.canonical(verify(worker.decode(args.job.read_bytes()),
                                   worker.decode(args.result.read_bytes()),args.jacobi)).decode(),end='')

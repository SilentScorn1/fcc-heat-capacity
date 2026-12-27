"""Dimensionless monatomic FCC harmonic benchmark. MIT, 2026 FCC benchmark contributors."""
import hashlib
import json
import math
from pathlib import Path

MODEL = 'fcc-heat-v1'
TEMPERATURES = (0.04, 0.08, 0.16, 0.32, 1.0, 5.0)

def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()

def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()

def decode(raw):
    def unique(entries):
        data = dict(entries)
        if len(entries) != len(data):
            raise ValueError('Duplicate JSON field')
        return data
    if len(raw) > 8192:
        raise ValueError('File too large')
    data = json.loads(raw, object_pairs_hook=unique)
    canonical(data)
    return data

def validate(job):
    if type(job) is not dict or set(job) != {'model','mesh','shear_permille'} or job['model'] != MODEL:
        raise ValueError('Wrong input schema')
    n, p = job['mesh'], job['shear_permille']
    if type(n) is not int or not 4 <= n <= 320 or type(p) is not int or not 0 <= p <= 1000:
        raise ValueError('Use mesh 4..320 and transverse stiffness in 0..1000 permille')
    return f'fcc{n:03d}t{p:04d}'

def spectrum(a,b,c,d,e,f,t):
    # Six unoriented bonds. Each term 4 sin²(pi q·s) includes the opposite neighbor.
    u = (1-t)*0.5
    iso = t*(a+b+c+d+e+f)
    x = iso+u*(b+c+d+e)
    y = iso+u*(a+c+d+f)
    z = iso+u*(a+b+e+f)
    xy, xz, yz = u*(c-d), u*(b-e), u*(a-f)
    # Trigonometric roots of the symmetric 3 by 3 characteristic polynomial.
    center = (x+y+z)/3
    x -= center
    y -= center
    z -= center
    scale = math.sqrt((x*x+y*y+z*z+2*(xy*xy+yz*yz+xz*xz))/6)
    if scale <= 1e-14*center:
        return center,center,center
    cos3 = (x*y*z+2*xy*yz*xz-x*yz*yz-y*xz*xz-z*xy*xy)/(2*scale**3)
    angle = math.acos(min(1.,max(-1.,cos3)))/3
    hi = center+2*scale*math.cos(angle)
    lo = center+2*scale*math.cos(angle+2*math.pi/3)
    if lo < -1e-10:
        raise ArithmeticError('Unexpected unstable mode')
    return max(0.,lo), 3*center-hi-lo, hi

def thermal(x):
    if x < 1e-5:
        return 1-x*x/12+x**4/240
    return (x/(2*math.sinh(x/2)))**2

def calculate(job):
    identity = validate(job)
    n, ratio = job['mesh'], job['shear_permille']/1000
    base = [4*math.sin(math.pi*(i+.5)/n)**2 for i in range(n)]
    difference = [4*math.sin(math.pi*i/n)**2 for i in range(n)]
    temperatures = TEMPERATURES
    sums = []
    # One slab at a time, accumulated in a fixed order with small memory cost.
    for i,a in enumerate(base):
        heat = [0.]*len(temperatures)
        trace = moment = zpe = 0.
        for j,b in enumerate(base):
            d = difference[i-j]
            for k,c in enumerate(base):
                for lam in spectrum(a,b,c,d,difference[i-k],difference[j-k],ratio):
                    trace += lam
                    moment += lam*lam
                    w = math.sqrt(lam)
                    zpe += .5*w
                    for u,temp in enumerate(temperatures):
                        heat[u] += thermal(w/temp)
        sums.append([trace,moment,zpe,*heat])
    averages = [round(math.fsum(column)/n**3,12) for column in zip(*sums)]
    body = dict(id=identity, input_sha256=digest(job), q_count=n**3,
                mean_trace=averages[0], mean_trace_square_matrix=averages[1],
                mean_zero_point=averages[2], temperature=list(temperatures),
                heat_capacity=averages[3:])
    return dict(values=body,values_sha256=digest(body))

def main():
    job = decode(Path('job.json').read_bytes())
    data = canonical(calculate(job))
    temp = Path('result.json.tmp')
    with temp.open('xb') as f:
        f.write(data)
    temp.replace('result.json')

if __name__=='__main__':
    main()

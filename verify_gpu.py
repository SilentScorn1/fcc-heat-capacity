"""Compare an 8^3 zero-shear CUDA check with the self-contained CPU pilot."""
from pathlib import Path
import math,hashlib,sys,json
import worker
def compare(data):
    cpu=worker.calculate(dict(model=worker.MODEL,mesh=8,shear_permille=0))['values']
    gold=[cpu['mean_trace'],cpu['mean_trace_square_matrix'],cpu['mean_zero_point'],*cpu['heat_capacity']]
    if len(data)!=9 or any(type(x) not in (float,int) or not math.isfinite(x) for x in data):
        raise ValueError('Expected nine finite values')
    diff=[abs(x-y) for x,y in zip(data,gold)]
    if max(diff)>1e-9:raise ValueError('CPU and GPU results disagree')
    return dict(passed=True,max_abs_error=max(diff),absolute_errors=diff)
if __name__=='__main__':
    if len(sys.argv)==2:
        lines=Path(sys.argv[1]).read_text().splitlines()
        if len(lines)!=2 or not lines[0].startswith('Device ') or not lines[1].startswith('FCC008 '):
            raise ValueError('Expect two output lines from pilot.cu')
        values=list(map(float,lines[1].split()[1:]))
    elif len(sys.argv)==1:
        obj=json.loads(Path('gpu.json').read_bytes())
        if hashlib.sha256(Path('pilot.cu').read_bytes()).hexdigest()!=obj['source_sha256']:
            raise ValueError('CUDA source changed')
        values=obj['values']
    else:raise ValueError('At most one output file')
    print(json.dumps(compare(values),indent=2))

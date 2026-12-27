"""Generate, run and verify offline FCC batches. No network operations."""
import argparse
import itertools
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile,ZipInfo
import worker
import verify


def generate(meshes,shears):
    if not 1<=len(meshes)*len(shears)<=4096:
        raise ValueError('Expected 1 to 4096 jobs')
    jobs={}
    for n,p in itertools.product(meshes,shears):
        job=dict(model=worker.MODEL,mesh=n,shear_permille=p)
        name=worker.validate(job)
        if name+"/job.json" in jobs:raise ValueError('Duplicate work unit')
        jobs[name+'/job.json']=job
    return jobs


def archive(path,items):
    with ZipFile(path,'x') as z:
        for name,data in sorted(items.items()):
            info=ZipInfo(name,(2026,1,1,0,0,0))
            info.create_system=3
            info.external_attr=0o100644<<16
            z.writestr(info,worker.canonical(data))
    return path


def read_batch(path,output=False):
    result={};ids=set()
    if path.stat().st_size>50_000_000:raise ValueError('Batch too large')
    regex=r'batch_(\d+)__job_(fcc\d{3}t\d{4})__file_result.json' if output else r'(fcc\d{3}t\d{4})/job.json'
    with ZipFile(path) as z:
        if not 1<=len(z.infolist())<=4096:raise ValueError('Unexpected batch size')
        for member in z.infolist():
            match=re.fullmatch(regex.replace('.json',r'\.json'),member.filename)
            if not match or member.file_size>8192 or member.flag_bits&1:
                raise ValueError('Unexpected archive member')
            name=match.groups()[-1]
            if output:ids.add(match.group(1))
            if name in result or len(ids)>1:raise ValueError('Mixed batches or duplicate job')
            row=worker.decode(z.read(member))
            if not output and worker.validate(row)!=name:raise ValueError('Wrong directory name')
            result[name]=row
    return result


def execute(jobs):
    program=Path(__file__).resolve().with_name('worker.py').read_bytes()
    out={}
    for name,job in sorted(jobs.items()):
        with tempfile.TemporaryDirectory() as folder:
            cwd=Path(folder)
            (cwd/'worker.py').write_bytes(program)
            (cwd/'job.json').write_bytes(worker.canonical(job))
            subprocess.run([sys.executable,'-I','-B','worker.py'],check=True,timeout=3600,cwd=folder)
            reply=worker.decode((cwd/'result.json').read_bytes())
            verify.invariants(job,reply)
            out['batch_0__job_'+name+'__file_result.json']=reply
    return out


def compare(jobs,results,jacobi=False):
    if jobs.keys()!=results.keys():raise ValueError('Missing or extra results')
    rows=[];prev={}
    for key in sorted(jobs,key=lambda k:(jobs[k]['shear_permille'],jobs[k]['mesh'])):
        job=jobs[key];result=results[key]
        proof=verify.verify(job,result,jacobi)
        p=job['shear_permille']
        heat=result['values']['heat_capacity']
        low=heat[0]
        change=None if p not in prev else abs(low-prev[p])
        rows.append(dict(**proof,q_count=job['mesh']**3,heat_at_004=low,change_from_smaller_mesh=change))
        prev[p]=low
    return dict(status='verified',count=len(jobs),q_count=sum(row['q_count'] for row in rows),results=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    create=sub.add_parser('generate')
    create.add_argument('batch',type=Path)
    create.add_argument('--meshes',nargs='+',type=int,default=[8,12,16])
    create.add_argument('--shears',nargs='+',type=int,default=[0,100])
    for action in ('run','verify'):
        cmd=sub.add_parser(action)
        cmd.add_argument('batch',type=Path)
        cmd.add_argument('results',type=Path)
        cmd.add_argument('--max-points',type=int,default=50_000_000)
        if action=='verify':cmd.add_argument('--jacobi',action='store_true')
    args=parser.parse_args()
    if args.action=='generate':
        archive(args.batch,generate(args.meshes,args.shears))
    else:
        jobs=read_batch(args.batch)
        if sum(item['mesh']**3 for item in jobs.values())>args.max_points:raise ValueError('Local point budget exceeded')
        if args.action=='run':
            if args.results.exists():raise ValueError('Output archive already exists')
            archive(args.results,execute(jobs))
        else:
            receipt=compare(jobs,read_batch(args.results,True),args.jacobi)
            print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    main()

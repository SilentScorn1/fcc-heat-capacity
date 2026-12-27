"""Local reproducibility and bad-input tests. The six pilot jobs use no network."""
import unittest
import tempfile
import random
import copy
import math
from pathlib import Path

import worker
import verify
import campaign


class PublicFCCTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)
        self.input=dict(mesh=6,shear_permille=100,model=worker.MODEL)
        self.result=worker.calculate(self.input)

    def test_deterministic(self):
        a=worker.calculate(self.input)
        self.assertEqual(worker.canonical(a),worker.canonical(self.result))
        self.assertLess(verify.verify(self.input,a,jacobi=True)['jacobi_max_error'],1e-10)
    def test_exact_gamma(self):
        self.assertEqual(worker.spectrum(0,0,0,0,0,0,.1),(0,0,0))
        self.assertEqual(worker.thermal(0.),1)
    def test_isotropic(self):
        for n in (4,7):
            job=dict(self.input,shear_permille=1000,mesh=n)
            d=worker.calculate(job)
            self.assertLess(verify.verify(job,d,True)['jacobi_max_error'],1e-9)
            self.assertAlmostEqual(d['values']['mean_trace'],36)
            self.assertAlmostEqual(d['values']['mean_trace_square_matrix'],468)
    def test_independent_force_matrix(self):
        r=random.Random(742)
        for _ in range(64):
            a,b,c,t=[r.random() for _ in range(4)]
            w=[4*math.sin(math.pi*s)**2 for s in (a,b,c,a-b,a-c,b-c)]
            spec=sorted(worker.spectrum(*w,t))
            independent=sorted(x*x for x in verify.frequencies([a,b,c],t))
            for i,j in zip(spec,independent):
                self.assertAlmostEqual(i,j,9)
    def test_invalid_job(self):
        for changes in [dict(mesh=0),dict(mesh=True),dict(mesh=400),dict(shear_permille=-1),dict(model='bad'),dict(extra=0)]:
            with self.assertRaises(ValueError):worker.calculate(dict(self.input,**changes))
    def test_changed_result(self):
        x=copy.deepcopy(self.result)
        x['values']['mean_zero_point']+=.01
        with self.assertRaisesRegex(ValueError,'digest'):verify.verify(self.input,x)
        x['values_sha256']=worker.digest(x['values'])
        with self.assertRaisesRegex(ValueError,'deterministic replay'):verify.verify(self.input,x)
    def test_bad_moment(self):
        x=copy.deepcopy(self.result)
        x['values']['mean_trace']+=1
        x['values_sha256']=worker.digest(x['values'])
        with self.assertRaisesRegex(ValueError,'first moment'):verify.verify(self.input,x)
    def test_wrong_input(self):
        with self.assertRaisesRegex(ValueError,'wrong work unit'):
            verify.verify(dict(self.input,shear_permille=200),self.result)
    def test_json_guards(self):
        for raw in (b'{"mesh":8,"mesh":12}',b'{"mesh":NaN}',b'"'+b'a'*9000+b'"'):
            with self.assertRaises(ValueError):worker.decode(raw)
    def test_deterministic_batch(self):
        a=campaign.generate([5,7],[0,100])
        p=campaign.archive(self.base/'A.zip',a)
        q=campaign.archive(self.base/'B.zip',a)
        self.assertEqual(p.read_bytes(),q.read_bytes())
        with self.assertRaises(FileExistsError):campaign.archive(p,a)
    def test_batch_validation(self):
        a=campaign.generate([4,5],[0])
        jobs=campaign.read_batch(campaign.archive(self.base/'in.zip',a))
        outs=campaign.execute(jobs)
        results=campaign.read_batch(campaign.archive(self.base/'out.zip',outs),True)
        self.assertEqual(campaign.compare(jobs,results,True)['count'],2)
        results.pop(next(iter(results)))
        with self.assertRaisesRegex(ValueError,'Missing or extra'):campaign.compare(jobs,results)
    def test_invalid_batch(self):
        with self.assertRaises(ValueError):campaign.generate([5,5],[0])
        with self.assertRaises(ValueError):campaign.generate([5],[])
        for j,name in enumerate(['../job.json','fcc008t0000/job.json','fcc006t0100/extra.txt']):
            with self.assertRaises(ValueError):
                campaign.read_batch(campaign.archive(self.base/(str(j)+'.zip'),{name:self.input}))
    def test_private_payload_rejected(self):
        with self.assertRaises(ValueError):
            worker.calculate(dict(self.input,extra_metadata=dict(label='sample')))
    def test_included_pilot(self):
        root=Path(__file__).resolve().parent
        jobs=campaign.read_batch(root/'pilot.zip')
        results=campaign.read_batch(root/'results.zip',True)
        receipt=campaign.compare(jobs,results,jacobi=True)
        self.assertEqual(receipt['q_count'],12672)
        self.assertEqual(receipt['count'],6)
        self.assertTrue(all(r['jacobi_max_error']<1e-9 for r in receipt['results']))

    def test_scale_reference_record(self):
        pilot=Path(__file__).resolve().parent/'scale-proof'
        job=worker.decode((pilot/'job.json').read_bytes())
        result=worker.decode((pilot/'result.json').read_bytes())
        reference=worker.decode((pilot/'reference.json').read_bytes())
        d=verify.invariants(job,result)
        self.assertEqual(d['input_sha256'],reference['input_sha256'])
        self.assertEqual(d['q_count'],256**3)
        self.assertAlmostEqual(d['mean_zero_point'],reference['mean_zero_point'],9)
        for x,y in zip(d['heat_capacity'],reference['heat_capacity'],strict=True):
            self.assertAlmostEqual(x,y,9)

if __name__=='__main__':
    unittest.main()

import importlib.util
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

v13=load('v13',ROOT/'scripts'/'Profile-CudaV13.py')
fixtures=load('fixtures',ROOT/'tests'/'Test-CudaHardwareCounters.py')
v10=v13.v10

class ComparisonTests(unittest.TestCase):
    def test_schedule(self):
        p=v13.plan()
        self.assertEqual(len(p['schedule']),24)
        self.assertEqual(p,v13.plan())
        for target in v10.TARGETS:
            for run in range(1,4):
                entries=[r for r in p['schedule'] if r['target']==target and r['run']==run]
                self.assertEqual({r['runtime'] for r in entries},set(v13.RUNTIMES))
                self.assertNotEqual(entries[0]['binary_symbol_sha256'],entries[1]['binary_symbol_sha256'])
        self.assertEqual(len(v13.plan('gate3',1)['schedule']),2)
        for targets,runs,skip in [('gate3,gate3',1,0),('bad',1,0),('all',4,0),('all',1,33)]:
            with self.assertRaises(ValueError): v13.plan(targets,runs,skip)
        self.assertFalse(p['production_changes']); self.assertFalse(p['deploy'])
        self.assertEqual(p['flags']['--spec-draft-p-min'],'0.25')
    def launch(self,runtime,bpr=40,rows=17408):
        tile=4 if runtime=='reference' else 2
        cta=v13.rows_per_cta(bpr,3,tile)
        return dict(gridX=(rows+cta-1)//cta,gridY=1,gridZ=1,blockX=128,blockY=1,blockZ=1,
                    dynamicSharedMemory=3*cta*(bpr+1)*4*2,staticSharedMemory=0,registersPerThread=168)
    def test_geometry(self):
        for runtime in v13.RUNTIMES:
            for bpr in (4,40,136,512):
                shape=v13.possible_shapes(self.launch(runtime,bpr), 'gate3',runtime)
                self.assertTrue(any(s['blocks_per_row']==bpr and s['min_rows']<=17408<=s['max_rows'] for s in shape))
        self.assertEqual(v13.possible_shapes(dict(self.launch('reference'),blockX=64),'gate3','reference'),[])
        self.assertEqual(v13.possible_shapes(dict(self.launch('reference'),dynamicSharedMemory=1),'gate3','reference'),[])
    def row(self,runtime,bpr=40,rows=17408,value=42,unit='sector'):
        return dict(target='gate3',run=1,runtime=runtime,possible_shapes=v13.possible_shapes(self.launch(runtime,bpr,rows),'gate3',runtime),
                    metrics={m:dict(value=value,unit=unit) for m in v10.REQUIRED})
    def test_compare(self):
        a,c=self.row('reference'),self.row('rows2',value=21)
        p=v13.compare(a,c)
        self.assertTrue(p['compatible_geometry']); self.assertFalse(p['proven_same_tensor'])
        self.assertEqual(p['observations'][v10.LOCAL_LOAD]['descriptive_percent'],-50)
        self.assertFalse(v13.compare(a,self.row('rows2',rows=5120))['compatible_geometry'])
        self.assertIsNone(v13.compare(a,self.row('rows2',rows=5120))['observations'][v10.LOCAL_LOAD]['descriptive_percent'])
        self.assertIsNone(v13.compare(self.row('reference',value=0),c)['observations'][v10.LOCAL_LOAD]['descriptive_percent'])
        self.assertIsNone(v13.compare(a,self.row('rows2',unit='byte'))['observations'][v10.LOCAL_LOAD]['descriptive_percent'])
    def test_candidate_symbol_and_parser(self):
        s=v13.symbol('gate3','rows2')
        self.assertIn('ILi3ELi2ELb1ELb1',s)
        raw=fixtures.raw(change={'Kernel Name':s})
        result=v10.parse_raw(raw,'gate3',v10.REQUIRED,None,s)
        self.assertEqual(result['binary_symbol_sha256'],v13.v9.symbol_hash(s))
        with self.assertRaises(ValueError): v10.parse_raw(raw,'gate3',v10.REQUIRED,[fixtures.SHAPE])
        with self.assertRaises(ValueError): v10.parse_raw(fixtures.raw(),'gate3',v10.REQUIRED,None)
        with self.assertRaises(ValueError): v10.parse_raw(fixtures.raw(change={'Kernel Name':s,'launch__grid_dim_x':'0'}),'gate3',v10.REQUIRED,None,s)

if __name__=='__main__': unittest.main()

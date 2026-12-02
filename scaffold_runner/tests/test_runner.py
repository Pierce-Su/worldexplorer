import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from scaffold import core
from scaffold.layout import stage_root, method_root


def document():
    return {'schema_version': core.SCHEMA, 'target': {'commit': core.PIN},
            'direction_order': list(core.DIRECTIONS), 'source': {'metadata_sha256': 'a'*64},
            'scenes': [{'source_index': n, 'variant': 'photorealistic', 'original_path': str(n),
                        'original_caption': 'caption', 'source_caption_key': f'samples[index={n}].photorealistic.prompt',
                        'prompts': {d: f'{n} {d}' for d in core.DIRECTIONS}} for n in (0,501)]}


class FixtureBackend:
    identity = {'backend': 'CPU-test-only', 'model': 'Pillow RGB fixtures'}
    def __init__(self):
        self.loads=[]; self.calls=[]
    def load(self, stage): self.loads.append(stage)
    def close(self): pass
    def four(self, spec, folder):
        self.calls.append(('four',spec['source_index']))
        for i in (0,2,4,6): Image.new('RGB',(576,576),(i*30,20,40)).save(folder/f'{i:03}.png')
        return {'prompts': spec['effective_prompts'], 'seed':spec['four_seed']}
    def inpaint(self, spec, folder):
        self.calls.append(('inpaint',spec['source_index']))
        records=[]
        for j in (1,3,5,7):
            for k in range(1):
                Image.new('RGB',(576,576),(j*30,k,0)).save(folder/f'{j:03}_candidate_{k:03}.png')
            records.append({'position':j,'selected':0,'candidate_count':1})
        return records


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.source=self.root/'source.json'; self.source.write_text(json.dumps(document()))
        self.output=self.root/'out'; self.backend=FixtureBackend()
    def tearDown(self): self.tmp.cleanup()
    def plan(self, ids=None, seed=0): return core.plan(self.source,ids,seed)
    def run_stage(self,stage='all',resume=False,plan=None):
        core.run(plan or self.plan(),self.output,stage,resume,self.backend)
    def test_mapping_suffix_and_plan_no_side_effects(self):
        p=self.plan([0,501]); self.assertFalse(self.output.exists())
        self.assertEqual([s['source_index'] for s in p['scenes']],[0,501])
        self.assertEqual(p['scenes'][0]['effective_prompts'],[f'0 {d}{core.SUFFIX}' for d in core.DIRECTIONS])
        self.assertEqual(p['parameters']['inpaint']['candidate_count'],1)
    def test_two_calls_resume_and_load_counts(self):
        self.run_stage('four'); self.assertEqual(self.backend.loads,['four'])
        before={p:core.sha(p) for p in self.output.glob('WorldExplorer/photorealistic/index_*/stage_1_scaffold/four/*.png')}
        other=FixtureBackend(); core.run(self.plan(),self.output,'inpaint',True,other)
        self.assertEqual(other.loads,['inpaint']); self.assertTrue(all(core.sha(p)==h for p,h in before.items()))
        self.assertEqual([c[0] for c in other.calls],['inpaint','inpaint'])
        self.assertEqual(len(list(self.output.glob('WorldExplorer/photorealistic/index_*/stage_1_scaffold/final/*.png'))),16)
        core.verify(self.plan(),self.output,True)
        for scene in method_root(self.output).glob('index_*/stage_1_scaffold'):
            for j in (1,3,5,7): self.assertEqual(core.sha(scene/'final'/f'{j:03}.png'),core.sha(scene/'inpaint'/f'{j:03}_candidate_000.png'))
    def test_all_resume_is_noop(self):
        self.run_stage(); self.assertEqual(self.backend.loads,['four','inpaint'])
        self.run_stage(resume=True); self.assertEqual(len(self.backend.calls),4)
    def completed_scene(self):
        plan=self.plan([0])
        self.run_stage(plan=plan)
        return plan,stage_root(self.output,0,'scaffold')

    def assert_final_rejected_without_writes(self, plan, scene):
        before={str(p.relative_to(scene)):core.sha(p) for p in scene.rglob('*')
                if p.is_file() and not p.is_symlink()}
        for require_final in (False,True):
            with self.subTest(require_final=require_final),self.assertRaises(ValueError):
                core.verify(plan,self.output,require_final)
        for stage in ('all','inpaint'):
            backend=FixtureBackend()
            with self.subTest(stage=stage),self.assertRaises(ValueError):
                core.run(plan,self.output,stage,True,backend)
            self.assertEqual(backend.loads,[])
            self.assertEqual(backend.calls,[])
        after={str(p.relative_to(scene)):core.sha(p) for p in scene.rglob('*')
               if p.is_file() and not p.is_symlink()}
        self.assertEqual(before,after)

    def test_whole_final_directory_missing_is_rejected(self):
        plan,scene=self.completed_scene()
        shutil.rmtree(scene/'final')
        self.assert_final_rejected_without_writes(plan,scene)
        self.assertFalse((scene/'final').exists())
        for flags in ([],['--require-final']):
            result=subprocess.run([sys.executable,'-m','scaffold','verify',
                                   '--input',str(self.source),'--scene','0',
                                   '--output',str(self.output),*flags],
                                  cwd=core.ROOT,text=True,capture_output=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('final directory missing',result.stderr)

    def test_final_directory_symlink_is_rejected(self):
        plan,scene=self.completed_scene()
        (scene/'final').rename(self.root/'saved-final')
        (scene/'final').symlink_to(self.root/'saved-final',target_is_directory=True)
        self.assert_final_rejected_without_writes(plan,scene)
        self.assertTrue((scene/'final').is_symlink())

    def test_final_dangling_symlink_is_rejected(self):
        plan,scene=self.completed_scene()
        shutil.rmtree(scene/'final')
        (scene/'final').symlink_to(self.root/'absent-final',target_is_directory=True)
        self.assert_final_rejected_without_writes(plan,scene)
        self.assertTrue((scene/'final').is_symlink())
        self.assertFalse((scene/'final').exists())

    def test_final_regular_file_is_rejected(self):
        plan,scene=self.completed_scene()
        shutil.rmtree(scene/'final')
        (scene/'final').write_text('preserve this evidence')
        self.assert_final_rejected_without_writes(plan,scene)

    def test_unrecorded_dangling_final_is_rejected(self):
        plan=self.plan([0]); self.run_stage('four',plan=plan)
        scene=stage_root(self.output,0,'scaffold')
        (scene/'final').symlink_to(self.root/'absent-final',target_is_directory=True)
        self.assert_final_rejected_without_writes(plan,scene)

    def test_intact_final_verify_and_resume_are_read_only(self):
        plan,scene=self.completed_scene()
        before={str(p.relative_to(scene)):core.sha(p) for p in scene.rglob('*') if p.is_file()}
        for require_final in (False,True):
            self.assertTrue(core.verify(plan,self.output,require_final)[0]['final'])
        for stage in ('all','inpaint'):
            backend=FixtureBackend()
            core.run(plan,self.output,stage,True,backend)
            self.assertEqual(backend.loads,[])
            self.assertEqual(backend.calls,[])
        self.assertEqual(before,{str(p.relative_to(scene)):core.sha(p) for p in scene.rglob('*') if p.is_file()})

    def test_no_overwrite(self):
        self.run_stage('four')
        with self.assertRaises(ValueError): self.run_stage('four')
    def test_mismatched_identity_source_seed_params(self):
        self.run_stage('four')
        for field in ('source_sha256','code_identity','parameters'):
            p=copy.deepcopy(self.plan()); p[field]='changed'
            with self.assertRaises(ValueError): self.run_stage('inpaint',True,p)
        with self.assertRaises(ValueError): self.run_stage('inpaint',True,self.plan(seed=1))
        self.backend.identity={'backend':'different'}
        with self.assertRaises(ValueError): self.run_stage('inpaint',True)
    def test_missing_corrupt_and_hash_mismatch(self):
        self.run_stage('four'); image=stage_root(self.output,0,'scaffold')/'four/000.png'; data=image.read_bytes()
        image.unlink()
        with self.assertRaises(ValueError): self.run_stage('inpaint',True)
        image.write_bytes(b'bad')
        with self.assertRaises(ValueError): self.run_stage('inpaint',True)
        Image.new('RGB',(8,8),'blue').save(image)
        with self.assertRaises(ValueError): self.run_stage('inpaint',True)
        image.write_bytes(data); self.run_stage('inpaint',True)
    def test_fail_closed(self):
        for mutation in ('key','empty','duplicate','schema','suffix','variant','direction','index'):
            doc=document()
            if mutation=='key': del doc['scenes'][0]['prompts']['north']
            if mutation=='empty': doc['scenes'][0]['prompts']['north']=' '
            if mutation=='duplicate': doc['scenes'].append(doc['scenes'][0])
            if mutation=='schema': doc['schema_version']='wrong'
            if mutation=='suffix': doc['scenes'][0]['prompts']['north']+=core.SUFFIX
            if mutation=='variant': doc['scenes'][0]['variant']='stylized'
            if mutation=='direction': doc['direction_order'].reverse()
            if mutation=='index': doc['scenes'][0]['source_index']=True
            self.source.write_text(json.dumps(doc))
            with self.subTest(mutation=mutation),self.assertRaises(ValueError): self.plan()
        self.source.write_text(json.dumps(document()))
        with self.assertRaises(ValueError): self.plan([99])
        with self.assertRaises(ValueError): self.plan([0,0])
    def test_partial_stage_never_overwritten(self):
        self.run_stage('four'); scene=stage_root(self.output,0,'scaffold'); (scene/'inpaint').mkdir()
        (scene/'inpaint'/'partial').write_text('evidence')
        with self.assertRaises(ValueError): self.run_stage('inpaint',True)
        self.assertEqual((scene/'inpaint'/'partial').read_text(),'evidence')

if __name__=='__main__': unittest.main()

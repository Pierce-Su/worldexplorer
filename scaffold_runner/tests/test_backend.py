import ast
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from PIL import Image
from scaffold import core
from scaffold.backend import UpstreamBackend, default_contract

ROOT=Path(__file__).resolve().parents[1]

class State:
    def __init__(self,n): self.n=n
    def tolist(self): return list(self.n.to_bytes(8,'little'))
class Generator:
    def __init__(self,device): self.device=device; self.n=0
    def manual_seed(self,seed): self.seed=seed; return self
    def initial_seed(self): return self.seed
    def get_state(self): return State(self.n)
class Pipe:
    def __init__(self): self.calls=[]
    def __call__(self,*args,**kwargs):
        self.calls.append((args,kwargs.copy())); kwargs['generator'].n+=1
        return types.SimpleNamespace(images=[Image.new('RGB',(8,8),(1,2,3))])

class BackendContractTests(unittest.TestCase):
    def backend(self,stage):
        # Test-only injection, not exposed in production CLI.
        b=object.__new__(UpstreamBackend); b.stage=stage; b.pipe=Pipe(); b.depth=object()
        b.torch=types.SimpleNamespace(Generator=Generator); b.defaults={'test':'not real model'}
        return b
    def test_real_four_method_mapping_seed_and_suffix(self):
        b=self.backend('four')
        with tempfile.TemporaryDirectory() as tmp:
            spec={'effective_prompts':[d+core.SUFFIX for d in core.DIRECTIONS],'four_seed':125}
            details=b.four(spec,Path(tmp)); self.assertEqual(len(b.pipe.calls),4)
            for i,(args,kw) in enumerate(b.pipe.calls):
                self.assertEqual(args,(spec['effective_prompts'][i],))
                self.assertEqual(kw['num_inference_steps'],100)
                self.assertEqual(kw['generator'].initial_seed(),125)
                with Image.open(Path(tmp)/f'{i*2:03}.png') as image:
                    self.assertEqual(image.size,(8,8))
            self.assertEqual(details['records'][0]['actual_seed'],125)
    def test_real_inpaint_method_official_fast_four_calls_seed0_guidance7(self):
        b=self.backend('inpaint')
        def project(folder,depth):
            self.assertIs(depth,b.depth)
            for j in (1,3,5,7): yield j,Image.new('RGB',(8,8)),Image.new('L',(8,8))
        module=types.ModuleType('vendor.projection'); module.project=project
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,{'vendor.projection':module}):
            root=Path(tmp); (root/'four').mkdir(); (root/'inpaint').mkdir()
            for i in (0,2,4,6): Image.new('RGB',(8,8)).save(root/'four'/f'{i:03}.png')
            details=b.inpaint({},root/'inpaint')
            self.assertEqual(len(b.pipe.calls),4)
            self.assertEqual(len(list((root/'inpaint').glob('*candidate*'))),4)
            records=details['records']; self.assertEqual(sum(r['selected'] for r in records),4)
            self.assertEqual([r['candidate_index'] for r in records],[0]*4)
            self.assertEqual(len({r['generator_state_sha256_before'] for r in records}),1)
            self.assertEqual(len({id(c[1]['generator']) for c in b.pipe.calls}),4)
            self.assertEqual([c[1]['guidance_scale'] for c in b.pipe.calls],[7.0]*4)
            for _,kw in b.pipe.calls:
                self.assertEqual(kw['prompt'],'blend'); self.assertEqual(kw['negative_prompt'],core.NEGATIVE)
                self.assertEqual(kw['generator'].device,'cuda'); self.assertEqual(kw['generator'].initial_seed(),0)
                self.assertEqual(kw['height'],576); self.assertEqual(kw['width'],576)
                self.assertEqual(kw['image'].mode,'RGB'); self.assertEqual(kw['mask_image'].mode,'L')
                self.assertNotIn('num_inference_steps',kw) # preserves verified upstream default
    def test_default_drift_fails(self):
        class Bad:
            def __call__(self,num_inference_steps=30): pass
        with self.assertRaises(ValueError): default_contract(Bad(),{'num_inference_steps':50})
    def test_exact_geometry_extraction_and_license_hashes(self):
        v=ROOT/'vendor'; original=(v/'original/model/scaffold_generation.py').read_text().splitlines(True)
        exact=''.join(original[130:193]).replace('outdir=output_folder)','outdir=output_folder, depth_model=depth_model)')
        self.assertIn(exact,(v/'projection.py').read_text())
        source=json.loads((v/'SOURCE.json').read_text()); self.assertEqual(source['commit'],core.PIN)
        for name,h in source['files_sha256'].items(): self.assertEqual(core.sha(v/'original'/name),h)
    def test_scaffold_import_boundary(self):
        for file in [*ROOT.glob('scaffold/*.py'),ROOT/'vendor/projection.py']:
            tree=ast.parse(file.read_text())
            for node in ast.walk(tree):
                if isinstance(node,ast.ImportFrom):
                    module=node.module or ''
                    self.assertFalse(any(s in module for s in ('scaffold_generation','scene_expansion','run_vggt','worldexplorer','torchmetrics','sample_images')))
    def test_help_no_heavy_imports(self):
        result=subprocess.run([sys.executable,'-m','scaffold','--help'],cwd=ROOT,text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr); self.assertIn('eight scaffold',result.stdout)

if __name__=='__main__': unittest.main()

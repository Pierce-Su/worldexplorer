import contextlib
import importlib.abc
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from PIL import Image
from scaffold import core
from scaffold.layout import stage_root
from scaffold.__main__ import main
from scaffold.backend import UpstreamBackend
from test_runner import document, FixtureBackend
from test_backend import Generator

class ExtraTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.source=self.root/'source.json'; self.source.write_text(json.dumps(document()))
    def tearDown(self): self.tmp.cleanup()
    def test_plan_blocks_all_model_imports_no_weight_or_output_access(self):
        class NoModels(importlib.abc.MetaPathFinder):
            def find_spec(self,fullname,*args):
                if fullname.split('.')[0] in ('torch','diffusers','numpy','open3d','pytorch3d','transformers','vendor'):
                    raise AssertionError('heavy import: '+fullname)
        out=self.root/'must-not-exist'
        with patch.object(sys,'meta_path',[NoModels(),*sys.meta_path]),contextlib.redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(main(['plan','--input',str(self.source),'--output',str(out),'--flux','/absent']),0)
        self.assertEqual(json.loads(stream.getvalue())['scene_count'],2); self.assertFalse(out.exists())
    def test_all_equals_separate_calls(self):
        p=core.plan(self.source)
        core.run(p,self.root/'a','all',False,FixtureBackend())
        core.run(p,self.root/'b','four',False,FixtureBackend())
        core.run(p,self.root/'b','inpaint',True,FixtureBackend())
        for i in (0,501):
            self.assertEqual(core.assets(stage_root(self.root/'a',i,'scaffold')/'final'),core.assets(stage_root(self.root/'b',i,'scaffold')/'final'))
    def test_python_hash_seed_independent(self):
        outputs=[]
        for h in ('1','200'):
            p=subprocess.run([sys.executable,'-m','scaffold','plan','--input',str(self.source)],
                             env=dict(os.environ,PYTHONHASHSEED=h),capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr); outputs.append(p.stdout)
        self.assertEqual(outputs[0],outputs[1])
    def test_malformed_top_level_and_duplicate_keys(self):
        for data in ('[]','{"schema_version":"worldexplorer-caption-sidecar/v1","target": []}',
                     '{"schema_version":"x","schema_version":"y"}'):
            self.source.write_text(data)
            with self.assertRaises(ValueError): core.plan(self.source)
    def test_symlink_and_final_corruption(self):
        p=core.plan(self.source); out=self.root/'out'
        core.run(p,out,'all',False,FixtureBackend())
        image=stage_root(out,0,'scaffold')/'final/001.png'; image.write_bytes(b'corrupt')
        with self.assertRaises(ValueError): core.verify(p,out,True)
        out2=self.root/'symlink'; out2.symlink_to(out,target_is_directory=True)
        with self.assertRaises(ValueError): core.run(p,out2,'four',True,FixtureBackend())
    def test_real_backend_stage_major_loads_one_depth_not_per_image(self):
        loads=[]
        class Model:
            def __init__(self,**kw): loads.append('depth')
            def load_state_dict(self,state): pass
            def to(self,device): return self
            def eval(self): return self
        class Pipeline:
            def __call__(self,prompt,output_type='pil',num_inference_steps=50,generator=None,height=576,width=576,
                         guidance_scale=3.5,max_sequence_length=512,num_images_per_prompt=1,strength=1.0,eta=0.0,**kw):
                generator.n+=1
                return types.SimpleNamespace(images=[Image.new('RGB',(576,576),(1,2,3))])
            def enable_model_cpu_offload(self): pass
            def enable_attention_slicing(self,**kw): pass
        class Flux:
            @staticmethod
            def from_pretrained(path,**kw):
                self.assertTrue(kw['local_files_only']); loads.append('flux'); return Pipeline()
        class SD:
            @staticmethod
            def from_pretrained(path,**kw):
                self.assertTrue(kw['local_files_only']); loads.append('sd2'); return Pipeline()
        torch=types.ModuleType('torch'); torch.Generator=Generator; torch.bfloat16='bf16'; torch.float16='fp16'
        torch.load=lambda *a,**kw: {}; torch.version=types.SimpleNamespace(cuda='test-only')
        torch.cuda=types.SimpleNamespace(is_available=lambda:True,get_device_name=lambda:'fixture, not CUDA',empty_cache=lambda:None)
        diffusers=types.ModuleType('diffusers'); diffusers.FluxPipeline=Flux; diffusers.StableDiffusionInpaintPipeline=SD
        depth=types.ModuleType('vendor.model.Depth_Anything_V2.metric_depth.depth_anything_v2.dpt'); depth.DepthAnythingV2=Model
        projection=types.ModuleType('vendor.projection')
        projection.project=lambda folder,depth: ((j,Image.new('RGB',(8,8)),Image.new('L',(8,8))) for j in (1,3,5,7))
        b=object.__new__(UpstreamBackend); b.identity={'backend':'real methods with CPU test doubles ONLY'}
        b.flux_path='unused'; b.inpaint_path='unused'; b.depth_path='unused'; b.pipe=None; b.depth=None
        modules={'torch':torch,'diffusers':diffusers,depth.__name__:depth,'vendor.projection':projection}
        with patch.dict(sys.modules,modules): core.run(core.plan(self.source),self.root/'out','all',False,b)
        self.assertEqual(loads,['flux','sd2','depth'])
        core.verify(core.plan(self.source),self.root/'out',True)

if __name__=='__main__': unittest.main()

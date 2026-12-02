import copy
import contextlib
import importlib.abc
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from scaffold import core, pipeline
from scaffold.layout import STAGES, stage_root, receipt_path, scene_root
from scaffold.downstream import DownstreamBackend
from scaffold.__main__ import main
from test_runner import document, FixtureBackend

class ExecutableBackend:
    identity={'backend':'CPU TEST EXECUTABLE ONLY','model':'none'}
    def __init__(self, fail=None): self.loads=[]; self.calls=[]; self.fail=fail
    def load(self,stage): self.loads.append(stage)
    def close(self): pass
    def execute(self,stage,scene,target,previous):
        self.calls.append((stage,scene['source_index']))
        if stage!='expansion':
            whole=stage=='export'
            # Production copy/rebase logic exercised with real PNG and transforms.
            DownstreamBackend._copy_previous(self,previous,target/'payload',whole=whole)
        result=subprocess.run([sys.executable,str(Path(__file__).with_name('fixture_executable.py')),
                               'fail' if self.fail==stage else stage,str(target)],capture_output=True,text=True)
        (target/'subprocess.log').write_text(result.stdout+result.stderr)
        result.check_returncode()
        return {'test_only':True,'payload_origin':str(target/'payload')}
    _relocate=staticmethod(DownstreamBackend._relocate)

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.source=self.root/'source.json'; self.source.write_text(json.dumps(document()))
        self.config=pipeline.configuration(overrides={'input':str(self.source),'output_root':str(self.root/'out')})
        self.plan=pipeline.make_plan(self.config)
    def tearDown(self): self.tmp.cleanup()
    def run_full(self,selected=STAGES,resume=False,backend=None,config=None):
        config=config or self.config
        b=backend or ExecutableBackend()
        pipeline.run(pipeline.make_plan(config),config,selected,resume,FixtureBackend(),b)
        return b
    def test_full_real_png_and_injected_executables_stage_major_and_noop(self):
        b=self.run_full(); self.assertEqual(b.loads,list(STAGES[1:]))
        self.assertEqual(b.calls,[(s,n) for s in STAGES[1:] for n in (0,501)])
        for scene in self.plan['scenes']: pipeline.verify_stage(self.plan,self.config,scene,'export')
        before=core.assets(Path(self.config['output_root']))
        other=self.run_full(resume=True); self.assertEqual(other.loads,[]); self.assertEqual(other.calls,[])
        self.assertEqual(before,core.assets(Path(self.config['output_root'])))
    def test_full_and_separate_stage_lineage(self):
        self.run_full(); other=copy.deepcopy(self.config); other['output_root']=str(self.root/'split')
        for stage in STAGES: self.run_full([stage],config=other,resume=stage!='scaffold')
        for scene in self.plan['scenes']:
            n=scene['source_index']
            for stage in STAGES[1:]:
                a=pipeline.verify_stage(self.plan,self.config,scene,stage)
                b=pipeline.verify_stage(pipeline.make_plan(other),other,scene,stage)
                for field in ('scene','backend','base_seed','parameters','downstream_config','code_identity','source_sha256'):
                    self.assertEqual(a['binding'][field],b['binding'][field])
                prior=STAGES[STAGES.index(stage)-1]
                for cfg,receipt in ((self.config,a),(other,b)):
                    self.assertEqual(receipt['binding']['previous_receipt'],core.digest(pipeline.verify_stage(pipeline.make_plan(cfg),cfg,scene,prior)))
            self.assertEqual(core.sha(stage_root(self.config['output_root'],n,'export')/'payload/exports/splat.ply'),core.sha(stage_root(other['output_root'],n,'export')/'payload/exports/splat.ply'))
    def test_failure_stops_before_next_stage_and_preserves_evidence(self):
        b=ExecutableBackend('dataset')
        with self.assertRaises(subprocess.CalledProcessError): self.run_full(backend=b)
        self.assertEqual(b.loads,['expansion','dataset'])
        self.assertFalse(receipt_path(self.config['output_root'],0,'dataset').exists())
        with self.assertRaises((ValueError,OSError)): self.run_full(resume=True)
    def test_missing_predecessor_rejected_before_load(self):
        b=ExecutableBackend()
        with self.assertRaises((ValueError,OSError)): self.run_full(['expansion'],backend=b)
        self.assertEqual(b.loads,[]); self.assertEqual(b.calls,[])
    def test_whole_stage_scene_and_scaffold_deletion_receipts_fail_closed(self):
        for kind in ('stage','scene','scaffold'):
            with self.subTest(kind=kind):
                cfg=copy.deepcopy(self.config); cfg['output_root']=str(self.root/kind)
                self.run_full(config=cfg)
                victim={'stage':stage_root(cfg['output_root'],0,'vggt'),'scene':scene_root(cfg['output_root'],0),
                        'scaffold':stage_root(cfg['output_root'],0,'scaffold')}[kind]
                shutil.rmtree(victim)
                with self.assertRaises((ValueError,OSError)): self.run_full(config=cfg,resume=True)
                self.assertFalse(victim.exists())
    def test_wrong_seed_source_code_model_and_effective_config_refuse_resume(self):
        self.run_full()
        for mutation in ('seed','source','code','model','config'):
            cfg=copy.deepcopy(self.config); p=pipeline.make_plan(cfg); b=ExecutableBackend()
            if mutation=='seed': cfg['seed']=1; p=pipeline.make_plan(cfg)
            if mutation=='source': p['source_sha256']='b'*64
            if mutation=='code': p['code_identity']='b'*64
            if mutation=='model': b.identity={'backend':'changed model'}
            if mutation=='config': cfg['downstream']['translation_scaling']=10
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                pipeline.run(p,cfg,['expansion'],True,downstream_backend=b)
            self.assertEqual(b.loads,[])
    def test_corrupt_frame_and_non_gaussian_output_rejected(self):
        self.run_full()
        p=stage_root(self.config['output_root'],0,'export')/'payload/exports/splat.ply'
        p.write_text('ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n0\n')
        with self.assertRaises(ValueError): pipeline.gaussian(p)
        with self.assertRaises(ValueError): pipeline.verify_stage(self.plan,self.config,self.plan['scenes'][0],'export')
    def test_legacy_layout_and_schema_never_migrated(self):
        out=Path(self.config['output_root']); legacy=out/'scene_000000_photorealistic'; legacy.mkdir(parents=True)
        (legacy/'manifest.json').write_text('{"schema":"manual88"}')
        before=core.assets(legacy)
        with self.assertRaises(ValueError): self.run_full(['scaffold'],resume=True)
        self.assertEqual(before,core.assets(legacy))
    def test_plan_validate_config_and_explicit_full_selection_no_side_effects(self):
        self.assertEqual(pipeline.choose(),['scaffold']); self.assertEqual(pipeline.choose(full=True),list(STAGES))
        self.assertEqual(pipeline.choose(start='vggt',end='export'),['vggt','train','export'])
        self.assertEqual(self.plan['layout']['501'][0]['output'],str(stage_root(self.config['output_root'],501,'scaffold')))
        self.assertFalse(Path(self.config['output_root']).exists())
        for value in ({'unknown':1},{'schema':'old'},{'downstream':{'translation_scaling':False}},
                      {'downstream':{'trajectory_order':['unknown']}},{'downstream':{'weights':{'bogus':'/x'}}},
                      {'output_root':'relative'},{'scaffold':{'unknown':'x'}}):
            path=self.root/'bad.json'; path.write_text(json.dumps(value))
            with self.assertRaises(ValueError): pipeline.configuration(path)
    def test_cli_help_plan_validate_never_import_models_or_read_weights(self):
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self,name,*a):
                if name.split('.')[0] in ('torch','diffusers','numpy','open3d','transformers','vendor'):
                    raise AssertionError('heavy import '+name)
        for command in ('plan','validate'):
            with patch.object(sys,'meta_path',[Block(),*sys.meta_path]),contextlib.redirect_stdout(io.StringIO()) as stream:
                self.assertEqual(main([command,'--input',str(self.source),'--output',self.config['output_root'],'--full','--flux','/absent']),0)
            self.assertEqual(json.loads(stream.getvalue())['selected_stages'],list(STAGES))
        self.assertFalse(Path(self.config['output_root']).exists())
    def test_stage_inventory_extra_and_missing_payload_fail(self):
        self.run_full()
        target=stage_root(self.config['output_root'],0,'dataset'); (target/'extra').write_text('unrecorded')
        with self.assertRaises(ValueError): pipeline.verify_stage(self.plan,self.config,self.plan['scenes'][0],'dataset')
    def test_invalid_stage_ranges_rejected(self):
        for kw in ({'start':'export','end':'dataset'},{'stages':['train'],'full':True},{'stages':['vggt','vggt']}):
            with self.assertRaises(ValueError): pipeline.choose(**kw)

if __name__=='__main__': unittest.main()

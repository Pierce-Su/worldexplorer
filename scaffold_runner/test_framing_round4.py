"""Exact approved D-only orchestration, without model/GPU imports."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import framing_four as runner
from test_framing_four import Generator, Pipeline

FIXTURE = Path(__file__).parent / 'fixtures/framing-round4.json'

class Round4Tests(unittest.TestCase):
    def test_exact_scope(self):
        c = runner.read_pilot(FIXTURE)
        calls = runner.plan(c)
        self.assertEqual(len(calls), 4)
        self.assertEqual({x['arm'] for x in calls}, {'D'})
        self.assertEqual({x['source_index'] for x in calls}, {3})
        self.assertEqual([x['position'] for x in calls], [0,2,4,6])
        for call, view in zip(calls,c['scenes'][0]['arms']):
            self.assertEqual(call['effective_prompt'],view['D_effective_prompt'])
            self.assertEqual(runner.digest(call['effective_prompt'].encode()),view['D_prompt_sha256'])
            self.assertEqual(call['seed'],594828327653148549)

    def test_mutations_rejected(self):
        for change in ('prompt','seed','scene','arm','suffix'):
            c = runner.read_pilot(FIXTURE)
            if change == 'seed': c['scenes'][0]['actual_four_seed'] += 1
            elif change == 'scene': c['scenes'].append(copy.deepcopy(c['scenes'][0]))
            elif change == 'arm': c['scope']['arms'] = ['A','B','C']
            else: c['scenes'][0]['arms'][0]['D_effective_prompt'] += ' extra'
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'bad.json'; p.write_text(json.dumps(c))
                with self.assertRaises(ValueError): runner.read_pilot(p)

    def test_four_reset_and_no_overwrite(self):
        c=runner.read_pilot(FIXTURE)
        c['scenes'][0]['historical_generator_state_sha256_before']=runner.digest(bytes([1,2,3]))
        pipe=Pipeline()
        torch=SimpleNamespace(Generator=Generator,cuda=SimpleNamespace(synchronize=lambda:None))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            records=runner.generate(c,pipe,torch,root,hash_tensor=lambda t:'same-test-noise')
            self.assertEqual(len(records),4)
            self.assertEqual(len({id(x[1]['generator']) for x in pipe.calls}),4)
            before={str(p):p.read_bytes() for p in root.rglob('*.png')}
            with self.assertRaises(FileExistsError): runner.generate(c,pipe,torch,root)
            self.assertEqual(len(pipe.calls),4)
            self.assertEqual(before,{str(p):p.read_bytes() for p in root.rglob('*.png')})

    def test_verifier_exact_four_and_rejects_extra_historical_arm(self):
        from PIL import Image
        from framing_verify import verify
        c=runner.read_pilot(FIXTURE)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); records=[]
            for item in runner.plan(c):
                name=f"D/photorealistic/index_0003/stage_1_scaffold/four/{item['position']:03}.png"
                target=root/name; target.parent.mkdir(parents=True,exist_ok=True)
                Image.new('RGB',(576,576)).save(target)
                records.append(dict(item,output=name,png_sha256=runner.digest(target.read_bytes()),
                    generator_state_sha256_before=item['expected_rng'],seconds=0,
                    initial_packed_latents=dict(sha256='mock-not-scientific-noise',shape=[1,1296,64],dtype='torch.bfloat16')))
            (root/'calls.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            (root/'receipt.json').write_text(json.dumps(dict(status='PASS',exit_code=0,records=records,
                model_load_calls=1,cuda_bf16_smoke='PASS',load_seconds=0,total_seconds=0)))
            (root/'exit.code').write_text('0\n')
            self.assertEqual(verify(root,FIXTURE)['image_count'],4)
            extra=root/'C/extra.png'; extra.parent.mkdir(); extra.write_bytes((root/records[0]['output']).read_bytes())
            with self.assertRaises(AssertionError): verify(root,FIXTURE)

if __name__=='__main__': unittest.main()

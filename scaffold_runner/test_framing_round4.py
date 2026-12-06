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

if __name__=='__main__': unittest.main()

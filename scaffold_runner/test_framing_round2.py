"""CPU-only round2 contract and orchestration tests; no scientific inference."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import framing_four as runner
from test_framing_four import Generator, Pipeline

FIXTURE = Path(__file__).parent / 'fixtures/framing-round2.json'

class Round2Tests(unittest.TestCase):
    def setUp(self):
        self.c = runner.read_pilot(FIXTURE)

    def test_exact_24_plan(self):
        plan = runner.plan(self.c)
        self.assertEqual(len(plan), 24)
        self.assertEqual({x['source_index'] for x in plan}, {3,436,215})
        self.assertEqual(len({x['seed'] for x in plan}), 3)
        for scene in self.c['scenes']:
            calls = [x for x in plan if x['source_index'] == scene['source_index']]
            self.assertEqual(len(calls), 8)
            for x in calls:
                view = next(a for a in scene['arms'] if a['position'] == x['position'])
                self.assertEqual(x['effective_prompt'], view[x['arm']+'_effective_prompt'])
                self.assertEqual(x['effective_prompt'].count('with the horizon line centered'), 1)
                self.assertEqual(x['seed'], scene['actual_four_seed'])

    def test_reject_mutations(self):
        for change in ('extra', 'prompt', 'seed', 'suffix'):
            c = copy.deepcopy(self.c)
            if change == 'extra': c['scenes'].append(c['scenes'][0])
            elif change == 'seed': c['scenes'][0]['actual_four_seed'] += 1
            else: c['scenes'][0]['arms'][0]['B_effective_prompt'] += ' extra'
            with tempfile.TemporaryDirectory() as d:
                p = Path(d)/'bad.json'; p.write_text(json.dumps(c))
                with self.assertRaises(ValueError): runner.read_pilot(p)

    def test_24_calls_reset_noise_and_no_resume(self):
        for scene in self.c['scenes']:
            scene['historical_generator_state_sha256_before'] = runner.digest(bytes([1,2,3]))
        pipe = Pipeline()
        torch = SimpleNamespace(Generator=Generator, cuda=SimpleNamespace(synchronize=lambda: None))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            records = runner.generate(self.c, pipe, torch, root,
                                      hash_tensor=lambda t: str(pipe.calls[-1][1]['generator'].seed))
            self.assertEqual(len({r['initial_packed_latents']['sha256'] for r in records}),3)
            self.assertEqual(len(records),24)
            self.assertEqual(len(list(root.rglob('*.png'))),24)
            self.assertEqual(len({id(x[1]['generator']) for x in pipe.calls}),24)
            with self.assertRaises(FileExistsError): runner.generate(self.c,pipe,torch,root)
            self.assertEqual(len(pipe.calls),24)

    def test_noise_mismatch_fails_closed(self):
        for scene in self.c['scenes']:
            scene['historical_generator_state_sha256_before'] = runner.digest(bytes([1,2,3]))
        pipe = Pipeline()
        original = pipe.prepare_latents
        torch = SimpleNamespace(Generator=Generator, cuda=SimpleNamespace(synchronize=lambda: None))
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(AssertionError):
                runner.generate(self.c,pipe,torch,Path(d),hash_tensor=lambda t: str(len(pipe.calls)))
            self.assertEqual(len(pipe.calls),24)
            self.assertEqual(pipe.prepare_latents,original)

if __name__ == '__main__': unittest.main()

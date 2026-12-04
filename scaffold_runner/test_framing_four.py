"""CPU orchestration tests only. Mock outputs are not scientific inference."""
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import framing_four as runner
from PIL import Image


class Generator:
    def __init__(self, device):
        assert device == 'cpu'

    def manual_seed(self, seed):
        self.seed = seed
        return self

    def get_state(self):
        return SimpleNamespace(tolist=lambda: [1, 2, 3])


class Pipeline:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def prepare_latents(self):
        return SimpleNamespace(shape=(1, 1296, 64), dtype='bfloat16'), None

    def __call__(self, prompt, **kwargs):
        if self.fail:
            raise RuntimeError('injected failure')
        self.calls.append((prompt, kwargs))
        self.prepare_latents()
        return SimpleNamespace(images=[Image.new('RGB', (576, 576))])


class FramingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pilot = runner.read_pilot(os.environ.get('WE_PILOT', str(Path(__file__).parent / 'fixtures/framing0340.json')))

    def test_frozen_input(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'changed.json'
            p.write_text(json.dumps(self.pilot))
            with self.assertRaisesRegex(ValueError, 'differs'):
                runner.read_pilot(p)

    def test_exact_plan(self):
        p = runner.plan(self.pilot)
        self.assertEqual(len(p), 8)
        self.assertEqual([x['position'] for x in p], [0, 2, 4, 6] * 2)
        for i, call in enumerate(p):
            self.assertEqual(call['effective_prompt'], self.pilot['arms'][i % 4][call['arm'] + '_effective_prompt'])
            self.assertEqual(call['effective_prompt'].count('with the horizon line centered'), 1)
            self.assertEqual(call['parameters'], runner.PARAMETERS)

    def test_repeated_calls_and_noise_observer(self):
        c = copy.deepcopy(self.pilot)
        c['fixed']['generator_state_sha256_before'] = runner.digest(bytes([1, 2, 3]))
        torch = SimpleNamespace(Generator=Generator, cuda=SimpleNamespace(synchronize=lambda: None))
        pipe = Pipeline()
        original = pipe.prepare_latents
        with tempfile.TemporaryDirectory() as d:
            records = runner.generate(c, pipe, torch, Path(d), hash_tensor=lambda t: 'mock-observer-only')
            self.assertEqual(len(records), 8)
            self.assertEqual(len(list(Path(d).rglob('*.png'))), 8)
            self.assertEqual(len({id(call[1]['generator']) for call in pipe.calls}), 8)
            self.assertEqual({call[1]['generator'].seed for call in pipe.calls}, {365121325966801498})
            self.assertEqual([call[0] for call in pipe.calls], [x['effective_prompt'] for x in runner.plan(c)])
            self.assertTrue(all(r['initial_packed_latents']['shape'] == [1, 1296, 64] for r in records))
            self.assertEqual(len((Path(d) / 'calls.jsonl').read_text().splitlines()), 8)
            self.assertEqual(pipe.prepare_latents, original)
            with self.assertRaises(FileExistsError):
                runner.generate(c, pipe, torch, Path(d), hash_tensor=lambda t: 'mock-observer-only')
            self.assertEqual(len(pipe.calls), 8)

    def test_verifier_rejects_incomplete_run(self):
        from framing_verify import verify
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'receipt.json').write_text(json.dumps({'status': 'started'}))
            with self.assertRaises(AssertionError):
                verify(root, Path(__file__).parent / 'fixtures/framing0340.json')

    def test_verifier_does_not_accept_empty_pass_receipt(self):
        from framing_verify import verify
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'receipt.json').write_text(json.dumps({'status': 'PASS', 'exit_code': 0, 'records': []}))
            (root / 'exit.code').write_text('0\n')
            (root / 'calls.jsonl').write_text('')
            with self.assertRaises(AssertionError):
                verify(root, Path(__file__).parent / 'fixtures/framing0340.json')

    def test_failure_restores_observer_no_retry(self):
        c = copy.deepcopy(self.pilot)
        c['fixed']['generator_state_sha256_before'] = runner.digest(bytes([1, 2, 3]))
        pipe = Pipeline(fail=True)
        original = pipe.prepare_latents
        torch = SimpleNamespace(Generator=Generator, cuda=SimpleNamespace(synchronize=lambda: None))
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                runner.generate(c, pipe, torch, Path(d))
            self.assertEqual(pipe.prepare_latents, original)
            self.assertEqual(len(list(Path(d).rglob('*.png'))), 0)


if __name__ == '__main__':
    unittest.main()

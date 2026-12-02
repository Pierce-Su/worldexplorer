"""CPU/native-conversion and mocked command-contract tests; no model imports."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scaffold.downstream import DownstreamBackend, _TRAJECTORIES, _VIDEO, _VGGT, _EXPORT, _HEADER

REPO = Path(__file__).resolve().parents[2]

MATRIX = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


class DownstreamTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR'))
        self.root = Path(self.temp.name)
        from PIL import Image
        self.image = self.root / 'fixture.png'
        Image.new('RGB', (576, 576), (32, 64, 96)).save(self.image)
        self.backend = DownstreamBackend({'repo_root': REPO, 'ns_train': sys.executable})

    def tearDown(self):
        self.temp.cleanup()

    def dataset_fixture(self, stage='previous', pcl=False):
        # Fixtures test path handling/commands, not image generation or inference.
        previous = self.root / stage
        dataset = previous / 'payload/img2trajvid'
        trajectory = dataset / '000_in'
        (trajectory / 'input').mkdir(parents=True)
        (trajectory / 'samples-rgb').mkdir()
        frames = []
        for i in range(10):
            image = trajectory / ('input' if i < 8 else 'samples-rgb') / f'{i:03}.png'
            shutil.copyfile(self.image, image)
            frames.append({'file_path': './' + str(image.relative_to(trajectory)), 'transform_matrix': MATRIX})
        (trajectory / 'transforms.json').write_text(json.dumps({'frames': frames}))
        if pcl:
            cloud = dataset / 'vggt_pcl.ply'
            cloud.write_text('ply\nformat ascii 1.0\nelement vertex 0\nend_header\n')
            merged = dict(frames=[dict(f, file_path=str(trajectory / f['file_path'])) for f in frames],
                          ply_file_path=str(cloud))
            (dataset / 'transforms.json').write_text(json.dumps(merged))
        return previous

    def test_import_and_bridges_are_lazy_and_syntax_valid(self):
        for body in (_TRAJECTORIES, _VIDEO, _VGGT, _EXPORT):
            ast.parse(_HEADER + body)
        self.assertNotIn('torch', sys.modules)
        self.assertNotIn('diffusers', sys.modules)

    def test_real_native_dataset_conversion_is_local_and_preserves_intrinsics(self):
        previous = self.dataset_fixture()
        target = self.root / 'dataset'
        self.backend.load('dataset')
        details = self.backend.execute('dataset', {}, target, previous)
        data = json.loads((target / 'payload/img2trajvid/transforms.json').read_text())
        self.assertEqual(len(data['frames']), 10)
        self.assertEqual([data[k] for k in ('fl_x', 'fl_y', 'cx', 'cy', 'w', 'h')], [498, 498, 288, 288, 576, 576])
        self.assertTrue(all(Path(f['file_path']).is_relative_to(target) for f in data['frames']))
        self.assertEqual(details['effective_commands'][0]['argv'][-2:], ['-r', str(target / 'payload/img2trajvid')])
        self.assertFalse((previous / 'payload/img2trajvid/transforms.json').exists())

    def test_nonzero_subprocess_fails_closed(self):
        target = self.root / 'failed'
        (target / 'native').mkdir(parents=True)
        with self.assertRaises(subprocess.CalledProcessError):
            self.backend._run([sys.executable, '-m', 'module_that_cannot_exist_downstream_test'], target, [])
        self.assertNotEqual(json.loads((target / 'native/commands.json').read_text())[0]['returncode'], 0)

    def test_identity_hashes_real_sources_and_tools_without_model_imports(self):
        identity = self.backend.identity
        self.assertEqual(len(identity['sources_sha256']['model/scene_expansion.py']), 64)
        self.assertEqual(len(identity['tools']['python']['sha256']), 64)
        self.assertEqual(set(identity['trajectories']), {'in', 'left', 'right', 'up'})
        self.assertEqual(identity['models'], {})
        self.assertIs(self.backend.identity, identity)
        self.assertNotIn('torch', sys.modules)

    def test_missing_weights_explicit_and_no_model_import(self):
        with self.assertRaisesRegex(ValueError, 'weights.seva'):
            self.backend.load('expansion')
        with self.assertRaisesRegex(ValueError, 'weights.vggt'):
            self.backend.load('vggt')
        self.assertNotIn('torch', sys.modules)

    def test_training_command_matches_native_scientific_options(self):
        previous = self.dataset_fixture(pcl=True)
        target = self.root / 'train'
        self.backend.load('train')
        captured = []
        def checked_command(argv, folder, commands):
            captured.extend(argv)
            run = folder / 'payload/nerfstudio_output/test-scene/splatfacto-big/run'
            (run / 'nerfstudio_models').mkdir(parents=True)
            (run / 'nerfstudio_models/step-000000001.ckpt').write_bytes(b'test checkpoint fixture')
            (run / 'config.yml').write_text('test fixture')
            commands.append({'argv': argv, 'returncode': 0})
        with patch.object(self.backend, '_run', side_effect=checked_command):
            details = self.backend.execute('train', {'scene_id': 'test-scene'}, target, previous)
        self.assertEqual(captured[1], 'splatfacto-big')
        self.assertEqual(captured[-3:], ['nerfstudio-data', '--eval_mode', 'all'])
        expected = {'--steps_per_eval_image': '5000', '--steps_per_eval_all_images': '1000000',
                    '--pipeline.model.camera-optimizer.mode': 'off', '--pipeline.model.strategy': 'mcmc',
                    '--pipeline.model.rasterize_mode': 'antialiased',
                    '--pipeline.model.use_scale_regularization': 'True',
                    '--pipeline.model.max_gauss_ratio': '5.0', '--pipeline.model.cull_scale_thresh': '0.1',
                    '--pipeline.model.cull_screen_size': '0.1'}
        for flag, value in expected.items():
            self.assertEqual(captured[captured.index(flag) + 1], value)
        self.assertIn('config.yml', details['artifacts'][0])

    def test_relocation_handles_stage_rename(self):
        previous = self.dataset_fixture(pcl=True)
        original_payload = str(previous / 'payload')
        (previous / 'details.json').write_text(json.dumps({'payload_origin': original_payload}))
        renamed = self.root / 'renamed'
        previous.rename(renamed)
        payload = self.root / 'new/payload'
        payload.parent.mkdir()
        self.backend._copy_previous(renamed, payload)
        data = self.backend._dataset_check(payload / 'img2trajvid', pcl=True)
        self.assertTrue(all(Path(f['file_path']).is_relative_to(payload) for f in data['frames']))
        self.assertEqual(data['ply_file_path'], str(payload / 'img2trajvid/vggt_pcl.ply'))

    def test_export_yaml_node_rebase_preserves_tags_without_models(self):
        if importlib.util.find_spec('yaml') is None:
            self.skipTest('PyYAML not installed; no install attempted')
        import yaml
        old = self.root / 'old/payload'
        new = self.root / 'new/payload'
        config = self.root / 'config.yml'
        config.write_text(yaml.dump({'data': old / 'img2trajvid', 'output_dir': old / 'nerfstudio_output',
                                     'unchanged': 5.0}))
        options = {'config': str(config), 'payload': str(new), 'previous_payload_roots': [str(old)]}
        # Execute only the stdlib/PyYAML path-relocation prefix, never exporter/models.
        prefix = _EXPORT.split('# Native workaround')[0]
        exec(prefix, {'options': options, 'Path': Path})
        data = yaml.load(config.read_text(), Loader=yaml.Loader)
        self.assertEqual(data['data'], new / 'img2trajvid')
        self.assertEqual(data['output_dir'], new / 'nerfstudio_output')
        self.assertEqual(data['unchanged'], 5.0)
        self.assertNotIn('torch', sys.modules)

    def test_real_native_trajectory_templates_validate(self):
        self.backend._check_trajectories()

    def test_native_depth_subprocess_contract_fails_closed(self):
        # Execute only the subprocess wrapper prefix; no model modules are imported.
        prefix = _VIDEO.split("sys.path.insert(0,")[0]
        nested = self.root / 'nested.json'
        options = {'native': str(self.root / 'native'), 'nested_commands': str(nested)}
        command = ['python3', 'model/Video-Depth-Anything/run.py', '--encoder', 'vits',
                   '--input_size', '576', '--max_res', '576', '--target_fps', '-1', '--grayscale']
        completed = subprocess.CompletedProcess(command, 2, stdout='', stderr='test failure')
        with patch('subprocess.run', return_value=completed):
            namespace = {'options': options, 'Path': Path, 'sys': sys, 'os': os, 'json': json}
            exec(prefix, namespace)
            with self.assertRaises(subprocess.CalledProcessError):
                namespace['checked_native_run'](command, check=False, capture_output=True, text=True)
        recorded = json.loads(nested.read_text())[0]
        self.assertEqual(recorded['argv'][0], sys.executable)
        self.assertEqual(recorded['argv'][2:], command[2:])
        self.assertEqual(recorded['returncode'], 2)
        self.assertNotIn('torch', sys.modules)

    def test_native_trajectory_generation_cpu_only(self):
        if not all(importlib.util.find_spec(k) for k in ('numpy', 'PIL')):
            self.skipTest('NumPy/Pillow unavailable; no install attempted')
        target = self.root / 'expansion'
        (target / 'native').mkdir(parents=True)
        payload = target / 'payload'
        payload.mkdir()
        final = payload / 'final'
        final.mkdir()
        for i in range(8):
            shutil.copyfile(self.image, final / f'{i:03}.png')
        options = {'payload': str(payload), 'native': str(target / 'native'), 'final': str(final),
                   'trajectories': str(REPO / 'predefined_trajectories'),
                   'trajectory_order': ['in', 'left', 'right', 'up'],
                   'translation_scaling': 3.0, 'num_images_for_vggt': 40}
        self.backend._check_trajectories()
        self.backend._bridge('trajectories', _TRAJECTORIES, options, target, [])
        wrappers = json.loads((target / 'native/wrappers.json').read_text())
        self.assertEqual(len(wrappers), 32)
        self.assertEqual([Path(w).name for w in wrappers[:4]],
                         [f'000_{kind}_wrapper' for kind in ('in', 'left', 'right', 'up')])
        wrapper = Path(wrappers[-1]) / '007_up'
        self.assertEqual((wrapper / '000.png').read_bytes(), self.image.read_bytes())
        self.assertTrue((wrapper / 'train_test_split_8.json').is_file())
        self.assertTrue((wrapper / '008.png').is_file())


if __name__ == '__main__':
    unittest.main()

"""0340 paired four-only pilot. No imports of the full scaffold/depth runner."""
import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

PILOT_SHA = '8724414475f4631c04f67ca2e41ad40930d77bd6e80615131e5cf11c3ffde02a'
ROUND2_SHA = '844cc711d08e0f88667557d5c122fe84d750e0263ec3afaa62cabe19bc40e7f2'
ROUND3_SHA = '7c0edefce4bd0d9a9fab7e398d38996d4f768b3ab60e0747c7e692230f4e4529'
ROUND4_SHA = '09c8a28f10a21c6598281905983c1d8e1c3a52b8b6f71a435a93ae5566ca42f8'
REVISION = '45d95c497444bbaebe766e1528792fc9158c0c3a'
PARAMETERS = dict(height=576, width=576, num_inference_steps=100,
                  guidance_scale=3.5, max_sequence_length=512, num_images_per_prompt=1)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_pilot(path):
    raw = Path(path).read_bytes()
    if digest(raw) not in (PILOT_SHA, ROUND2_SHA, ROUND3_SHA, ROUND4_SHA):
        raise ValueError('Pilot differs from approved exact input')
    c = json.loads(raw)
    assert c['fixed']['revision'] == REVISION
    assert c['fixed']['parameters'] == PARAMETERS
    scenes = c.get('scenes', [c])
    if 'scenes' in c:
        assert [s['source_index'] for s in scenes] == ([3] if digest(raw) in (ROUND3_SHA, ROUND4_SHA) else [3, 436, 215])
    if digest(raw) == ROUND3_SHA:
        assert c['scope']['arms'] == ['C'] and c['scope']['new_image_count'] == 4
    if digest(raw) == ROUND4_SHA:
        assert c['scope']['arms'] == ['D'] and c['scope']['new_image_count'] == 4
    for scene in scenes:
        assert [a['position'] for a in scene['arms']] == [0, 2, 4, 6]
        assert [a['direction'] for a in scene['arms']] == ['north', 'west', 'south', 'east']
    return c


def plan(c) -> list[dict[str, Any]]:
    return [dict(arm=arm, source_index=scene.get('source_index', 340),
                 expected_rng=scene.get('historical_generator_state_sha256_before', c['fixed'].get('generator_state_sha256_before')),
                 direction=view['direction'], position=view['position'],
                 effective_prompt=view[arm + '_effective_prompt'],
                 seed=scene.get('actual_four_seed', c['fixed'].get('actual_four_seed')), parameters=dict(PARAMETERS))
            for scene in c.get('scenes', [c]) for arm in c.get('scope', {}).get('arms', ['A', 'B']) for view in scene['arms']]


def tensor_hash(tensor):
    import torch
    return digest(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())


def generate(c, pipe, torch, root, hash_tensor=tensor_hash):
    """Exercise repeated calls with untouched pipeline RNG/noise and reset CPU generator."""
    original_prepare = pipe.prepare_latents
    captured = []

    def observed_prepare(*args, **kwargs):
        result = original_prepare(*args, **kwargs)
        tensor = result[0]
        captured.append(dict(sha256=hash_tensor(tensor), shape=list(tensor.shape), dtype=str(tensor.dtype)))
        return result

    pipe.prepare_latents = observed_prepare
    records = []
    try:
        for item in plan(c):
            folder = root / item['arm'] / f"photorealistic/index_{item['source_index']:04}/stage_1_scaffold/four"
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / f"{item['position']:03}.png"
            if target.exists():
                raise FileExistsError(target)
            generator = torch.Generator('cpu').manual_seed(item['seed'])
            before = digest(bytes(generator.get_state().tolist()))
            assert before == item['expected_rng']
            captured.clear()
            torch.cuda.synchronize()
            started = time.monotonic()
            image = pipe(item['effective_prompt'], generator=generator, output_type='pil',
                         **item['parameters']).images[0]
            torch.cuda.synchronize()
            elapsed = time.monotonic() - started
            assert len(captured) == 1, 'Expected exactly one initial noise preparation'
            assert image.size == (576, 576)
            image.save(target)
            record = dict(item, generator_state_sha256_before=before,
                          generator_state_sha256_after=digest(bytes(generator.get_state().tolist())),
                          initial_packed_latents=captured[0], seconds=elapsed,
                          output=str(target.relative_to(root)), png_sha256=digest(target.read_bytes()))
            records.append(record)
            with (root / 'calls.jsonl').open('a') as f:
                f.write(json.dumps(record) + '\n')
            print('GENERATED', item['arm'], item['direction'], elapsed, flush=True)
        assert len(records) == len(plan(c))
        for index in {r['source_index'] for r in records}:
            paired = [r for r in records if r['source_index'] == index]
            assert len(paired) == 4 * len(c.get('scope', {}).get('arms', ['A', 'B']))
            assert len({r['initial_packed_latents']['sha256'] for r in paired}) == 1
        return records
    finally:
        pipe.prepare_latents = original_prepare


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pilot', required=True)
    p.add_argument('--model-report', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    c = read_pilot(args.pilot)
    root = Path(args.output)
    allowed = Path('/mnt/NAS/E3DQA_project/test/WorldExplorer').resolve()
    if not root.resolve().is_relative_to(allowed) or root.resolve() == allowed:
        raise ValueError('Use an isolated run beneath exact method output root')
    # Admission uses live compute jobs, not an old free-memory observation.
    jobs = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    if jobs:
        raise RuntimeError('GPU admission refused: existing compute job(s); no inference performed')
    model = json.loads(Path(args.model_report).read_text())
    assert model['status'] == 'PASS' and model['revision'] == REVISION
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    receipt = {'status': 'started', 'model': model, 'pilot_sha256': digest(Path(args.pilot).read_bytes()), 'plan': plan(c)}
    (root / 'receipt.json').write_text(json.dumps(receipt, indent=2))
    try:
        shutil.copyfile(args.pilot, root / 'pilot.json')
        shutil.copyfile(__file__, root / 'framing_four.source.py')
        shutil.copyfile(args.model_report, root / 'model-verification.json')
        source_dir = Path(__file__).resolve().parent
        receipt['code_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source_dir, text=True).strip()
        receipt['source_hashes'] = {}
        provenance = root / 'provenance'
        provenance.mkdir()
        for name in ['framing_four.py', 'framing_model.py', 'framing_nas_env.sh', 'framing_verify.py', 'FRAMING_5090.md']:
            src = source_dir / name
            shutil.copyfile(src, provenance / name)
            receipt['source_hashes'][name] = digest(src.read_bytes())
        receipt['authorization'] = ('PM approved exact round3 SHA via t_40b4f2cf completion and t_c5281d36 comments; only 0003 C four calls, historical AB unchanged. No rerolls.' if receipt['pilot_sha256'] == ROUND3_SHA else 'PM exact-SHA approval recorded on task t_e4315600 for round2 24 images; original t_bc3ecc21 scope remains eight images. No rerolls.')
        if receipt['pilot_sha256'] == ROUND4_SHA:
            receipt['authorization'] = 'PM approved exact round4 SHA via t_4d2e9081 completion; t_9765d50e only 0003 D four calls. Historical ABC unchanged; no suffix, prefix or rerolls.'
        packages = {dist.metadata['Name']: dist.version for dist in importlib.metadata.distributions()}
        (root / 'packages.json').write_text(json.dumps(packages, indent=2) + '\n')
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        import torch
        from diffusers import FluxPipeline
        from framing_model import sha
        for entry in model['files']:
            assert sha(entry['path']) == c['fixed']['model_file_sha256'][entry['name']]
        versions = {pkg: importlib.metadata.version(pkg) for pkg in
                    ['torch', 'torchvision', 'diffusers', 'transformers', 'accelerate', 'numpy',
                     'Pillow', 'safetensors', 'huggingface-hub']}
        assert all(versions[k] == c['fixed']['versions'][k] for k in versions)
        # Recheck after potentially slow NAS hashing/imports, before CUDA initialization.
        fresh_jobs = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
        if fresh_jobs:
            raise RuntimeError('GPU admission changed during CPU preflight; no GPU work started')
        receipt.update(versions=versions, python=sys.version, torch_cuda=torch.version.cuda,
                       gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                       driver=subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).strip())
        # Real native bf16 arithmetic before the checkpoint-backed test, not import-only.
        a = torch.ones((32, 32), device='cuda', dtype=torch.bfloat16)
        b = a @ a
        assert bool(torch.all(b == 32).item())
        del a, b
        torch.cuda.synchronize()
        receipt['cuda_bf16_smoke'] = 'PASS'
        load_start = time.monotonic()
        pipe = FluxPipeline.from_pretrained(model['snapshot'], torch_dtype=torch.bfloat16, local_files_only=True)
        receipt['flux_call_defaults'] = {k: str(v.default) for k, v in inspect.signature(pipe.__call__).parameters.items() if v.default is not inspect.Parameter.empty}
        pipe.enable_model_cpu_offload()
        pipe.enable_attention_slicing(slice_size='max')
        receipt['model_load_calls'] = 1
        receipt['load_seconds'] = time.monotonic() - load_start
        receipt['vae_tiling'] = getattr(pipe.vae, 'use_tiling', None)
        receipt['attention_processors'] = sorted({type(x).__name__ for x in pipe.transformer.attn_processors.values()})
        records = generate(c, pipe, torch, root)
        from PIL import Image
        for record in records:
            with Image.open(root / record['output']) as im:
                im.load()
                assert im.format == 'PNG' and im.size == (576, 576)
            assert digest((root / record['output']).read_bytes()) == record['png_sha256']
        receipt.update(status='PASS', records=records, exit_code=0)
    except BaseException as exc:
        receipt.update(status='FAILED', error_class=type(exc).__name__, exit_code=1)
        raise
    finally:
        receipt['total_seconds'] = time.monotonic() - started
        (root / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
        (root / 'exit.code').write_text(str(receipt.get('exit_code', 1)) + '\n')


if __name__ == '__main__':
    main()

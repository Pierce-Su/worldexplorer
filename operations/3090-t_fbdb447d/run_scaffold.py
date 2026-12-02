"""One-shot deployment driver for approved Vast 63672035; not a generic launcher.
Runs the accepted scaffold unchanged, recording synchronized stage timings.
No downloads, retries, settings overrides, or downstream execution.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path('/workspace/deploy-t_fbdb447d')
REPO = Path('/workspace/worldexplorer-t_fbdb447d/scaffold_runner')
CONFIG = ROOT / 'run-config.json'


def main():
    phase = sys.argv[1]
    assert phase in ('first', 'batch')
    exit_path = ROOT / f'{phase}.exit.json'
    assert not exit_path.exists(), 'One-shot phase already terminated; inspect it, do not replay'
    start = time.monotonic()
    events = []
    code = 1
    os.environ.update(HF_HOME='/workspace/.hf_home', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    with (ROOT / 'gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            busy = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
            assert not busy, f'GPU compute process exists; not killing it: {busy}'
            import torch
            from scaffold import core, pipeline
            from scaffold.backend import UpstreamBackend

            def record(kind, begin, **fields):
                event = {'kind': kind, 'seconds': time.monotonic() - begin, **fields}
                events.append(event)
                with (ROOT / f'{phase}.timings.jsonl').open('a') as f:
                    f.write(json.dumps(event) + '\n')
                print('TIMING', json.dumps(event), flush=True)

            class TimedBackend(UpstreamBackend):
                def load(self, stage):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    t = time.monotonic()
                    super().load(stage)
                    torch.cuda.synchronize()
                    record('load', t, stage=stage)

                def four(self, spec, folder):
                    torch.cuda.synchronize()
                    t = time.monotonic()
                    result = super().four(spec, folder)
                    torch.cuda.synchronize()
                    record('four', t, source_index=spec['source_index'], peak_torch_allocated_bytes=torch.cuda.max_memory_allocated())
                    return result

                def inpaint(self, spec, folder):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    t = time.monotonic()
                    result = super().inpaint(spec, folder)
                    torch.cuda.synchronize()
                    record('depth_projection_fastinpaint', t, source_index=spec['source_index'], peak_torch_allocated_bytes=torch.cuda.max_memory_allocated())
                    return result

            config = pipeline.configuration(str(CONFIG), {'scenes': [0]} if phase == 'first' else {})
            plan = pipeline.make_plan(config)
            assert plan['scene_count'] == (1 if phase == 'first' else 70)
            assert plan['source_sha256'] == '9430487a831c93e7ffe14d14175b3c26f6373602ed771017a56897a29e1d6bd6'
            t = time.monotonic()
            backend = TimedBackend(**{'flux': config['scaffold']['flux'], 'inpaint': config['scaffold']['inpaint'], 'depth': config['scaffold']['depth']})
            record('initialize_and_hash_models', t)
            pipeline.run(plan, config, ['scaffold'], resume=(phase == 'batch'), scaffold_backend=backend)
            t = time.monotonic()
            verified = core.verify(plan, config['output_root'], require_final=True)
            record('verify', t)
            assert len(verified) == (1 if phase == 'first' else 70)
            (ROOT / f'{phase}.verified.json').write_text(json.dumps(verified, indent=2))
            if phase == 'first':
                from PIL import Image, ImageDraw
                folder = Path(config['output_root']) / 'WorldExplorer/photorealistic/index_0000/stage_1_scaffold/final'
                sheet = Image.new('RGB', (4 * 288, 2 * 312), 'white')
                draw = ImageDraw.Draw(sheet)
                for i in range(8):
                    p = folder / f'{i:03}.png'
                    with Image.open(p) as image:
                        assert image.format == 'PNG' and image.size == (576, 576)
                        sheet.paste(image.convert('RGB').resize((288, 288)), ((i % 4) * 288, (i // 4) * 312 + 24))
                    draw.text(((i % 4) * 288 + 8, (i // 4) * 312 + 4), f'{i:03} ' + ('four' if i % 2 == 0 else 'fast inpaint'), fill='black')
                sheet.save(ROOT / 'first-contact-sheet.png')
            code = 0
        except BaseException:
            traceback.print_exc()
        finally:
            result = {'phase': phase, 'exit_code': code, 'wall_seconds': time.monotonic() - start,
                      'driver_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'events': events}
            exit_path.write_text(json.dumps(result, indent=2))
            print('TERMINAL', json.dumps(result), flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())

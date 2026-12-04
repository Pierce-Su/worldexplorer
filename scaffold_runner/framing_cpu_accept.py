"""CPU-only import/version/path acceptance. Does not initialize CUDA."""
import argparse
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--report', required=True)
    args = p.parse_args()
    started = time.monotonic()
    import torch
    from diffusers import FluxPipeline
    from huggingface_hub import constants
    from framing_four import read_pilot
    pilot = read_pilot(Path(__file__).parent / 'fixtures/framing0340.json')
    versions = {pkg: importlib.metadata.version(pkg) for pkg in
                ['torch', 'torchvision', 'diffusers', 'transformers', 'accelerate',
                 'numpy', 'Pillow', 'safetensors', 'huggingface-hub']}
    assert all(versions[k] == pilot['fixed']['versions'][k] for k in versions)
    assert sys.version_info[:2] == (3, 10)
    assert str(Path(sys.executable).resolve()).startswith('/mnt/NAS/E3DQA_project/E3DQA_generation_methods/')
    defaults = {k: str(v.default) for k, v in inspect.signature(FluxPipeline.__call__).parameters.items()
                if v.default is not inspect.Parameter.empty}
    assert torch.ones(2, 2).matmul(torch.ones(2, 2)).tolist() == [[2.0, 2.0], [2.0, 2.0]]
    report = {'status': 'PASS', 'scope': 'CPU-only; no GPU or model load', 'versions': versions,
              'python': sys.version, 'executable': sys.executable, 'torch_file': torch.__file__,
              'torch_cuda_build': torch.version.cuda, 'torch_arch_list_build_metadata': torch._C._cuda_getArchFlags(),
              'flux_defaults': defaults, 'hf_home': constants.HF_HOME, 'hf_hub_cache': constants.HF_HUB_CACHE,
              'cache_paths': {k: os.environ.get(k) for k in ['TMPDIR', 'XDG_CACHE_HOME', 'UV_CACHE_DIR',
                    'UV_PYTHON_INSTALL_DIR', 'UV_PYTHON_BIN_DIR', 'PIP_CACHE_DIR', 'TORCH_HOME',
                    'TORCH_EXTENSIONS_DIR', 'TRITON_CACHE_DIR', 'CUDA_CACHE_PATH', 'HF_ASSETS_CACHE',
                    'HF_DATASETS_CACHE', 'PYTHONPYCACHEPREFIX']}, 'seconds': time.monotonic() - started}
    Path(args.report).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

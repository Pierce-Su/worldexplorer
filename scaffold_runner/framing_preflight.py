"""Bounded, CPU-only inspection of the approved NAS scope; no secrets."""
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path('/mnt/NAS/E3DQA_project/E3DQA_generation_methods')
report = {'root': str(ROOT), 'directories': {}, 'assets': [], 'tools': {}}
for parent in [ROOT, ROOT.parent]:
    agents = parent / 'AGENTS.md'
    if agents.is_file():
        report.setdefault('instructions', {})[str(agents)] = agents.read_text()
for p in sorted(ROOT.iterdir()):
    if p.is_dir():
        report['directories'][p.name] = [q.name for q in p.iterdir() if q.is_dir()][:40]
        for name in ['models', '.models', 'checkpoints', 'pretrained_models', 'weights']:
            d = p / name
            if d.is_dir():
                report['assets'].append({'directory': str(d), 'entries': [q.name for q in d.iterdir()][:40]})
for tool in ['python3', 'python3.10', 'uv', 'curl', 'nvcc', 'conda']:
    report['tools'][tool] = shutil.which(tool)
report['uv_binary_candidates'] = [str(p) for p in Path('/snap/astral-uv/current').glob('**/uv') if p.is_file()]
report['cache_environment'] = {k: os.environ.get(k) for k in ['HF_HOME', 'HF_HUB_CACHE', 'XDG_CACHE_HOME', 'CONDA_ENVS_PATH', 'CONDA_PKGS_DIRS']}
report['memory'] = subprocess.check_output(['free', '-h'], text=True)
print(json.dumps(report, indent=2))

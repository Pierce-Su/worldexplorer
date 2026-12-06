"""Read exact pilot driver, progress, exits and current GPU state."""
from pathlib import Path
import json
import subprocess

root = Path('/mnt/NAS/E3DQA_project/test/WorldExplorer/framing-pilot/round3/t_c5281d36')
report = {}
for suffix in ['launch.json', 'driver.exit']:
    p = Path(str(root) + '.' + suffix)
    report[suffix] = p.read_text() if p.exists() else None
for name in ['receipt.json', 'independent-verification.json', 'exit.code']:
    p = root / name
    if p.exists():
        if p.suffix == '.json':
            data = json.loads(p.read_text())
            report[name] = {k: data.get(k) for k in ['status', 'error_class', 'cuda_bf16_smoke', 'image_count', 'model_load_calls', 'total_seconds', 'load_seconds']}
        else:
            report[name] = p.read_text()
p = root / 'calls.jsonl'
report['calls'] = [json.loads(s) for s in p.read_text().splitlines()] if p.exists() else []
log = Path(str(root) + '.driver.log')
report['log_last'] = log.read_text(errors='replace')[-4000:] if log.exists() else None
report['gpu'] = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader'], text=True)
report['gpu_jobs'] = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'], text=True)
claim = json.loads(Path(str(root) + '.launch.json').read_text())
pid = claim['driver_pid']
report['driver_process'] = subprocess.run(['ps', '-o', 'pid,ppid,etime,stat,args', '-p', str(pid), '--ppid', str(pid)], text=True, capture_output=True).stdout
print(json.dumps(report, indent=2))

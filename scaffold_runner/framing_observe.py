"""Bounded read-only remote progress observer. Never launches or retries work."""
import argparse
import json
from pathlib import Path
import subprocess
import time

ROOT = '/mnt/NAS/E3DQA_project/E3DQA_generation_methods'
REMOTE = '''from pathlib import Path
import json, subprocess
root = Path('/mnt/NAS/E3DQA_project/E3DQA_generation_methods')
task = root / '.cache/worldexplorer-5090/t_bc3ecc21'
report = {}
for name in ['model-http.json' if (task/'http-recovery.json').exists() else 'model.json', 'cpu-accept.json']:
 p = task/name
 if p.exists():
  data = json.loads(p.read_text())
  report[name] = {'status': data['status'], 'verified_files': len(data.get('files', [])), 'verified_bytes': sum(x['bytes'] for x in data.get('files', [])), 'last_verified': data.get('files', [{}])[-1].get('name') if data.get('files') else None}
p = task/('model-http.exit' if (task/'http-recovery.json').exists() else 'setup.exit')
report['setup_exit'] = p.read_text().strip() if p.exists() else None
blobs = root/'.models/huggingface/hub/models--black-forest-labs--FLUX.1-dev/blobs'
report['incomplete'] = [{'file': p.name, 'bytes': p.stat().st_size} for p in blobs.glob('*.incomplete')]
report['gpu_jobs'] = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'], text=True).strip()
report['setup_process'] = subprocess.run(['ps', '-o', 'pid,ppid,etime,stat,args', '-p', '1376996,1379607,1393666,1393675,1393676'], text=True, capture_output=True).stdout
print(json.dumps(report))
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, choices=range(1, 7), default=6)
    samples = parser.parse_args().samples
    out = Path(__file__).resolve().parent.parent.parent / 'download-observations.jsonl'
    previous = None
    for i in range(samples):
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                                 '-o', 'StrictHostKeyChecking=yes', 'pierce@140.113.214.34',
                                 'python3', '-'], input=REMOTE, text=True, capture_output=True, timeout=45)
        if result.returncode:
            print('OBSERVER_TRANSPORT_FAILED', result.returncode, flush=True)
            raise SystemExit(2)
        record = json.loads(result.stdout)
        record['observed_epoch'] = time.time()
        with out.open('a') as f:
            f.write(json.dumps(record) + '\n')
        summary = {k: v for k, v in record.items() if k not in ('setup_process', 'observed_epoch')}
        if i == 0 or summary != previous or i == samples - 1:
            print(json.dumps(dict(summary, observed_epoch=record['observed_epoch'])), flush=True)
        previous = summary
        if record['setup_exit'] is not None:
            return
        if i < samples - 1:
            time.sleep(45)


if __name__ == '__main__':
    main()

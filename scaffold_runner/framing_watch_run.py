"""Bounded read-only run watcher; returns on next real saved image or terminal exit."""
import argparse
import json
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait-for-exit', action='store_true')
    wait_for_exit = parser.parse_args().wait_for_exit
    payload = (Path(__file__).parent / 'framing_run_status.py').read_bytes()
    initial = None
    out = Path(__file__).resolve().parent.parent.parent / 'run-observations.jsonl'
    samples = 13 if wait_for_exit else 7
    for i in range(samples):
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                                 '-o', 'StrictHostKeyChecking=yes', 'pierce@140.113.214.34',
                                 'python3', '-'], input=payload, capture_output=True, timeout=45)
        if result.returncode:
            print('RUN_OBSERVER_FAILED', result.returncode)
            raise SystemExit(2)
        data = json.loads(result.stdout)
        with out.open('a') as f:
            f.write(json.dumps(dict(data, observed_epoch=time.time())) + '\n')
        count = len(data['calls'])
        if initial is None:
            initial = count
        if i == 0 or count != initial or data.get('driver.exit') is not None or i == samples - 1:
            print(json.dumps({'saved_calls': count, 'last_call': {k: data['calls'][-1].get(k) for k in ['arm', 'direction', 'seconds', 'png_sha256', 'initial_packed_latents']} if count else None,
                              'receipt': data.get('receipt.json'), 'verification': data.get('independent-verification.json'),
                              'driver_exit': data.get('driver.exit'), 'gpu': data['gpu'],
                              'gpu_jobs': data['gpu_jobs'], 'log_last': data['log_last'][-1800:] if count == 0 or data.get('driver.exit') not in (None, '0\n') else None}), flush=True)
        if (count != initial and not wait_for_exit) or data.get('driver.exit') is not None:
            return
        initial = count
        if i < samples - 1:
            time.sleep(20)


if __name__ == '__main__':
    main()

"""Remote one-shot launcher: actual admission and immutable launch claim."""
import json
from pathlib import Path
import subprocess
import time

root = Path('/mnt/NAS/E3DQA_project/E3DQA_generation_methods')
repo = root / 'WorldExplorer'
task = root / '.cache/worldexplorer-5090/t_bc3ecc21'
model = json.loads((task / 'model-http.json').read_text())
assert model['status'] == 'PASS'
assert (task / 'model-http.exit').read_text().strip() == '0'
assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip(), 'GPU busy'
parent = Path('/mnt/NAS/E3DQA_project/test/WorldExplorer/framing-pilot')
parent.mkdir(parents=True, exist_ok=True)
output = parent / 't_bc3ecc21'
assert not output.exists(), 'Existing run; inspect, never replay'
claim = parent / 't_bc3ecc21.launch.json'
with claim.open('x') as f:
    json.dump({'epoch': time.time(), 'state': 'claimed', 'output': str(output)}, f)
with (parent / 't_bc3ecc21.driver.log').open('xb') as log:
    proc = subprocess.Popen(['bash', 'scaffold_runner/framing_run.sh'], cwd=repo,
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
record = {'epoch': time.time(), 'state': 'spawned', 'driver_pid': proc.pid, 'output': str(output),
          'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()}
claim.write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record, indent=2))

"""Round2 fresh admission and one-shot launch, --check never initializes CUDA."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from framing_four import read_pilot, plan

p = argparse.ArgumentParser()
p.add_argument('--check', action='store_true')
args = p.parse_args()
repo = Path('/mnt/NAS/E3DQA_project/E3DQA_generation_methods/WorldExplorer')
cache = repo.parent / '.cache/worldexplorer-5090'
output = Path('/mnt/NAS/E3DQA_project/test/WorldExplorer/framing-pilot/round2/t_e4315600')
assert len(plan(read_pilot(repo/'scaffold_runner/fixtures/framing-round2.json'))) == 24
assert json.loads((cache/'t_bc3ecc21/model-http.json').read_text())['status'] == 'PASS'
assert (cache/'t_bc3ecc21/model-http.exit').read_text().strip() == '0'
assert not subprocess.check_output(['git','status','--porcelain'],cwd=repo,text=True).strip()
assert not output.exists() and not Path(str(output)+'.claim').exists()
assert not Path(str(output)+'.launch.json').exists()
jobs = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
print(json.dumps({'readiness':'PASS','gpu_idle':not bool(jobs),'check_only':args.check}),flush=True)
if args.check: raise SystemExit(0)
assert not jobs, 'GPU busy; do not start'
output.parent.mkdir(parents=True,exist_ok=True)
claim = Path(str(output)+'.launch.json')
with claim.open('x') as f: json.dump({'state':'claimed','epoch':time.time()},f)
with Path(str(output)+'.driver.log').open('xb') as log:
    proc = subprocess.Popen(['bash','scaffold_runner/framing_round2_run.sh'],cwd=repo,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
record = dict(driver_pid=proc.pid,epoch=time.time(),output=str(output),code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip())
claim.write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))

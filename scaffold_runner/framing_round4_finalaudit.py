"""Fresh readback of all transferred originals and exact execution state."""
import hashlib,json,subprocess
from pathlib import Path
ROOT=Path('/home/pierce/Documents/research/E3DQA/worldexplorer-framing-pilot/round4/runs/t_9765d50e-5090')
REMOTE='''import json,hashlib,subprocess
from pathlib import Path
root=Path('/mnt/NAS/E3DQA_project/test/WorldExplorer/framing-pilot/round4/t_9765d50e')
files={str(p.relative_to(root)):p for p in root.rglob('*') if p.is_file()}
for suffix in ['driver.log','driver.exit','launch.json']: files['provenance/'+suffix]=Path(str(root)+'.'+suffix)
repo=Path('/mnt/NAS/E3DQA_project/E3DQA_generation_methods/WorldExplorer')
print(json.dumps(dict(files={n:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for n,p in files.items()},driver_exit=Path(str(root)+'.driver.exit').read_text().strip(),runner_exit=(root/'exit.code').read_text().strip(),gpu_jobs=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),git_status=subprocess.check_output(['git','status','--porcelain'],cwd=repo,text=True).strip(),driver_process=subprocess.run(['ps','-p','2035023','-o','pid=,stat=,args='],capture_output=True,text=True).stdout.strip())))
'''
r=subprocess.run(['ssh','-o','StrictHostKeyChecking=yes','-o','BatchMode=yes','pierce@140.113.214.34','python3','-'],input=REMOTE,text=True,capture_output=True,timeout=120)
r.check_returncode(); remote=json.loads(r.stdout)
manifest=json.loads((ROOT/'transfer-manifest.json').read_text())
assert remote['files']==manifest
assert all((ROOT/n).stat().st_size==s['bytes'] and hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==s['sha256'] for n,s in manifest.items())
assert remote['driver_exit']==remote['runner_exit']=='0'
assert not remote['gpu_jobs'] and not remote['git_status']
report=dict(status='PASS',files=len(manifest),bytes=sum(s['bytes'] for s in manifest.values()),fresh_remote_originals_equal_transfer_manifest_and_local=True,remote_state={k:v for k,v in remote.items() if k!='files'})
(ROOT/'final-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

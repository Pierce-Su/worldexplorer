"""Read only the exact D job, never relaunch."""
import subprocess
REMOTE = '''from pathlib import Path
import subprocess,json
root=Path('/mnt/NAS/E3DQA_project/test/WorldExplorer/framing-pilot/round4/t_9765d50e')
for suffix in ['launch.json','driver.exit']:
 p=Path(str(root)+'.'+suffix)
 print(suffix,p.read_text() if p.exists() else 'PENDING')
for name in ['receipt.json','calls.jsonl','exit.code']:
 p=root/name
 if p.exists():
  if name=='receipt.json':
   c=json.loads(p.read_text()); print(name,json.dumps({k:c.get(k) for k in ['status','error_class','code_commit','model_load_calls','total_seconds','exit_code']}))
  else: print(name,p.read_text())
p=Path(str(root)+'.driver.log'); print('LOG_END',p.read_text()[-2200:] if p.exists() else 'MISSING')
print(subprocess.check_output(['ps','-p','2035023','-o','pid,etime,args'],text=True))
'''
r=subprocess.run(['ssh','-o','StrictHostKeyChecking=yes','-o','BatchMode=yes','pierce@140.113.214.34','python3','-'],input=REMOTE,text=True,capture_output=True,timeout=60)
print(r.stdout);print(r.stderr);raise SystemExit(r.returncode)

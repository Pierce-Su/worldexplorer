"""Read only exact task state; avoid exposing credential-bearing exceptions."""
from pathlib import Path
import subprocess
import json
root = Path('/mnt/NAS/E3DQA_project/E3DQA_generation_methods/.cache/worldexplorer-5090/t_bc3ecc21')
for name in ['setup.exit', 'model-http.log', 'model-http.exit', 'model-http.json', 'http-recovery.json']:
    p = root / name
    print('\nFILE', name, 'EXISTS', p.exists())
    if p.exists():
        data = p.read_text(errors='replace')
        print(data[-10000:])
print(subprocess.check_output(['ps', '-u', 'pierce', '-o', 'pid,ppid,etime,stat,args'], text=True))

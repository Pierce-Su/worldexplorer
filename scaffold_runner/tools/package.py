"""Tracked source-only portable archive; exact remote SHA and fresh CPU tests."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

root=Path(__file__).resolve().parents[1]
repo=root.parent
out=root/'.deliverables'; out.mkdir(exist_ok=True)

def command(args,cwd=repo):
    p=subprocess.run(args,cwd=cwd,text=True,capture_output=True)
    if p.returncode: raise RuntimeError(p.stdout+p.stderr)
    return p.stdout

commit=command(['git','rev-parse','HEAD']).strip()
branch=command(['git','branch','--show-current']).strip()
remote=command(['git','ls-remote','origin',f'refs/heads/{branch}']).split()[0]
assert remote==commit,'remote commit differs'
assert not command(['git','status','--porcelain','--','scaffold_runner']).strip(),'commit all changes before packaging'
tracked=command(['git','ls-files','-z']).split('\0')
files=[]
for name in tracked:
    if not name: continue
    p=Path(name)
    if name.startswith('scaffold_runner/'):
        include=True
    elif name.startswith(('model/','predefined_trajectories/')):
        include=p.suffix in ('.py','.json','.yaml','.yml','.toml','.sh') or p.name.startswith(('LICENSE','requirements','README'))
    else:
        include=name in ('worldexplorer.py','environment.yml','README.md','LICENSE')
    if include:
        assert not any(x in p.parts for x in ('__pycache__','.git','.deliverables','checkpoints'))
        assert p.suffix.lower() not in ('.png','.jpg','.jpeg','.mp4','.gif','.pyc','.pth','.safetensors','.bin','.pt','.ckpt')
        files.append(name)
archive=out/f'worldexplorer-pipeline-{commit[:12]}.tar.gz'
command(['git','archive','--format=tar.gz',f'--output={archive}',commit,*files])
with tarfile.open(archive) as tar:
    members=tar.getmembers()
    actual=[m.name for m in members if m.isfile()]
    assert sorted(files)==sorted(actual)
    with tempfile.TemporaryDirectory() as temp:
        tar.extractall(temp,filter='data')
        extracted=Path(temp)/'scaffold_runner'
        tests=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=extracted,text=True,capture_output=True)
        (out/'portable-tests.txt').write_text(tests.stdout+tests.stderr)
        assert tests.returncode==0,tests.stderr
        helper=command([sys.executable,'-m','scaffold','--help'],cwd=extracted)
        assert 'eight scaffold' in helper
receipt={'commit':commit,'branch':branch,'remote_readback':remote,'archive':str(archive),
         'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'archive_size_bytes':archive.stat().st_size,
         'tracked_file_count':len(files),'portable_test_exit_code':tests.returncode,
         'portable_test_summary':tests.stderr.strip().splitlines()[-4:],'portable_help_exit_code':0,
         'excluded':'no weights, cache, original/generated images, video, research outputs or .git',
         'branch_url':f'https://github.com/Pierce-Su/worldexplorer/tree/{branch}',
         'commit_url':f'https://github.com/Pierce-Su/worldexplorer/commit/{commit}'}
(out/'delivery-receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(receipt,ensure_ascii=False,indent=2))

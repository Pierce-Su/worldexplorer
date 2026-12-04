"""Collect only the completed approved round2 output; compare source/dest size/SHA."""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import zipfile

REMOTE = '''import hashlib, io, json, sys, zipfile
from pathlib import Path
root = Path('/mnt/NAS/E3DQA_project/test/WorldExplorer/framing-pilot/round2/t_e4315600')
assert json.loads((root/'receipt.json').read_text())['status'] == 'PASS'
assert json.loads((root/'independent-verification.json').read_text())['image_count'] == 24
assert Path(str(root)+'.driver.exit').read_text().strip() == '0'
files = {str(p.relative_to(root)): p for p in root.rglob('*') if p.is_file()}
for suffix in ['driver.log', 'driver.exit', 'launch.json']:
 files['provenance/'+suffix] = Path(str(root)+'.'+suffix)
manifest = {}
archive = io.BytesIO()
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_STORED) as z:
 for name, path in sorted(files.items()):
  assert not path.is_symlink()
  data = path.read_bytes()
  assert len(data) < 25*1024*1024
  manifest[name] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
  z.writestr(name, data)
 z.writestr('transfer-manifest.json', json.dumps(manifest, indent=2))
sys.stdout.buffer.write(archive.getvalue())
'''

def main():
    dest = Path('/home/pierce/Documents/research/E3DQA/worldexplorer-framing-pilot/round2/runs/t_e4315600-5090')
    assert not dest.exists(), 'Never overwrite collected result'
    result = subprocess.run(['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','pierce@140.113.214.34','python3','-'],input=REMOTE.encode(),capture_output=True,timeout=300)
    result.check_returncode()
    with zipfile.ZipFile(io.BytesIO(result.stdout)) as z:
        assert z.testzip() is None
        manifest = json.loads(z.read('transfer-manifest.json'))
        assert set(z.namelist()) == set(manifest)|{'transfer-manifest.json'}
        dest.mkdir(parents=True)
        for name,spec in manifest.items():
            p = PurePosixPath(name)
            assert not p.is_absolute() and '..' not in p.parts
            data = z.read(name)
            assert len(data) == spec['bytes'] and hashlib.sha256(data).hexdigest() == spec['sha256']
            target = dest/name
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(data)
        (dest/'transfer-manifest.json').write_bytes(z.read('transfer-manifest.json'))
    for name,spec in manifest.items():
        assert (dest/name).stat().st_size == spec['bytes']
        assert hashlib.sha256((dest/name).read_bytes()).hexdigest() == spec['sha256']
    report = dict(status='PASS',files=len(manifest),bytes=sum(x['bytes'] for x in manifest.values()),all_source_destination_sizes_and_sha256_match=True)
    (dest/'transfer-verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__ == '__main__': main()

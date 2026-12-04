"""Copy only the completed small pilot output via SSH, verify every byte locally."""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import zipfile

REMOTE = '''import hashlib, io, json, sys, zipfile
from pathlib import Path
root = Path('/mnt/NAS/E3DQA_project/test/WorldExplorer/framing-pilot/t_bc3ecc21')
assert json.loads((root/'receipt.json').read_text())['status'] == 'PASS'
assert json.loads((root/'independent-verification.json').read_text())['status'] == 'PASS'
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
 z.writestr('transfer-manifest.json', json.dumps(manifest, indent=2)+'\\n')
sys.stdout.buffer.write(archive.getvalue())
'''


def main():
    destination = Path('/home/pierce/Documents/research/E3DQA/worldexplorer-framing-pilot/runs/t_bc3ecc21-5090')
    assert not destination.exists(), 'Existing local run; inspect, never overwrite'
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                             '-o', 'StrictHostKeyChecking=yes', 'pierce@140.113.214.34',
                             'python3', '-'], input=REMOTE.encode(), capture_output=True, timeout=300)
    if result.returncode:
        print('COLLECTION_FAILED', result.returncode)
        raise SystemExit(2)
    with zipfile.ZipFile(io.BytesIO(result.stdout)) as archive:
        manifest = json.loads(archive.read('transfer-manifest.json'))
        assert set(archive.namelist()) == set(manifest) | {'transfer-manifest.json'}
        assert len(archive.namelist()) == len(set(archive.namelist()))
        verified = {}
        for name, spec in manifest.items():
            path = PurePosixPath(name)
            assert not path.is_absolute() and '..' not in path.parts
            data = archive.read(name)
            assert len(data) == spec['bytes'] and hashlib.sha256(data).hexdigest() == spec['sha256']
            verified[name] = data
        destination.mkdir(parents=True)
        for name, data in verified.items():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        (destination / 'transfer-manifest.json').write_bytes(archive.read('transfer-manifest.json'))
    # Read destination bytes independently after writing.
    assert all(hashlib.sha256((destination / name).read_bytes()).hexdigest() == spec['sha256']
               and (destination / name).stat().st_size == spec['bytes'] for name, spec in manifest.items())
    report = {'status': 'PASS', 'destination': str(destination), 'files': len(manifest),
              'bytes': sum(x['bytes'] for x in manifest.values()), 'all_source_destination_hashes_match': True}
    (destination / 'transfer-verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

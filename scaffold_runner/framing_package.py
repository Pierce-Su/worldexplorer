"""Package verified small outputs for review; never include environments/weights."""
import hashlib
import json
from pathlib import Path
import zipfile

root = Path('/home/pierce/Documents/research/E3DQA/worldexplorer-framing-pilot/runs/t_bc3ecc21-5090')
manifest = json.loads((root / 'transfer-manifest.json').read_text())
assert all(hashlib.sha256((root / name).read_bytes()).hexdigest() == spec['sha256']
           and (root / name).stat().st_size == spec['bytes'] for name, spec in manifest.items())
assert json.loads((root / 'independent-verification.json').read_text())['image_count'] == 8
assert (root / 'visual-assessment.zh-TW.md').is_file()
archive = root.parent / 't_bc3ecc21-5090-results.zip'
assert not archive.exists(), 'Do not overwrite an earlier package'
files = [p for p in sorted(root.rglob('*')) if p.is_file()]
assert sum(p.stat().st_size for p in files) < 25 * 1024 * 1024
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for p in files:
        assert not p.is_symlink()
        z.write(p, str(p.relative_to(root)))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert set(z.namelist()) == {str(p.relative_to(root)) for p in files}
    assert all(hashlib.sha256(z.read(str(p.relative_to(root)))).digest() == hashlib.sha256(p.read_bytes()).digest() for p in files)
print(json.dumps({'status': 'PASS', 'archive': str(archive), 'files': len(files),
                  'bytes': archive.stat().st_size, 'sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
                  'raw_arm_pngs': sum(1 for p in files if p.suffix == '.png' and p.parts[len(root.parts)] in ['A', 'B'])}, indent=2))

"""Package only this run and verify CRC and every archived member."""
import hashlib
import json
from pathlib import Path
import zipfile
ROOT=Path('/home/pierce/Documents/research/E3DQA/worldexplorer-framing-pilot/round4/runs/t_9765d50e-5090')
TARGET=ROOT.parent/'t_9765d50e-5090-results.zip'
assert not TARGET.exists()
files={str(p.relative_to(ROOT)):p for p in ROOT.rglob('*') if p.is_file()}
with zipfile.ZipFile(TARGET,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for name,p in sorted(files.items()): z.write(p,name)
with zipfile.ZipFile(TARGET) as z:
    assert z.testzip() is None
    assert set(z.namelist())==set(files)
    for name,p in files.items():
        assert z.read(name)==p.read_bytes()
report=dict(status='PASS',path=str(TARGET),members=len(files),bytes=TARGET.stat().st_size,sha256=hashlib.sha256(TARGET.read_bytes()).hexdigest(),crc_and_all_members_match=True)
(ROOT/'package-verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

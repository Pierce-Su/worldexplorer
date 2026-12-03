"""Snapshot published retrieval tools; seal/verify the local backup without network."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from PIL import Image
from preserve import ROOT, HERE, immutable, sha

REPO = HERE.parents[1]


def verify_inventory(rows):
    for row in rows:
        p = ROOT/row['path']
        assert p.is_file() and not p.is_symlink(), p
        assert p.stat().st_size == row['size'] and sha(p) == row['sha256'], p


def seal():
    revision = subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
    rel = str(HERE.relative_to(REPO))
    names = subprocess.check_output(['git','-C',str(REPO),'ls-tree','-r','--name-only',revision,'--',rel],text=True).splitlines()
    assert names
    for name in names:
        raw = subprocess.check_output(['git','-C',str(REPO),'show',revision+':'+name])
        immutable(ROOT/'provenance/preservation-tools'/Path(name).name,raw)
    immutable(ROOT/'proof/published-tools.json',(json.dumps(dict(repository='https://github.com/Pierce-Su/worldexplorer',branch='preserve-t_94368a19',commit=revision,files=names),indent=2)+'\n').encode())
    source = json.loads((ROOT/'proof/source-manifest.json').read_text())
    originals = {r['path'] for r in source['files']}
    # Deliberately print filenames/counts only, never matched secret strings.
    for p in (ROOT/'provenance').rglob('*'):
        if p.is_file() and p.suffix in {'.log','.py','.json','.jsonl','.txt'}:
            if re.search(rb'(?<![A-Za-z0-9])(?:hf_[A-Za-z0-9]{25,}|gh[pousr]_[A-Za-z0-9]{30,}|-----BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY-----)',p.read_bytes()):
                raise ValueError('Potential credential in '+str(p.relative_to(ROOT)))
    exclude = {'proof/derived-manifest.json','proof/SHA256SUMS'}
    rows=[]
    for p in sorted(ROOT.rglob('*')):
        if p.is_file() and str(p.relative_to(ROOT)) not in originals | exclude:
            rows.append(dict(path=str(p.relative_to(ROOT)),size=p.stat().st_size,sha256=sha(p)))
    immutable(ROOT/'proof/derived-manifest.json',(json.dumps(rows,indent=2)+'\n').encode())
    sums = ''.join(sha(ROOT/name)+'  '+name+'\n' for name in ['proof/source-manifest.json','proof/local-verification.json','proof/code-snapshot.json','proof/offline-links.json','proof/transfer-notes.json','proof/published-tools.json','proof/derived-manifest.json','README.md','review/index.html','review/view-mapping.json','review/basic-flags.json'])
    immutable(ROOT/'proof/SHA256SUMS',sums.encode())
    print(sums,end='')


def verify():
    for phase in ['first', 'batch']:
        receipt = json.loads((ROOT/f'provenance/deploy-t_fbdb447d/{phase}.exit.json').read_text())
        assert receipt['exit_code'] == 0
        assert receipt['driver_sha256'] == sha(ROOT/'provenance/deploy-t_fbdb447d/run_scaffold.py')
    assert sha(ROOT/'provenance/deploy-t_fbdb447d/models-verified.json') == '5d173c33f8371335afc77bb30b7cbf9ab3cae17fe45e8b2f25a4873b9db0d223'
    source = json.loads((ROOT/'proof/source-manifest.json').read_text())
    derived = json.loads((ROOT/'proof/derived-manifest.json').read_text())
    verify_inventory(source['files']); verify_inventory(derived)
    for line in (ROOT/'proof/SHA256SUMS').read_text().splitlines():
        digest,name=line.split('  ',1)
        assert sha(ROOT/name)==digest,name
    finals = list((ROOT/'WorldExplorer/photorealistic').glob('index_*/stage_1_scaffold/final/*.png'))
    assert len(finals)==560
    for p in finals:
        with Image.open(p) as im:
            im.load(); assert im.size==(576,576) and im.format=='PNG'
    sheets = list((ROOT/'review').glob('index_*-8view.jpg'))
    assert len(sheets) == 70
    for p in sheets:
        with Image.open(p) as im:
            im.load(); assert im.size == (1152,624) and im.format == 'JPEG'
    known={r['path'] for r in source['files']}|{r['path'] for r in derived}|{'proof/derived-manifest.json','proof/SHA256SUMS'}
    actual={str(p.relative_to(ROOT)) for p in ROOT.rglob('*') if p.is_file()}
    assert known==actual,dict(extra=sorted(actual-known),missing=sorted(known-actual))
    print(json.dumps(dict(originals_rehashed=len(source['files']),derived_rehashed=len(derived),finals_redecoded=len(finals),all_files_accounted_for=len(known),checksums='PASS',credential_pattern_scan='PASS at seal; no secrets printed')))


if __name__=='__main__':
    if sys.argv[1:] == ['verify']:
        verify()
    elif sys.argv[1:] == ['seal']:
        seal(); verify()
    else:
        raise SystemExit('Use seal or verify (local-only, no network)')

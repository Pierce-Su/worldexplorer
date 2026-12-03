"""Resumable CPU-only retrieval. Never replaces differing local originals."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path('/home/pierce/Documents/research/E3DQA/worldexplorer-results')
HERE = Path(__file__).resolve().parent
WRAPPER = ['/home/pierce/vast-ssh-workflow/vast-ssh', '--config', '/home/pierce/.config/vast-ssh/config.json', '--non-interactive', '--id', '63672035', '--', '/usr/bin/python3', '-']


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def immutable(p, raw):
    for ancestor in [p, *p.parents]:
        if ancestor.is_symlink():
            raise ValueError('Refuse symlink destination: ' + str(ancestor))
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        if p.read_bytes() != raw:
            raise ValueError('Refuse differing bytes: ' + str(p))
    else:
        with p.open('xb') as f:
            f.write(raw)


def remote(mode, group=None):
    source = (HERE / 'remote_inventory.py').read_bytes()
    # Canonical wrapper deliberately uses DEVNULL for noninteractive stdin.
    # Pass this reviewed CPU-only helper as the remote interpreter program.
    args = WRAPPER[:-1] + ['-c', source.decode(), mode] + ([group] if group is not None else [])
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=1800)
    if result.returncode:
        raise RuntimeError(f'wrapper exit {result.returncode}; mode={mode}; stderr={result.stderr[-1000:]!r}')
    return result.stdout


def framed(raw, kind):
    begin = ('PRESERVE_' + kind + '_BEGIN\n').encode()
    end = ('PRESERVE_' + kind + '_END').encode()
    if raw.count(begin) != 1 or raw.count(end) != 1:
        raise ValueError('Missing/duplicate framing (banner contamination?)')
    return raw.split(begin, 1)[1].split(end, 1)[0]


def inventory():
    raw = framed(remote('inventory'), 'JSON')
    data = json.loads(raw)
    assert data['instance'] == '63672035'
    assert len({e['path'] for e in data['files']}) == len(data['files'])
    for e in data['files']:
        p = Path(e['path'])
        assert not p.is_absolute() and '..' not in p.parts
    required = sum(e['size'] for e in data['files'])
    free = shutil.disk_usage(ROOT.parent).free
    assert free > required * 3, (free, required)
    immutable(ROOT / 'proof/source-manifest.json', raw)
    print(json.dumps(dict(files=len(data['files']), bytes=required, free_bytes=free, manifest_sha256=hashlib.sha256(raw).hexdigest())), flush=True)


def transfer(group):
    data = json.loads((ROOT / 'proof/source-manifest.json').read_text())
    groups = sorted({e['path'].split('/')[2] for e in data['files'] if e['path'].startswith('WorldExplorer/') and e['path'].split('/')[2].startswith('index_')})
    if group == 'meta':
        selected = set()
    elif ':' in group:
        start, stop = map(int, group.split(':'))
        if not 0 <= start < stop <= len(groups):
            raise ValueError('Invalid group range')
        selected = set(groups[start:stop])
    else:
        selected = set(groups[int(group)*10:(int(group)+1)*10])
    rows = [e for e in data['files'] if (e['path'].split('/')[2] in selected if e['path'].startswith('WorldExplorer/') else False)] if group != 'meta' else [e for e in data['files'] if not (e['path'].startswith('WorldExplorer/') and e['path'].split('/')[2].startswith('index_'))]
    if rows and all((ROOT/e['path']).is_file() and (ROOT/e['path']).stat().st_size == e['size'] and sha(ROOT/e['path']) == e['sha256'] for e in rows):
        print('Already verified group ' + group, flush=True)
        return
    payload = base64.b64decode(b''.join(framed(remote('archive', group), 'BASE64').split()), validate=True)
    expected = {e['path']: e for e in rows}
    with tarfile.open(fileobj=io.BytesIO(payload), mode='r:gz') as tar:
        members = tar.getmembers()
        assert len(members) == len(expected) and {m.name for m in members} == set(expected)
        for member in members:
            assert member.isfile()
            e = expected[member.name]
            f = tar.extractfile(member)
            assert f is not None
            raw = f.read()
            assert len(raw) == e['size'] and hashlib.sha256(raw).hexdigest() == e['sha256'], member.name
            immutable(ROOT / member.name, raw)
    immutable(ROOT / ('proof/transfer-group-' + group + '.json'), (json.dumps(dict(group=group, files=len(rows), verified=True))+'\n').encode())
    print('Verified group ' + group + ': ' + str(len(rows)) + ' originals', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['inventory', 'transfer'])
    parser.add_argument('group', nargs='?')
    args = parser.parse_args()
    if args.mode == 'inventory':
        inventory()
    else:
        transfer(args.group)

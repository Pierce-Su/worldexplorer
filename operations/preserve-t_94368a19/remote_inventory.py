"""CPU-only allowlisted preservation endpoint; canonical wrapper program argv."""
import base64
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import tempfile

OUT = Path('/workspace/outputs/WorldExplorer/photorealistic')
DEPLOY = Path('/workspace/deploy-t_fbdb447d')
PROMPT = Path('/workspace/inputs/worldexplorer_photorealistic70_four_directions.v1.json')
PROOF = Path('/workspace/preserve-t_94368a19')


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def inventory():
    entries = []
    def add(p, local):
        if p.is_symlink() or not p.is_file():
            raise ValueError('Not a regular original: ' + str(p))
        entries.append(dict(remote=str(p), path=local, size=p.stat().st_size, sha256=digest(p)))
    for p in sorted(OUT.rglob('*')):
        if p.is_symlink():
            raise ValueError('Symlink in output: ' + str(p))
        if p.is_file():
            add(p, 'WorldExplorer/photorealistic/' + p.relative_to(OUT).as_posix())
    for p in sorted(DEPLOY.iterdir()):
        if p.is_file() and not p.is_symlink() and p.suffix in {'.py', '.json', '.jsonl', '.log', '.png'}:
            add(p, 'provenance/deploy-t_fbdb447d/' + p.name)
    add(PROMPT, 'provenance/inputs/' + PROMPT.name)
    return dict(instance='63672035', excluded=['weights', 'venv', 'HF credentials', 'curated source-image bulk', 'deploy/pytorch3d build tree', 'pid and lock files'], files=entries)


def main(mode: str, group: str = ''):
    PROOF.mkdir(exist_ok=True)
    manifest = PROOF / 'source-manifest.json'
    if mode == 'inventory':
        data = inventory()
        raw = (json.dumps(data, indent=2) + '\n').encode()
        if manifest.exists() and manifest.read_bytes() != raw:
            raise ValueError('Existing source inventory differs; refusing overwrite')
        if not manifest.exists():
            manifest.write_bytes(raw)
        print('PRESERVE_JSON_BEGIN')
        print(raw.decode(), end='')
        print('PRESERVE_JSON_END')
    elif mode == 'archive':
        data = json.loads(manifest.read_text())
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
        if not rows:
            raise ValueError('Empty group')
        with tempfile.TemporaryFile(dir=PROOF) as f:
            with tarfile.open(fileobj=f, mode='w:gz') as tar:
                for e in rows:
                    p = Path(e['remote'])
                    if p.stat().st_size != e['size'] or digest(p) != e['sha256']:
                        raise ValueError('Source changed: ' + str(p))
                    tar.add(p, arcname=e['path'], recursive=False)
            f.seek(0)
            print('PRESERVE_BASE64_BEGIN', flush=True)
            base64.encode(f, sys.stdout.buffer)
            print('PRESERVE_BASE64_END', flush=True)
    else:
        raise ValueError(mode)


if __name__ == '__main__':
    main(*sys.argv[1:])

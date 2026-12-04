"""Pinned diffusers components only; authenticated probe without secret output."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from huggingface_hub import hf_hub_download, get_hf_file_metadata, hf_hub_url, get_token
from huggingface_hub import constants


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pilot', required=True)
    p.add_argument('--report', required=True)
    p.add_argument('--probe-only', action='store_true')
    args = p.parse_args()
    c = json.loads(Path(args.pilot).read_text())['fixed']
    report = {'revision': c['revision'], 'repo': c['model_id'], 'files': [],
              'hf_home': constants.HF_HOME, 'hf_hub_cache': constants.HF_HUB_CACHE,
              'token_available': bool(get_token()), 'status': 'probing'}
    out = Path(args.report)
    def save():
        out.write_text(json.dumps(report, indent=2) + '\n')
    save()
    try:
        get_hf_file_metadata(hf_hub_url(c['model_id'], 'transformer/diffusion_pytorch_model-00001-of-00003.safetensors', revision=c['revision']), token=get_token())
        report['access'] = 'PASS'
        save()
        if args.probe_only:
            return
        # Skip alternate monolithic checkpoints, documentation and preview imagery.
        names = [n for n in c['model_file_sha256'] if '/' in n or n == 'model_index.json']
        for name in names:
            started = time.monotonic()
            path = hf_hub_download(c['model_id'], name, revision=c['revision'])
            actual = sha(path)
            assert actual == c['model_file_sha256'][name], 'model digest mismatch: ' + name
            report['files'].append({'name': name, 'path': path, 'sha256': actual, 'bytes': Path(path).stat().st_size, 'seconds': time.monotonic() - started})
            report['status'] = 'downloading_and_hashing'
            save()
            print('VERIFIED', name, flush=True)
        snapshot = Path(report['files'][0]['path']).parent
        report['snapshot'] = str(snapshot)
        for index in snapshot.glob('*/*.index.json'):
            shards = set(json.loads(index.read_text())['weight_map'].values())
            assert all((index.parent / shard).is_file() for shard in shards)
        report['status'] = 'PASS'
        save()
    except Exception as exc:
        # Never print exception URLs/headers, which may contain signed credentials.
        response = getattr(exc, 'response', None)
        report['status'] = 'FAILED'
        report['error_class'] = type(exc).__name__
        report['http_status'] = getattr(response, 'status_code', None)
        save()
        print('MODEL_PREP_FAILED', report['error_class'], report['http_status'], flush=True)
        raise SystemExit(2)


if __name__ == '__main__':
    main()

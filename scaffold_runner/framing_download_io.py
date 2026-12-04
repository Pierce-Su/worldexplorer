"""Bounded task-owned download I/O diagnostic, no log messages or URLs."""
from pathlib import Path
import json
import time
import re

root = Path('/mnt/NAS/E3DQA_project/E3DQA_generation_methods')
report = {'observed_epoch': time.time(), 'proc': {}, 'partial': [], 'xet_log_metadata': []}
for pid in [1376996, 1379607]:
    p = Path('/proc') / str(pid)
    if p.exists():
        report['proc'][pid] = {n: (p / n).read_text() for n in ['io', 'wchan']}
        report['proc'][pid]['threads'] = len(list((p / 'task').iterdir()))
for p in (root / '.models/huggingface/hub/models--black-forest-labs--FLUX.1-dev/blobs').glob('*.incomplete'):
    s = p.stat()
    report['partial'].append(dict(name=p.name, size=s.st_size, blocks=s.st_blocks, mtime=s.st_mtime))
for p in (root / '.cache/worldexplorer-5090/huggingface/xet/logs').glob('*.log'):
    s = p.stat()
    sample = p.read_text(errors='replace')[-200000:]
    lowered = sample.lower()
    messages = []
    for line in sample.splitlines()[-20:]:
        try:
            entry = json.loads(line)
            msg = str(entry.get('fields', {}).get('message', ''))
            # Return only a known-safe event classification, never arbitrary log text.
            safe_message = '[auth-related event omitted]' if any(w in msg.lower() for w in ['token', 'auth', 'signature', 'credential']) else re.sub(r'[A-Za-z0-9_+/=-]{24,}', '[identifier]', re.sub(r'https?://\S+', '[URL omitted]', msg))[:500]
            messages.append({'level': entry.get('level'), 'safe_message': safe_message, 'field_keys': list(entry.get('fields', {})),
                             'event_flags': [word for word in ['connect', 'request', 'response', 'download', 'range', 'retry', 'complete', 'idle', 'pool', 'timeout', 'error'] if word in msg.lower()]})
        except ValueError:
            pass
    report['xet_log_metadata'].append(dict(name=p.name, size=s.st_size, mtime=s.st_mtime, last_events=messages,
        diagnostic_term_counts={term: lowered.count(term) for term in ['error', 'warn', 'retry', 'timeout', '403', '401', 'connection', 'no space', 'quota']}))
print(json.dumps(report, indent=2))

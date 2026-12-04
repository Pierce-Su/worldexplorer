"""One-shot task-owned Xet -> standard HTTP recovery; preserves all model assets."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path('/mnt/NAS/E3DQA_project/E3DQA_generation_methods')
TASK = ROOT / '.cache/worldexplorer-5090/t_bc3ecc21'
pid = 1379607
proc = Path('/proc') / str(pid)
assert proc.stat().st_uid == os.getuid(), 'Refuse non-owned PID'
argv = (proc / 'cmdline').read_bytes().split(b'\0')
assert argv[0] == str(ROOT / '.environments/worldexplorer-5090/bin/python').encode()
assert b'scaffold_runner/framing_model.py' in argv
assert str(TASK / 'model.json').encode() in argv
assert not (TASK / 'http-recovery.json').exists(), 'One-shot recovery already attempted'
report = {'stopped_pid': pid, 'old_report': str(TASK / 'model.json'),
          'new_report': str(TASK / 'model-http.json'), 'epoch': time.time(),
          'reason': 'Xet connection struggling with stalled next partial; standard HTTP same revision/cache; no deletion or forced download'}
(TASK / 'http-recovery.json').write_text(json.dumps(report, indent=2))
os.kill(pid, signal.SIGTERM)
for _ in range(60):
    if not proc.exists() or (proc / 'stat').read_text().split()[2] == 'Z':
        break
    time.sleep(0.5)
else:
    raise RuntimeError('Old downloader still live; refuse duplicate')
# Give the original setup shell its chance to record the real exit code.
for _ in range(20):
    if (TASK / 'setup.exit').exists():
        break
    time.sleep(0.5)
assert (TASK / 'setup.exit').exists(), 'Original shell completion not established'
command = 'source scaffold_runner/framing_nas_env.sh; export HF_HUB_DISABLE_XET=1; trap \'rc=$?; printf "%s\\n" "$rc" > "$WE_CACHE/t_bc3ecc21/model-http.exit"\' EXIT; timeout 7200 "$WE_ENV/bin/python" scaffold_runner/framing_model.py --pilot scaffold_runner/fixtures/framing0340.json --report "$WE_CACHE/t_bc3ecc21/model-http.json"'
with (TASK / 'model-http.log').open('xb') as log:
    child = subprocess.Popen(['bash', '-c', command], cwd=ROOT / 'WorldExplorer',
                             stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
report['new_driver_pid'] = child.pid
(TASK / 'http-recovery.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))

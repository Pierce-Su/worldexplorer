"""Run and persist real CPU evidence; never load model libraries."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

parser=argparse.ArgumentParser()
parser.add_argument('--input',required=True)
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
evidence=root/'evidence'; evidence.mkdir(exist_ok=True)

def run(command):
    p=subprocess.run(command,cwd=root,text=True,capture_output=True)
    if p.returncode: raise RuntimeError(f'{command}: exit {p.returncode}\n{p.stdout}\n{p.stderr}')
    return p

tests=run([sys.executable,'-m','unittest','discover','-s','tests','-v'])
(evidence/'tests.txt').write_text(tests.stdout+tests.stderr)
help_result=run([sys.executable,'-m','scaffold','--help'])
(evidence/'help.txt').write_text(help_result.stdout)
source=Path(args.input).resolve(); source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
assert source_hash=='9430487a831c93e7ffe14d14175b3c26f6373602ed771017a56897a29e1d6bd6'
plans=[]
with tempfile.TemporaryDirectory() as temp:
    forbidden=Path(temp)/'plan-must-not-create'
    for selection,expected in (([],70),(['--scene','0','--scene','501'],2)):
        command=[sys.executable,'-m','scaffold','plan','--input',str(source),'--output',str(forbidden),'--flux','/not-a-model',*selection]
        p=run(command); plan=json.loads(p.stdout)
        assert plan['scene_count']==len(plan['scenes'])==expected
        if selection: assert [s['source_index'] for s in plan['scenes']]==[0,501]
        assert not forbidden.exists()
        assert plan['selected_stages']==['scaffold']
        for scene in plan['scenes']:
            stages=plan['layout'][str(scene['source_index'])]
            assert len(stages)==6
            assert stages[0]['output'].endswith(f"WorldExplorer/photorealistic/index_{scene['source_index']:04}/stage_1_scaffold")
        (evidence/('plan-0-501.json' if selection else 'plan-70.json')).write_text(json.dumps({'scene_count':plan['scene_count'],'layout':plan['layout']},indent=2))
        plans.append({'command':command,'exit_code':0,'scene_count':plan['scene_count'],
                      'scene_ids':[s['source_index'] for s in plan['scenes']],
                      'code_identity':plan['code_identity'],'stdout_sha256':hashlib.sha256(p.stdout.encode()).hexdigest(),
                      'output_directory_created':False})
summary={'python':sys.version,'platform':platform.platform(),'pillow':importlib.metadata.version('Pillow'),
         'source_sha256':source_hash,'tests_exit_code':tests.returncode,'tests_summary':tests.stderr.strip().splitlines()[-4:],
         'help_exit_code':help_result.returncode,'plans':plans,'gpu_tested':False,
         'limits':'CPU PNG fixture orchestration and real production methods with test-only doubles; no actual model import/CUDA/geometry inference/visual quality claim'}
summary['baseline_tests']=26
summary['current_tests']=int(re.search(r'Ran (\d+) tests',tests.stderr)[1])
summary['added_tests']=summary['current_tests']-summary['baseline_tests']
(evidence/'cpu-validation.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(tests.stderr)
print(json.dumps(summary,ensure_ascii=False,indent=2))

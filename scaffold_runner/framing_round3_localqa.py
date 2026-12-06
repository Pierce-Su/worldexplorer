"""Read-only historical audit and C validation; build native ABC display and receipt."""
import hashlib
import html
import json
from pathlib import Path
from PIL import Image, ImageDraw
from framing_verify import verify

BASE=Path('/home/pierce/Documents/research/E3DQA/worldexplorer-framing-pilot/round3')
ROOT=BASE/'runs/t_c5281d36-5090'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def audit_history():
    before=json.loads((BASE/'source-hashes-before.json').read_text())
    assert all(sha(p)==h for p,h in before.items())
    print('Historical files unchanged:',len(before))
    return len(before)

def main():
    history=audit_history()
    mechanical=verify(ROOT,ROOT/'pilot.json')
    c=json.loads((ROOT/'pilot.json').read_text())
    scene=c['scenes'][0]
    calls=[json.loads(x) for x in (ROOT/'calls.jsonl').read_text().splitlines()]
    reference=scene['round2_initial_noise_sha256']
    assert {x['initial_packed_latents']['sha256'] for x in calls}=={reference}
    assert {tuple(x['initial_packed_latents']['shape']) for x in calls}=={(1,1296,64)}
    panel=Image.new('RGB',(2304,1824),'white'); draw=ImageDraw.Draw(panel)
    images=[]
    for row,arm in enumerate(['A','B','C']):
        for col,view in enumerate(scene['arms']):
            path=(ROOT/calls[col]['output']) if arm=='C' else Path(view['historical_references'][arm])
            with Image.open(path) as im:
                im.load(); assert im.size==(576,576) and im.format=='PNG'; rgb=im.convert('RGB')
            x,y=576*col,608*row
            panel.paste(rgb,(x,y+32))
            draw.text((x+8,y+9),f'{arm} {"NEW round3" if arm=="C" else "HISTORICAL round2"} / {view["direction"]}',fill='black')
            assert panel.crop((x,y+32,x+576,y+608)).tobytes()==rgb.tobytes()
            images.append(dict(arm=arm,direction=view['direction'],path=str(path),sha256=sha(path)))
    panel.save(ROOT/'comparison-ABC-historical-new.png')
    text=['<!doctype html><meta charset="utf-8"><title>0003 ABC</title><style>body{font:18px sans-serif;max-width:1400px;margin:24px auto}img{max-width:100%}pre{white-space:pre-wrap}</style><h1>0003: historical A/B vs new C</h1><p>A/B: 2026-12-04; C: 2026-12-06. Semantic expansion, not single-word causal or shared-3D proof.</p><img src="comparison-ABC-historical-new.png">']
    for view,call in zip(scene['arms'],calls):
        text.append('<h2>C '+view['direction']+'</h2><pre>'+html.escape(view['C_effective_prompt'])+'</pre><img width="576" src="'+call['output']+'">')
    (ROOT/'index.html').write_text('\n'.join(text))
    receipt=json.loads((ROOT/'receipt.json').read_text())
    report=dict(status='PASS',new_images=4,historical_images=8,historical_protected_files_unchanged=history,actual_noise_sha256=reference,noise_equals_round2=True,images=images,mechanical=mechanical,code_commit=receipt['code_commit'],versions=receipt['versions'],runner_seconds=receipt['total_seconds'],call_seconds=sum(x['seconds'] for x in calls),load_seconds=receipt['load_seconds'],clip77_warnings=(ROOT/'provenance/driver.log').read_text().count('The following part of your input was truncated because CLIP'),limitations=['Historical AB and new C generated on different dates; actual versions recorded.','Bundled semantic expansion, not single-word causality.','No shared3D/convex/orbit/traversability proof.'])
    (ROOT/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('images','mechanical')},indent=2))

if __name__=='__main__': main()

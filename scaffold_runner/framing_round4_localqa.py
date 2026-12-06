"""D exact output verification and native historical C/new D comparison."""
import hashlib
import html
import json
from pathlib import Path
from PIL import Image, ImageDraw
from framing_verify import verify
BASE=Path('/home/pierce/Documents/research/E3DQA/worldexplorer-framing-pilot/round4')
ROOT=BASE/'runs/t_9765d50e-5090'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    before=json.loads((BASE/'source-hashes-before.json').read_text())
    assert all(sha(p)==h for p,h in before.items())
    mechanical=verify(ROOT,ROOT/'pilot.json')
    c=json.loads((ROOT/'pilot.json').read_text()); scene=c['scenes'][0]
    calls=[json.loads(x) for x in (ROOT/'calls.jsonl').read_text().splitlines()]
    reference=scene['round2_initial_noise_sha256']
    assert {x['initial_packed_latents']['sha256'] for x in calls}=={reference}
    assert {tuple(x['initial_packed_latents']['shape']) for x in calls}=={(1,1296,64)}
    panel=Image.new('RGB',(2304,1216),'white'); draw=ImageDraw.Draw(panel); images=[]
    for row,arm in enumerate(['C','D']):
        for col,view in enumerate(scene['arms']):
            path=ROOT/calls[col]['output'] if arm=='D' else Path(view['historical_references']['C'])
            with Image.open(path) as im:
                im.load(); assert im.size==(576,576) and im.format=='PNG'; rgb=im.convert('RGB')
            x,y=576*col,608*row; panel.paste(rgb,(x,y+32))
            draw.text((x+8,y+9),f'{arm} {"NEW round4" if arm=="D" else "HISTORICAL round3"} / {view["direction"]}',fill='black')
            assert panel.crop((x,y+32,x+576,y+608)).tobytes()==rgb.tobytes()
            images.append(dict(arm=arm,direction=view['direction'],path=str(path),sha256=sha(path)))
    panel.save(ROOT/'comparison-CD-historical-new.png')
    text=['<!doctype html><meta charset="utf-8"><title>0003 C/D</title><style>body{font:18px sans-serif;max-width:1400px;margin:24px auto}img{max-width:100%}pre{white-space:pre-wrap}</style><h1>0003 historical C / new D</h1><p>NWSE. C historical round3; D new round4. Bundled deletion of four edge-link sentences. Text-only, no calibrated FOV or shared 3D proof.</p><img src="comparison-CD-historical-new.png">']
    prompts={}
    for view,call in zip(scene['arms'],calls):
        prompts[view['direction']]=view['D_effective_prompt']
        text.append('<h2>D '+view['direction']+'</h2><pre>'+html.escape(view['D_effective_prompt'])+'</pre><img width="576" src="'+call['output']+'">')
    (ROOT/'index.html').write_text('\n'.join(text))
    (ROOT/'D-prompts.json').write_text(json.dumps(prompts,indent=2)+'\n')
    receipt=json.loads((ROOT/'receipt.json').read_text());log=(ROOT/'provenance/driver.log').read_text()
    report=dict(status='PASS',new_images=4,historical_images=4,historical_protected_files_unchanged=len(before),actual_noise_sha256=reference,noise_equals_round2_and_C=True,images=images,mechanical=mechanical,code_commit=receipt['code_commit'],versions=receipt['versions'],runner_seconds=receipt['total_seconds'],call_seconds=sum(x['seconds'] for x in calls),constructor_hooks_seconds=receipt['load_seconds'],clip77_warnings=log.count('The following part of your input was truncated because CLIP'),token_length_warnings=log.count('Token indices sequence length'),limitations=['C historical / D new, no C rerun.','Four deleted sentences are a bundle, not single-word causality; one scene/seed.','No calibrated T2I FOV/shared3D/convex/orbit/traversability proof.','Constructor hook timing is lazy and not full weight I/O; runner includes CPU hashing/import/preflight.'])
    (ROOT/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('images','mechanical')},indent=2))
if __name__=='__main__': main()

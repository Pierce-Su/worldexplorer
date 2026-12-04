"""Post-collection verification and native pairs, not a visual quality classifier."""
import json
from pathlib import Path
from PIL import Image
from framing_verify import verify
from framing_four import digest

root = Path('/home/pierce/Documents/research/E3DQA/worldexplorer-framing-pilot/round2/runs/t_e4315600-5090')
pilot = root/'pilot.json'
report = verify(root,pilot)
c = json.loads(pilot.read_text())
records = [json.loads(x) for x in (root/'calls.jsonl').read_text().splitlines()]
summary = []
with Image.open(root/'comparison-Anew-Bnew.png') as sheet:
    sheet.load()
    for i,scene in enumerate(c['scenes']):
        index=scene['source_index']
        panel=sheet.crop((0,i*1216,2304,(i+1)*1216))
        panel.save(root/f'comparison-index_{index:04}.png')
        for j,view in enumerate(scene['arms']):
            pair=Image.new('RGB',(1152,576))
            for k,arm in enumerate(('A','B')):
                path=root/arm/f'photorealistic/index_{index:04}/stage_1_scaffold/four/{view["position"]:03}.png'
                with Image.open(path) as im:
                    im.load(); pair.paste(im.convert('RGB'),(k*576,0))
            pair.save(root/f'pair-index_{index:04}-{view["direction"]}.png')
        rs=[r for r in records if r['source_index']==index]
        noise={r['initial_packed_latents']['sha256'] for r in rs}
        assert len(noise)==1 and len(rs)==8
        summary.append(dict(source_index=index,seed=scene['actual_four_seed'],noise_sha256=next(iter(noise)),calls_seconds=sum(r['seconds'] for r in rs)))
assert len({x['noise_sha256'] for x in summary})==3
receipt=json.loads((root/'receipt.json').read_text())
report.update(scene_summary=summary,all_retained_images=24,driver_exit=int((root/'provenance/driver.exit').read_text()),code_commit=receipt['code_commit'],pilot_sha256=digest(pilot.read_bytes()))
assert report['driver_exit']==0
(root/'results.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='images'},indent=2))

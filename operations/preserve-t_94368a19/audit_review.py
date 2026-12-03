"""Verify preserved originals, historical receipts, and build static offline review materials."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import html
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import subprocess
import sys
from urllib.parse import unquote, urlsplit

from PIL import Image, ImageDraw, ImageStat
from preserve import ROOT, HERE, immutable, sha

PROMPT_SHA = '9430487a831c93e7ffe14d14175b3c26f6373602ed771017a56897a29e1d6bd6'
LABELS = ['N', 'NW (N/W)', 'W', 'SW (W/S)', 'S', 'SE (S/E)', 'E', 'NE (E/N)']
REPO = HERE.parents[1]


def save_json(path, data):
    immutable(path, (json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode())


def audit():
    manifest_path = ROOT / 'proof/source-manifest.json'
    source = json.loads(manifest_path.read_text())
    observed = {}
    for row in source['files']:
        p = ROOT / row['path']
        assert p.is_file() and not p.is_symlink(), p
        assert p.stat().st_size == row['size'], p
        actual = sha(p)
        assert actual == row['sha256'], p
        observed[row['path']] = actual
    for name in ['final-evidence.json', 'summary.json', 'worldexplorer70-verification.zip']:
        original = Path('/home/pierce/.hermes/kanban/attachments/t_fbdb447d') / name
        immutable(ROOT / 'provenance/prior-verification' / name, original.read_bytes())
    prior = json.loads((ROOT / 'provenance/prior-verification/final-evidence.json').read_text())
    assert sha(ROOT / 'provenance/prior-verification/final-evidence.json') == 'ba9c9e6a62aa63014c25664aa7c9cc2b8d92eb4dd13a36cdec87c233253219f3'
    assert sha(ROOT / 'provenance/prior-verification/worldexplorer70-verification.zip') == 'd33cf1b535444189c31f1cd4523e440c85613fa34fc76cd766115f2c7a9cfe3b'
    prompt_path = ROOT / 'provenance/inputs/worldexplorer_photorealistic70_four_directions.v1.json'
    assert sha(prompt_path) == PROMPT_SHA
    prompt = json.loads(prompt_path.read_text())
    scenes = {s['source_index']: s for s in prompt['scenes']}
    assert len(scenes) == len(prompt['scenes']) == 70
    photo = ROOT / 'WorldExplorer/photorealistic'
    folders = sorted(photo.glob('index_*'))
    assert {p.name for p in folders} == {f'index_{i:04}' for i in scenes}
    old = {s['source_index']: s for s in prior['scenes']}
    assert set(scenes) == set(old)
    records = []
    hashes = defaultdict(list)
    decode_count = 0
    for folder in folders:
        index = int(folder.name[6:])
        stage = folder / 'stage_1_scaffold'
        assert sha(stage/'manifest.json') == old[index]['manifest_sha256']
        doc = json.loads((stage/'manifest.json').read_text())
        assert doc['binding']['scene']['source_index'] == index
        assert doc['binding']['scene']['original_caption'] == scenes[index]['original_caption']
        assert doc['binding']['source_sha256'] == PROMPT_SHA
        assert doc['final'] == old[index]['assets']
        assert {p.name for p in (stage/'final').iterdir()} == {f'{i:03}.png' for i in range(8)}
        main_data = {'binding': doc['binding'], 'stages': doc['stages'], 'final': doc['final']}
        assert main_data == doc
        # Compare all nested PNGs to their own original manifest stage hashes.
        for stage_name, stage_info in doc['stages'].items():
            actual_assets = {str(p.relative_to(stage/stage_name)): sha(p) for p in (stage/stage_name).rglob('*') if p.is_file()}
            assert actual_assets == stage_info['assets']
        for p in stage.rglob('*.png'):
            with Image.open(p) as im:
                assert im.format == 'PNG'
                im.verify()
            with Image.open(p) as im:
                im.load()
                assert im.size == (576,576), p
            decode_count += 1
        for i in range(8):
            p = stage/'final'/f'{i:03}.png'
            digest = sha(p)
            assert digest == old[index]['assets'][p.name]
            native = stage/('four' if i%2 == 0 else 'inpaint')/(f'{i:03}.png' if i%2 == 0 else f'{i:03}_candidate_000.png')
            assert sha(native) == digest
            hashes[digest].append(str(p.relative_to(ROOT)))
            with Image.open(p) as im:
                grey = im.convert('L')
                stats = ImageStat.Stat(grey)
                mean, stddev = stats.mean[0], stats.stddev[0]
                thumb = grey.resize((9,8), Image.Resampling.LANCZOS)
                px = list(thumb.get_flattened_data())
                dhash = sum((px[y*9+x] > px[y*9+x+1]) << (y*8+x) for y in range(8) for x in range(8))
            records.append(dict(source_index=index, view=f'{i:03}', direction=LABELS[i], path=str(p.relative_to(ROOT)), sha256=digest, mean_luma=mean, stddev_luma=stddev, dhash=f'{dhash:016x}', flags=[name for name,hit in [('dark',mean<3),('bright',mean>252),('low_variance',stddev<1)] if hit]))
    assert len(records) == 560
    sys.path.insert(0, str(REPO/'scaffold_runner'))
    from scaffold import core
    plan = json.loads((ROOT/'provenance/deploy-t_fbdb447d/plan70.json').read_text())
    assert core.code_identity() == plan['code_identity']
    regenerated = core.plan(prompt_path, seed=0)
    assert all(regenerated[k] == plan[k] for k in regenerated)
    # plan70 is the CLI presentation document; its diagnostic downstream keys
    # are not part of the scaffold execution binding. Compare canonical fields
    # above, then verify the canonical plan that the driver actually executes.
    verified = core.verify(regenerated, ROOT, require_final=True)
    assert len(verified) == 70
    near = []
    for index in scenes:
        rows = [r for r in records if r['source_index'] == index]
        for a in range(8):
            for b in range(a+1,8):
                distance = (int(rows[a]['dhash'],16) ^ int(rows[b]['dhash'],16)).bit_count()
                if distance <= 4:
                    near.append(dict(source_index=index, a=rows[a]['view'], b=rows[b]['view'], dhash_hamming=distance))
    save_json(ROOT/'review/basic-flags.json', dict(not_visual_acceptance=True, near_duplicate_policy='64-bit horizontal dHash, within-scene pairs only, Hamming <=4; similar scene content is not a failure', final_images=records, exact_duplicate_groups=[v for v in hashes.values() if len(v)>1], near_duplicate_pairs=near))
    report = dict(verified_at=datetime.now(timezone.utc).isoformat(), source_manifest_sha256=sha(manifest_path), original_files=len(source['files']), original_bytes=sum(e['size'] for e in source['files']), matched_size_and_sha=len(observed), scenes=len(scenes), finals=len(records), all_stage_png_full_decode_576_square=decode_count, previous_final_hash_matches=len(records), previous_manifest_hash_matches=len(folders), first_eight_unchanged=all(r['sha256']==old[0]['assets'][r['view']+'.png'] for r in records if r['source_index']==0), prompt_sha256=sha(prompt_path), native_core_verify_scenes=len(verified), exact_duplicate_groups=sum(len(v)>1 for v in hashes.values()), basic_flagged_images=sum(bool(r['flags']) for r in records), near_duplicate_pairs=len(near), transfer_wrapper_errors=1, transfer_payload_errors=0, initial_probe_note='Initial python-stdin probe returned no payload because canonical wrapper uses DEVNULL; corrected transport to reviewed program argument. No original written by that probe.', visual_quality_approved=False)
    # Report is a new immutable proof for this run, not a replacement original.
    save_json(ROOT/'proof/local-verification.json', report)
    print(json.dumps(report, indent=2), flush=True)
    return scenes


STYLE = '<style>body{font:16px system-ui,sans-serif;max-width:1200px;margin:24px auto;padding:0 16px;background:#111820;color:#eef2f6}a{color:#90ccff}img{max-width:100%;height:auto}article{border-top:1px solid #496070;padding:20px 0}summary{cursor:pointer}pre{white-space:pre-wrap}.note{color:#ffd88b}figure{margin:0}li{margin:8px 0}</style>'


def page(title, body):
    return '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title>'+STYLE+'<body><h1>'+html.escape(title)+'</h1>'+body+'</body></html>'


def build_review(scenes):
    review = ROOT/'review'
    review.mkdir(exist_ok=True)
    index = ['<p class="note">70 scenes / 560 perspective views, NOT an ERP or stitched panorama. These materials prepare visual inspection; hashes and automated flags do not approve quality. No source-image conditioning.</p><p>Each 8-view sheet covers all final images at 288/576 = 50% linear scale. Labels are outside images; no content cropped, repaired or overwritten. Open a scene and click its sheet tile to inspect the unchanged 576px PNG. Synthetic local N/W/S/E, not geographic registration.</p><p><a href="../README.md">Preservation / reproduction README</a> · <a href="../proof/local-verification.json">Full preservation proof</a> · <a href="view-mapping.json">Source-backed view mapping</a> · <a href="basic-flags.json">Automated flags only</a></p>']
    for n in sorted(scenes):
        scene = scenes[n]
        name = f'index_{n:04}'
        stage = ROOT/'WorldExplorer/photorealistic'/name/'stage_1_scaffold'
        sheet = Image.new('RGB',(1152,624),(18,26,35))
        draw = ImageDraw.Draw(sheet)
        areas=[]
        originals=[]
        technical=[]
        prefix = f'../WorldExplorer/photorealistic/{name}/stage_1_scaffold/'
        for i in range(8):
            x,y=(i%4)*288,(i//4)*312
            label=f'{i:03} {LABELS[i]} | '+('FLUX four' if i%2 == 0 else 'project + inpaint')
            draw.text((x+6,y+5),label,fill='white')
            with Image.open(stage/'final'/f'{i:03}.png') as im:
                sheet.paste(im.convert('RGB').resize((288,288),Image.Resampling.LANCZOS),(x,y+24))
            link=prefix+f'final/{i:03}.png'
            areas.append(f'<area shape="rect" coords="{x},{y},{x+287},{y+311}" href="{link}" alt="{html.escape(label)}">')
            originals.append(f'<li><a href="{link}">{html.escape(label)} — original 576×576</a></li>')
            if i%2:
                technical.append(f'<li>{i:03}: <a href="{prefix}inpaint/rotate{i}.png">raw projection</a> · <a href="{prefix}inpaint/mask{i}.png">white=mask</a> · <a href="{prefix}inpaint/{i:03}_candidate_000.png">selected inpaint candidate 0</a></li>')
        target=review/(name+'-8view.jpg')
        import io
        buf=io.BytesIO(); sheet.save(buf,format='JPEG',quality=90,subsampling=0)
        immutable(target,buf.getvalue())
        prompts=''.join('<h3>'+html.escape(d)+'</h3><p>'+html.escape(scene['prompts'][d])+'</p>' for d in ['north','west','south','east'])
        manifest=json.loads((stage/'manifest.json').read_text())
        effective=''.join('<li>'+html.escape(s)+'</li>' for s in manifest['binding']['scene']['effective_prompts'])
        body='<p><a href="index.html">All scenes</a></p><p>'+html.escape(scene.get('scene_type','missing'))+' / '+html.escape(scene.get('category','missing'))+'</p><h2>Common original caption (evaluation baseline)</h2><p>'+html.escape(scene['original_caption'])+'</p><p class="note">Full final-image coverage: 8/8 at 50% linear preview. No scientific visual acceptance yet. Click sheet tiles or original links below. Sheet uses fixed 1152×624 image-map coordinates; on a small screen use original links.</p>'
        body+=f'<img src="{name}-8view.jpg" width="1152" height="624" usemap="#views" alt="{name} all eight views"><map name="views">'+''.join(areas)+'</map><ol>'+''.join(originals)+'</ol>'
        body+='<details><summary>Four authored direction prompts (adapter additions, not ground truth)</summary>'+prompts+'<h3>Actual effective prompts incl. one upstream suffix</h3><ol>'+effective+'</ol><h3>Added assumptions / shared layout</h3><pre>'+html.escape(json.dumps({k:scene[k] for k in ['added_assumptions','shared_layout']},ensure_ascii=False,indent=2))+'</pre></details>'
        body+='<details><summary>Source-backed projection/mask/manifest evidence</summary><p>Odd frames: depth projection then one fast inpaint candidate. No ERP remapping.</p><ul>'+''.join(technical)+f'</ul><a href="{prefix}manifest.json">Original manifest + environment/model hashes</a> · <a href="{prefix}inpaint/plotly.html">Original technical Plotly camera/point preview</a><p>Depth maps and a standalone camera-transform JSON were not persisted by the executed scaffold; inspect pinned projection source and manifest parameters. Plotly is a diagnostic, not a recovered 3D model.</p></details>'
        immutable(review/(name+'.html'), page(name+' — scaffold review',body).encode())
        index.append(f'<article id="{name}"><h2><a href="{name}.html">{name} — '+html.escape(scene.get('category',''))+'</a></h2><p>'+html.escape(scene['original_caption'])+f'</p><a href="{name}.html"><img loading="lazy" src="{name}-8view.jpg" width="1152" height="624" alt="{name}: 000 through 007"></a></article>')
    immutable(review/'index.html',page('WorldExplorer 70-scene offline review', ''.join(index)).encode())
    mapping=dict(native_order=['north','west','south','east'], views=[dict(view=f'{i:03}',label=LABELS[i],origin='four' if i%2==0 else 'projection + fast inpaint') for i in range(8)], source=dict(backend='provenance/code/scaffold_runner/scaffold/backend.py:86-127', projection='provenance/code/scaffold_runner/vendor/projection.py:22-24,49-53,68-80', rotation='provenance/code/scaffold_runner/vendor/model/utils.py:34-42'), camera_R_y_degrees_for_odd=[315,225,135,45], point_rotation_y_degrees_for_W_S_E=[270,180,90], fov_degrees=60, translation=[0,0,0], explanation='Even images are NWSE prompt outputs at 000/002/004/006. PyTorch3D row-vector R_y camera convention and source cloud rotations place each odd image between the preceding/following even directions: NW,SW,SE,NE. Local labels only. The source utils comment says z-axis but actual code uses axis=Y.', erp=False, preview=dict(size=[1152,624], image_tile=[288,288], original=[576,576], linear_scale=0.5, coverage='all eight full images; labels occupy 24px above each tile; no crop'))
    # Numeric convention check, with no torch/CUDA import.
    def forward(theta):
        r=math.radians(theta)
        return (-math.sin(r),math.cos(r))
    cards=[forward(t) for t in [0,270,180,90]]
    for i,theta in enumerate([315,225,135,45]):
        v=forward(theta)
        a,b=cards[i],cards[(i+1)%4]
        assert all(math.isclose(v[k],(a[k]+b[k])/math.sqrt(2),abs_tol=1e-12) for k in range(2))
    save_json(review/'view-mapping.json',mapping)
    print('Built 70 sheets and 71 static HTML pages; source-backed mapping checked.', flush=True)


class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.links=[]
    def handle_starttag(self, tag, attrs):
        self.links.extend(v for k,v in attrs if k in {'href','src'} and v)


def check_links():
    links=0; pages=list((ROOT/'review').glob('*.html'))
    for p in pages:
        parser=Links(); parser.feed(p.read_text())
        for link in parser.links:
            parsed=urlsplit(link)
            assert not parsed.scheme and not parsed.netloc, link
            target=(p.parent/unquote(parsed.path)).resolve()
            assert target.is_relative_to(ROOT.resolve()) and target.exists(), (p,link)
            links+=1
    assert len(pages)==71
    save_json(ROOT/'proof/offline-links.json',dict(pages=len(pages),local_links_checked=links,missing=0,external_dependencies=0))
    print(f'Checked {links} local references in {len(pages)} HTML pages.',flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['links']:
        check_links()
    else:
        scenes=audit()
        build_review(scenes)

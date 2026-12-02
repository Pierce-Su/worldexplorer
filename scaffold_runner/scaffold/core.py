"""Model-free planning, fail-closed provenance and stage orchestration."""
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
from .layout import stage_root, receipt_path, method_root

PIN = 'e661fcc71fb6cf087bcd9cc676345e30e11aa6b2'
FORK_BASE = '8e35ffd12a9f52344c73b9c6cad5ac77947aebf6'
SCHEMA = 'worldexplorer-caption-sidecar/v1'
DIRECTIONS = ('north','west','south','east')
SUFFIX = ', with the horizon line centered, shot from an eye-level, straight-on camera, with no tilt'

NEGATIVE = 'two images, text, sun, lines, dividers, advertisement, ad, poster, banner, inline, person, people, phone'
PARAMETERS = {'four': {'height':576,'width':576,'num_inference_steps':100,'guidance_scale':3.5,'max_sequence_length':512,'num_images_per_prompt':1},
              'geometry': {'dimension':576,'fov':60,'max_depth':20,'camera_angles':[315,225,135,45],'point_angles':[270,180,90],'radius':0.005,'points_per_pixel':50},
              'inpaint': {'height':576,'width':576,'num_inference_steps':50,'strength':1.0,'eta':0.0,'num_images_per_prompt':1,'prompt':'blend','negative_prompt':NEGATIVE,'seed':0,'guidance_scale':7.0,'candidate_count':1,'selected_candidate':0,'generator_policy':'one seed0 CUDA generator reset per corner; official fast'}}
ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def digest(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def code_identity():
    files=sorted([*ROOT.glob('scaffold/*.py'),*ROOT.glob('vendor/**/*.py'),*ROOT.glob('vendor/*.json')])
    return digest({str(p.relative_to(ROOT)):sha(p) for p in files})
def text(value): return isinstance(value,str) and bool(value.strip())
def reject(condition, message):
    if not condition: raise ValueError(message)
def unique_object(pairs):
    result={}
    for key,value in pairs:
        reject(key not in result,f'duplicate JSON key: {key}')
        result[key]=value
    return result

def read(path): return json.loads(Path(path).read_text(),object_pairs_hook=unique_object)
def write_new(path, value):
    with Path(path).open('x') as f: json.dump(value,f,indent=2,ensure_ascii=False); f.write('\n')

def plan(source, ids=None, seed=0):
    source=Path(source); doc=read(source)
    reject(isinstance(doc,dict) and doc.get('schema_version')==SCHEMA,'wrong schema')
    reject(doc.get('direction_order')==list(DIRECTIONS),'direction order must be NWSE')
    reject(isinstance(doc.get('target'),dict) and doc['target'].get('commit')==PIN,'upstream pin mismatch')
    reject(isinstance(doc.get('source'),dict) and isinstance(doc['source'].get('metadata_sha256'),str)
           and re.fullmatch('[0-9a-f]{64}',doc['source']['metadata_sha256']) is not None,'invalid source metadata hash')
    scenes=doc.get('scenes'); reject(isinstance(scenes,list) and bool(scenes),'missing scenes')
    seen=set(); paths=set()
    for s in scenes:
        reject(isinstance(s,dict),'invalid scene')
        idx=s.get('source_index'); reject(type(idx) is int and 0<=idx<=9999,'invalid index')
        reject(idx not in seen,'duplicate source index'); seen.add(idx)
        reject(s.get('variant')=='photorealistic','wrong variant')
        for key in ('original_path','original_caption','source_caption_key'): reject(text(s.get(key)),f'missing {key}')
        reject(s['source_caption_key']==f'samples[index={idx}].photorealistic.prompt','source caption key/index mismatch')
        reject(s['original_path'] not in paths,'duplicate source path'); paths.add(s['original_path'])
        prompts=s.get('prompts'); reject(isinstance(prompts,dict) and set(prompts)==set(DIRECTIONS),'four exact prompt keys required')
        for p in prompts.values():
            reject(text(p),'empty prompt'); reject(SUFFIX not in p,'stored prompt already contains suffix')
    if ids is not None:
        reject(bool(ids) and len(set(ids))==len(ids),'empty or duplicate selection')
        reject(set(ids)<=seen,'unknown scene id')
    reject(type(seed) is int and 0<=seed<2**63,'seed must be a nonnegative 63-bit integer')
    selected=[s for s in scenes if ids is None or s['source_index'] in ids]
    specs=[]
    for s in selected:
        item=dict(s)
        item['effective_prompts']=[s['prompts'][d]+SUFFIX for d in DIRECTIONS]
        item['four_seed']=int(digest([seed,s['source_index'],'four'])[:15],16)
        specs.append(item)
    return {'schema':'scaffold-fast-gen-output/v2','source_sha256':sha(source),'upstream_commit':PIN,
            'fork_repository':'https://github.com/Pierce-Su/worldexplorer','fork_base_commit':FORK_BASE,
            'model_ids':{'flux':'black-forest-labs/FLUX.1-dev','inpaint':'sd2-community/stable-diffusion-2-inpainting','depth':'depth_anything_v2_metric_hypersim_vitl'},
            'code_identity':code_identity(),'base_seed':seed,'parameters':PARAMETERS,
            'selection_policy':'official fast; one seed0/guidance7 image per corner; no CLIP or candidate grid',
            'scenes':specs,'scene_count':len(specs)}

def binding(plan, scene, backend_identity):
    return {k:v for k,v in plan.items() if k not in ('scenes','scene_count','layout')} | {'scene':scene,'backend':backend_identity}

def image_check(path):
    from PIL import Image
    try:
        reject(not path.is_symlink(),'symlink image forbidden')
        with Image.open(path) as im: reject(im.format=='PNG','not PNG'); im.verify()
        with Image.open(path) as im: im.load(); reject(im.width>0 and im.height>0,'empty image')
    except (OSError,SyntaxError) as exc: raise ValueError(f'invalid image: {path}') from exc

def assets(folder):
    reject(not folder.is_symlink(),'symlink asset folder forbidden')
    result={}
    for p in sorted(folder.rglob('*')):
        reject(not p.is_symlink(),'symlink asset forbidden')
        if p.is_file():
            if p.suffix=='.png': image_check(p)
            result[str(p.relative_to(folder))]=sha(p)
    return result

def check_stage(scene_dir, stage, manifest):
    folder=scene_dir/stage
    reject(folder.is_dir() and assets(folder)==manifest['assets'],f'{stage}: missing, corrupt, extra or hash-mismatched assets')
    required=([f'{i:03}.png' for i in (0,2,4,6)] if stage=='four' else
              [f'{j:03}_candidate_000.png' for j in (1,3,5,7)])
    reject(set(required)<=set(manifest['assets']),f'{stage}: missing required images')
    from PIL import Image
    for name in required:
        with Image.open(folder/name) as image:
            reject(image.size==(576,576),f'{stage}: expected 576x576 scaffold PNG')
    if stage=='inpaint':
        reject({p for p in manifest['assets'] if '_candidate_' in p}==set(required),'fast requires exactly one candidate per corner; legacy manual grid rejected')

def inspect(scene_dir, expected):
    reject(not scene_dir.is_symlink() and not any(p.is_symlink() for p in scene_dir.parents),'symlink scene/ancestor forbidden')
    manifest_path=scene_dir/'manifest.json'
    reject(manifest_path.is_file(),'existing directory without complete manifest; use new output root')
    manifest=read(manifest_path)
    reject(manifest.get('binding',{}).get('schema')=='scaffold-fast-gen-output/v2','legacy scaffold schema/manual88 rejected; use new output root')
    reject(manifest['binding']==expected,'resume source/parameters/seed/code/model identity mismatch')
    for stage,m in manifest['stages'].items(): check_stage(scene_dir,stage,m)
    for stage in ('four','inpaint'):
        reject(not (scene_dir/stage).exists() or stage in manifest['stages'],f'incomplete {stage}; preserve evidence and use new root')
    final=scene_dir/'final'
    # A completion record requires physical assets, not just a manifest key.
    # is_symlink also catches dangling links that exists() deliberately hides.
    reject(not final.is_symlink(),'symlink final forbidden')
    if 'final' in manifest:
        reject(final.is_dir(),'final directory missing or not a directory')
        reject(assets(final)==manifest['final'],'final hash mismatch')
        for i in range(8):
            src=scene_dir/('four' if i%2==0 else 'inpaint')/(f'{i:03}.png' if i%2==0 else f'{i:03}_candidate_000.png')
            reject(sha(src)==manifest['final'].get(f'{i:03}.png'),'final mapping mismatch')
        reject(len(manifest['final'])==8,'final must have eight images')
    else:
        reject(not final.exists(),'incomplete final; use new root')
    return manifest

def save_manifest(folder, manifest):
    tmp=folder/'manifest.next.json'; write_new(tmp,manifest); os.replace(tmp,folder/'manifest.json')

def scaffold_receipt(output, index, manifest=None):
    path=receipt_path(output,index,'scaffold')
    folder=stage_root(output,index,'scaffold')
    if manifest is None:
        if path.exists():
            reject(folder.is_dir(),'recorded scaffold directory missing; no regeneration')
            reject(read(path)==read(folder/'manifest.json'),'scaffold external receipt mismatch')
        else:
            reject(not folder.exists() and not folder.is_symlink(),'scaffold external receipt missing; incomplete/legacy outputs cannot resume')
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        temporary=path.with_suffix('.next.json'); write_new(temporary,manifest); os.replace(temporary,path)
    else: write_new(path,manifest)

def run(plan, output, stage, resume, backend):
    reject(stage in ('four','inpaint','all'),'invalid stage')
    output=Path(output); root=method_root(output); root.mkdir(parents=True,exist_ok=True)
    # Directory flock gives one writer across all scenes, without a stale lock file.
    import fcntl
    fd=os.open(root,os.O_RDONLY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        entries=[]
        for scene in plan['scenes']:
            folder=stage_root(output,scene['source_index'],'scaffold')
            scaffold_receipt(output,scene['source_index'])
            reject(not (output/f"scene_{scene['source_index']:06}_photorealistic").exists(),'legacy layout/manual manifest rejected; use new output root')
            expected=binding(plan,scene,backend.identity)
            if folder.exists():
                reject(resume,'output exists; explicit --resume required')
                manifest=inspect(folder,expected)
            else:
                reject(stage!='inpaint','inpaint requires verified existing four views')
                manifest={'binding':expected,'stages':{}}
            if stage=='inpaint': reject('four' in manifest['stages'],'inpaint requires four')
            entries.append((scene,folder,manifest))
        for current in (('four','inpaint') if stage=='all' else (stage,)):
            pending=[e for e in entries if current not in e[2]['stages']]
            if not pending: continue
            backend.load(current)
            try:
                for scene,folder,manifest in pending:
                    folder.mkdir(parents=True,exist_ok=True)
                    if not (folder/'manifest.json').exists(): write_new(folder/'manifest.json',manifest)
                    target=folder/current; target.mkdir()
                    with (folder/'events.jsonl').open('a') as f: f.write(json.dumps({'event':'start','stage':current})+'\n')
                    if current=='four': details=backend.four(scene,target)
                    else:
                        # Explicit persisted input, no T2I callable in this stage.
                        details=backend.inpaint(scene,target)
                    m={'assets':assets(target),'details':details}
                    check_stage(folder,current,m); manifest['stages'][current]=m; save_manifest(folder,manifest)
                    scaffold_receipt(output,scene['source_index'],manifest)
                    with (folder/'events.jsonl').open('a') as f: f.write(json.dumps({'event':'complete','stage':current})+'\n')
            finally: backend.close()
        for scene,folder,manifest in entries:
            if 'inpaint' in manifest['stages'] and 'final' not in manifest:
                final=folder/'final'; final.mkdir()
                for i in range(8):
                    src=folder/('four' if i%2==0 else 'inpaint')/(f'{i:03}.png' if i%2==0 else f'{i:03}_candidate_000.png')
                    shutil.copyfile(src,final/f'{i:03}.png')
                manifest['final']=assets(final); save_manifest(folder,manifest)
                scaffold_receipt(output,scene['source_index'],manifest)
            inspect(folder,binding(plan,scene,backend.identity))
    finally: os.close(fd)

def verify(plan, output, require_final=False):
    output=Path(output); results=[]
    for scene in plan['scenes']:
        folder=stage_root(output,scene['source_index'],'scaffold')
        scaffold_receipt(output,scene['source_index'])
        manifest=read(folder/'manifest.json')
        inspect(folder,binding(plan,scene,manifest['binding']['backend']))
        reject('four' in manifest['stages'],'four stage incomplete')
        if require_final: reject('final' in manifest,'eight views incomplete')
        results.append({'source_index':scene['source_index'],'stages':list(manifest['stages']),'final': 'final' in manifest})
    return results

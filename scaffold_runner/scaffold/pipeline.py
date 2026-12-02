"""Bounded stage-major orchestration, physical contracts and durable receipts."""
import copy
import math
import os
from pathlib import Path

from . import core
from .layout import STAGES, method_root, stage_root, receipt_path, stage_plan

DEFAULTS = {'schema': 'worldexplorer-pipeline/v2', 'output_root': None, 'input': None,
            'seed': 0, 'scenes': None, 'scaffold': {},
            'downstream': {'repo_root': str(core.ROOT.parent), 'translation_scaling': 3.0,
                           'trajectory_order': ['in','left','right','up'], 'num_images_for_vggt': 40,
                           'weights': {}}}

def configuration(path=None, overrides=None):
    doc = core.read(path) if path else {}
    core.reject(isinstance(doc,dict) and not (set(doc)-set(DEFAULTS)), 'unknown config keys')
    result = copy.deepcopy(DEFAULTS)
    for key, value in doc.items():
        if key in ('scaffold','downstream'):
            core.reject(isinstance(value,dict), f'{key} must be object')
            result[key].update(value)
        else: result[key] = value
    for key,value in (overrides or {}).items():
        if value is not None: result[key]=value
    core.reject(result['schema']==DEFAULTS['schema'], 'wrong pipeline config schema')
    core.reject(set(result['scaffold']) <= {'flux','inpaint','depth'}, 'unknown scaffold config key')
    d=result['downstream']
    core.reject(set(d)<= {'repo_root','trajectories','translation_scaling','trajectory_order',
                         'num_images_for_vggt','python','ns_train','weights'}, 'unknown downstream config key')
    core.reject(type(d['translation_scaling']) in (int,float) and math.isfinite(d['translation_scaling'])
                and d['translation_scaling']>0, 'translation_scaling must be finite positive')
    core.reject(type(d['num_images_for_vggt']) is int and d['num_images_for_vggt']>0, 'invalid VGGT image count')
    order=d['trajectory_order']
    core.reject(isinstance(order,list) and bool(order) and all(isinstance(x,str) and x in ('in','left','right','up') for x in order)
                and len(set(order))==len(order), 'invalid trajectory_order')
    core.reject(isinstance(d['weights'],dict) and set(d['weights'])<= {'seva','vae','clip','video_depth','vggt'}, 'invalid weights')
    for key in ('repo_root','trajectories','python','ns_train'):
        if key in d: core.reject(core.text(d[key]), f'invalid downstream {key}')
    for key in ('scaffold',):
        core.reject(all(core.text(v) for v in result[key].values()), f'invalid {key} paths')
    core.reject(all(core.text(v) for v in d['weights'].values()), 'invalid weight paths')
    if result['output_root'] is not None: method_root(result['output_root'])
    return result

def make_plan(config):
    core.reject(core.text(config['input']), 'input JSON required via --input or config')
    plan=core.plan(config['input'],config['scenes'],config['seed'])
    # This is a symbolic plan token, NEVER an execution default.
    output=config['output_root'] or '/<output_root>'
    plan['layout']={str(s['source_index']):stage_plan(output,s['source_index']) for s in plan['scenes']}
    return plan

def choose(stages=None, start=None, end=None, full=False):
    core.reject(not (stages and (start or end or full)), 'stage selection conflicts with from/to/full')
    if stages:
        core.reject(len(set(stages))==len(stages) and set(stages)<=set(STAGES),'invalid/duplicate stages')
        return [s for s in STAGES if s in stages]
    first=STAGES.index(start) if start else 0
    last=STAGES.index(end) if end else (len(STAGES)-1 if full or start else 0)
    core.reject(first<=last,'from must precede to')
    return list(STAGES[first:last+1])

def inventory(folder):
    core.reject(folder.is_dir() and not folder.is_symlink(), f'missing stage directory: {folder}')
    result={}
    for p in sorted(folder.rglob('*')):
        # Only the adapter's read-only native VDA checkpoint link is allowed.
        if p.is_symlink():
            core.reject(p.relative_to(folder).as_posix()=='model/Video-Depth-Anything/checkpoints/video_depth_anything_vits.pth'
                        and p.is_file(),'unexpected/dangling stage symlink')
        if p.is_file():
            if p.suffix.lower()=='.png': core.image_check(p)
            result[str(p.relative_to(folder))]=core.sha(p)
    return result

def gaussian(path):
    """Validate actual Gaussian properties and nonempty PLY body, not just extension."""
    with Path(path).open('rb') as f:
        core.reject(f.readline()==b'ply\n','not PLY')
        header=[]
        for _ in range(1024):
            line=f.readline()
            core.reject(bool(line) and len(line)<4096,'bad PLY header')
            if line.strip()==b'end_header': break
            header.append(line.decode('ascii').strip())
        else: raise ValueError('PLY header too long')
        vertices=[int(x.split()[2]) for x in header if x.startswith('element vertex ')]
        core.reject(len(vertices)==1 and vertices[0]>0,'empty/missing PLY vertices')
        names={x.split()[-1] for x in header if x.startswith('property ')}
        expected={'x','y','z','opacity',*[f'scale_{i}' for i in range(3)],*[f'rot_{i}' for i in range(4)],*[f'f_dc_{i}' for i in range(3)]}
        core.reject(expected<=names,'PLY is not a Gaussian splat (missing SH/opacity/scale/rotation)')
        fmt=next((x for x in header if x.startswith('format ')), '')
        props=[x.split() for x in header if x.startswith('property ')]
        core.reject(all(len(p)==3 for p in props),'unsupported list PLY properties')
        if fmt=='format ascii 1.0':
            for _ in range(vertices[0]):
                values=f.readline().split()
                core.reject(len(values)==len(props) and all(math.isfinite(float(v)) for v in values),'truncated/invalid Gaussian vertices')
        else:
            core.reject(fmt in ('format binary_little_endian 1.0','format binary_big_endian 1.0'),'invalid PLY format')
            sizes={'float':4,'float32':4,'double':8,'float64':8,'uchar':1,'uint8':1,'int':4,'uint':4,'short':2,'ushort':2}
            core.reject(all(p[1] in sizes for p in props),'unsupported PLY property type')
            needed=vertices[0]*sum(sizes[p[1]] for p in props)
            core.reject(Path(path).stat().st_size-f.tell()>=needed,'truncated binary Gaussian PLY')

def contract(stage, folder):
    """Validate artifacts afresh, including native frame references and Gaussian export."""
    payload=folder/'payload'; data=payload/'img2trajvid'
    def dataset(path):
        doc=core.read(path/'transforms.json'); frames=doc.get('frames')
        core.reject(isinstance(frames,list) and bool(frames),'empty native dataset')
        for frame in frames:
            p=Path(frame['file_path']); p=p if p.is_absolute() else path/p
            core.reject(p.resolve().is_relative_to(data.resolve()), 'frame path escapes stage')
            core.image_check(p)
            matrix=frame.get('transform_matrix')
            rows=(3,4) if stage=='expansion' else (4,)
            core.reject(isinstance(matrix,list) and len(matrix) in rows and all(isinstance(row,list) and len(row)==4 for row in matrix), 'frame requires native 3x4/4x4 pose')
            core.reject(all(type(v) in (int,float) and math.isfinite(v) for row in matrix for v in row),'nonfinite frame pose')
        return doc
    if stage=='expansion':
        folders=sorted(p for p in data.iterdir() if p.is_dir())
        core.reject(bool(folders) and (payload/'global_samples.pt').is_file(),'missing video/global memory')
        for p in folders: dataset(p)
    else:
        doc=dataset(data)
        if stage in ('vggt','train','export'):
            cloud=data/'vggt_pcl.ply'
            core.reject(cloud.is_file() and cloud.stat().st_size>0,'missing VGGT point cloud')
            ref=Path(doc.get('ply_file_path','')); ref=ref if ref.is_absolute() else data/ref
            core.reject(ref.resolve()==cloud.resolve(),'wrong VGGT cloud reference')
        if stage in ('train','export'):
            configs=list((payload/'nerfstudio_output').rglob('config.yml'))
            core.reject(len(configs)==1 and configs[0].stat().st_size>0,'one training config required')
            checkpoints=list((configs[0].parent/'nerfstudio_models').glob('*.ckpt'))
            core.reject(bool(checkpoints) and all(p.stat().st_size>0 for p in checkpoints),'missing training checkpoint')
        if stage=='export':
            for name in ('splat.ply','splat_rotated.ply'): gaussian(payload/'exports'/name)

def current_binding(plan,scene,config,backend_identity,previous_hash):
    # Output location and execution selection are not scientific configuration.
    scientific={k:v for k,v in config['downstream'].items() if k not in ('repo_root','python','ns_train','weights','trajectories')}
    return core.binding(plan,scene,backend_identity) | {'downstream_config':scientific,'previous_receipt':previous_hash}

def verify_stage(plan,config,scene,stage,expected_backend=None):
    out=config['output_root']; idx=scene['source_index']; folder=stage_root(out,idx,stage)
    core.reject(not folder.is_symlink() and not any(p.is_symlink() for p in folder.parents),'symlink stage ancestor')
    if stage=='scaffold':
        one=dict(plan,scenes=[scene],scene_count=1)
        core.verify(one,out,True)
        return core.read(folder/'manifest.json')
    prior=STAGES[STAGES.index(stage)-1]
    previous=verify_stage(plan,config,scene,prior)
    receipt=core.read(receipt_path(out,idx,stage))
    identity=expected_backend if expected_backend is not None else receipt['binding']['backend']
    expected=current_binding(plan,scene,config,identity,core.digest(previous))
    core.reject(receipt.get('schema')=='worldexplorer-stage/v2' and receipt['binding']==expected,'downstream resume identity/lineage mismatch')
    core.reject(inventory(folder)==receipt['assets'],'stage inventory/hash mismatch')
    contract(stage,folder)
    core.reject(core.read(folder/'complete.json')=={'binding':receipt['binding'],'stage':stage},'stage complete marker mismatch')
    return receipt

def run(plan,config,selected,resume=False,scaffold_backend=None,downstream_backend=None,scaffold_part='all'):
    out=config['output_root']; core.reject(out is not None,'explicit absolute output_root required')
    root=method_root(out)
    if 'scaffold' in selected:
        if scaffold_backend is None:
            from .backend import UpstreamBackend
            s=config['scaffold']; core.reject(set(s)=={'flux','inpaint','depth'},'scaffold requires local flux/inpaint/depth')
            scaffold_backend=UpstreamBackend(s['flux'],s['inpaint'],s['depth'])
        core.run(plan,out,scaffold_part,resume,scaffold_backend)
    downstream=[s for s in selected if s!='scaffold']
    if not downstream: return
    # Validate physical preceding inputs across ALL scenes before model/tool loading.
    for stage in downstream:
        prior=STAGES[STAGES.index(stage)-1]
        if prior not in downstream:
            for scene in plan['scenes']: verify_stage(plan,config,scene,prior)
    if downstream_backend is None:
        from .downstream import DownstreamBackend
        downstream_backend=DownstreamBackend(config['downstream'])
    root.mkdir(parents=True,exist_ok=True)
    import fcntl
    fd=os.open(root,os.O_RDONLY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for stage in downstream:
            pending=[]
            for scene in plan['scenes']:
                idx=scene['source_index']; folder=stage_root(out,idx,stage); record=receipt_path(out,idx,stage)
                previous=verify_stage(plan,config,scene,STAGES[STAGES.index(stage)-1])
                if record.exists() or folder.exists() or folder.is_symlink():
                    core.reject(resume,'existing stage requires --resume')
                    verify_stage(plan,config,scene,stage,downstream_backend.identity)
                else: pending.append((scene,folder,record,previous))
            if not pending: continue
            downstream_backend.load(stage)
            try:
                for scene,folder,record,previous in pending:
                    folder.mkdir(parents=True,exist_ok=False)
                    binding=current_binding(plan,scene,config,downstream_backend.identity,core.digest(previous))
                    core.write_new(folder/'effective-config.json',config)
                    details=downstream_backend.execute(stage,scene,folder,stage_root(out,scene['source_index'],STAGES[STAGES.index(stage)-1]))
                    contract(stage,folder)
                    if not (folder/'details.json').exists(): core.write_new(folder/'details.json',details)
                    core.write_new(folder/'complete.json',{'binding':binding,'stage':stage})
                    receipt={'schema':'worldexplorer-stage/v2','binding':binding,'assets':inventory(folder)}
                    record.parent.mkdir(parents=True,exist_ok=True); core.write_new(record,receipt)
                    verify_stage(plan,config,scene,stage,downstream_backend.identity)
            finally: downstream_backend.close()
    finally: os.close(fd)

"""Validate pinned downloaded HF snapshots against file inventory and LFS SHA256."""
import hashlib,json,os,time
from pathlib import Path
os.environ['HF_HOME']='/workspace/.hf_home'
from huggingface_hub import HfApi
start=time.monotonic();records=[]
models=[('black-forest-labs/FLUX.1-dev','45d95c497444bbaebe766e1528792fc9158c0c3a',Path('/workspace/models/FLUX.1-dev'),None),('sd2-community/stable-diffusion-2-inpainting','5f74973cbb64c8568780732c17f43eb269d63a0d',Path('/workspace/models/stable-diffusion-2-inpainting'),None),('depth-anything/Depth-Anything-V2-Metric-Hypersim-Large','79720800638389a78b2defc92caa885104f69974',Path('/workspace/models'),'depth_anything_v2_metric_hypersim_vitl.pth')]
for repo,rev,root,only in models:
 info=HfApi().model_info(repo,revision=rev,files_metadata=True)
 for f in info.siblings:
  if only is not None and f.rfilename!=only:continue
  p=root/f.rfilename
  assert p.is_file() and p.stat().st_size==f.size,(repo,f.rfilename,'missing/size')
  h=hashlib.sha256()
  with p.open('rb') as stream:
   for b in iter(lambda:stream.read(8*1024*1024),b''):h.update(b)
  actual=h.hexdigest();expected=f.lfs.sha256 if f.lfs else None
  assert expected is None or actual==expected,(repo,f.rfilename,'sha256')
  records.append({'repo':repo,'revision':rev,'path':str(p),'bytes':f.size,'sha256':actual,'hub_lfs_sha256':expected})
Path('/workspace/deploy-t_fbdb447d/models-verified.json').write_text(json.dumps({'files':records,'elapsed_seconds':time.monotonic()-start},indent=2))
print('MODEL HASH VERIFIED',len(records),'files',sum(x['bytes'] for x in records),'bytes',flush=True)

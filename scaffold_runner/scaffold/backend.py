"""Real, local-weights-only upstream scaffold backend. No model imports at module import."""
import hashlib
import importlib.metadata
import inspect
import json
import os
import sys
from pathlib import Path
from .core import PARAMETERS, SEEDS, SCALES, sha, reject


def tree_identity(path, directory):
    p=Path(path).expanduser().resolve()
    reject(p.is_dir() if directory else p.is_file(),f'missing local model: {p}')
    files=sorted(x for x in p.rglob('*') if x.is_file()) if directory else [p]
    reject(bool(files),'empty model directory')
    # Hash actual local bytes, including HF snapshot symlink targets. No hub calls.
    return {str(x.relative_to(p)) if directory else p.name:sha(x) for x in files}


def default_contract(pipe, expected):
    signature=inspect.signature(pipe.__call__)
    actual={k:str(v.default) for k,v in signature.parameters.items() if v.default is not inspect.Parameter.empty}
    for key,value in expected.items():
        reject(key in signature.parameters and signature.parameters[key].default==value,
               f'upstream implicit default drift: {key}; expected {value}; found {actual.get(key)}')
    return actual


def attention_slicing(pipe):
    # Match fork initialization, but make the effective result observable.
    try:
        pipe.enable_attention_slicing(slice_size='max')
        return 'max'
    except (AttributeError,TypeError,ValueError,NotImplementedError):
        try:
            pipe.enable_attention_slicing()
            return 'default'
        except (AttributeError,TypeError,ValueError,NotImplementedError):
            return 'unsupported'


def append_record(folder, record):
    with (folder/'generation.jsonl').open('a') as f:
        f.write(json.dumps(record,sort_keys=True)+'\n')


class UpstreamBackend:
    def __init__(self, flux, inpaint, depth):
        self.flux_path=str(Path(flux).expanduser().resolve())
        self.inpaint_path=str(Path(inpaint).expanduser().resolve())
        self.depth_path=str(Path(depth).expanduser().resolve())
        versions={}
        for package in ('torch','diffusers','transformers','accelerate','numpy','open3d','pytorch3d','opencv-python','scipy','Pillow','torchvision','safetensors','huggingface-hub','plotly'):
            try: versions[package]=importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError: versions[package]='NOT INSTALLED'
        self.identity={'backend':'real-upstream-scaffold-local-only/v1','versions':versions,'python':sys.version,
                       'models':{'FLUX.1-dev':tree_identity(flux,True),
                                 'sd2-community/stable-diffusion-2-inpainting':tree_identity(inpaint,True),
                                 'depth_anything_v2_metric_hypersim_vitl':tree_identity(depth,False)}}
        self.pipe=None; self.depth=None; self.stage=None

    def load(self, stage):
        # Set before model libraries are imported; execution never goes to the hub.
        os.environ['HF_HUB_OFFLINE']='1'
        os.environ['TRANSFORMERS_OFFLINE']='1'
        import torch
        from diffusers import FluxPipeline, StableDiffusionInpaintPipeline
        reject(torch.cuda.is_available(),'CUDA required for production; no CPU fallback')
        self.torch=torch; self.stage=stage
        if stage=='four':
            self.pipe=FluxPipeline.from_pretrained(self.flux_path,torch_dtype=torch.bfloat16,local_files_only=True)
            self.defaults=default_contract(self.pipe,{'guidance_scale':3.5,'max_sequence_length':512,'num_images_per_prompt':1})
        else:
            self.pipe=StableDiffusionInpaintPipeline.from_pretrained(self.inpaint_path,torch_dtype=torch.float16,local_files_only=True)
            self.defaults=default_contract(self.pipe,{'num_inference_steps':50,'strength':1.0,'eta':0.0,'num_images_per_prompt':1})
            from vendor.model.Depth_Anything_V2.metric_depth.depth_anything_v2.dpt import DepthAnythingV2
            self.depth=DepthAnythingV2(encoder='vitl',features=256,out_channels=[256,512,1024,1024],max_depth=20)
            self.depth.load_state_dict(torch.load(self.depth_path,map_location='cpu'))
            self.depth=self.depth.to('cuda').eval()
        self.pipe.enable_model_cpu_offload()
        self.defaults['fork_attention_slicing_effective']=attention_slicing(self.pipe)
        self.defaults['torch_cuda_version']=str(torch.version.cuda)
        self.defaults['cuda_device']=str(torch.cuda.get_device_name())

    def four(self, spec, folder):
        reject(self.stage=='four','wrong loaded stage')
        records=[]
        for i,prompt in enumerate(spec['effective_prompts']):
            generator=self.torch.Generator('cpu').manual_seed(spec['four_seed'])
            state=self.state(generator)
            image=self.pipe(prompt,output_type='pil',num_inference_steps=100,generator=generator,
                            height=576,width=576).images[0]
            image.save(folder/f'{i*2:03}.png')
            records.append({'position':i*2,'effective_prompt':prompt,'actual_seed':generator.initial_seed(),
                            'generator_state_sha256_before':state,'candidate_index':0,'candidate_count':1})
            append_record(folder,records[-1])
        return {'records':records,'effective_defaults':self.defaults,'parameters':PARAMETERS['four']}

    @staticmethod
    def state(generator):
        # CUDA generator states are CPU ByteTensors. Bytes without numpy dependency.
        return hashlib.sha256(bytes(generator.get_state().tolist())).hexdigest()

    def inpaint(self, spec, folder):
        reject(self.stage=='inpaint','wrong loaded stage')
        # Reuse the exact upstream projection and masks; persisted four images only.
        from vendor.projection import project
        four=folder.parent/'four'
        import shutil
        # Projection works in its own output directory; input copies preserve four-stage originals.
        for i in (0,2,4,6): shutil.copyfile(four/f'{i:03}.png',folder/f'{i:03}.png')
        records=[]
        for j,rotated_image,mask_image in project(str(folder),self.depth):
            generators=[self.torch.Generator('cuda').manual_seed(seed) for seed in SEEDS]
            for scale_index,guidance_scale in enumerate(SCALES):
                for seed_index,generator in enumerate(generators):
                    index=scale_index*len(SEEDS)+seed_index
                    before=self.state(generator)
                    result=self.pipe(prompt='blend',negative_prompt=PARAMETERS['inpaint']['negative_prompt'],
                                     image=rotated_image,mask_image=mask_image,generator=generator,
                                     guidance_scale=guidance_scale,height=576,width=576)
                    result.images[0].save(folder/f'{j:03}_candidate_{index:03}.png')
                    records.append({'position':j,'candidate_index':index,'candidate_count':88,'selected':index==0,
                                    'actual_initial_seed':generator.initial_seed(),'guidance_scale':guidance_scale,
                                    'generator_state_sha256_before':before,'prompt':'blend',
                                    'negative_prompt':PARAMETERS['inpaint']['negative_prompt']})
                    append_record(folder,records[-1])
        return {'records':records,'effective_defaults':self.defaults,'parameters':PARAMETERS['inpaint']}

    def close(self):
        self.pipe=None; self.depth=None; self.stage=None
        import gc
        gc.collect()
        if hasattr(self,'torch'): self.torch.cuda.empty_cache()

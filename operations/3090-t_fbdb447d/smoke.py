import os,time,json,subprocess,hashlib,sys
from pathlib import Path
r=Path('/workspace/deploy-t_fbdb447d')
os.environ.update(HF_HOME='/workspace/.hf_home',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
root=Path('/workspace/worldexplorer-t_fbdb447d/scaffold_runner');sys.path.insert(0,str(root))
subprocess.run([sys.executable,'-m','pip','check'],check=True)
import torch,torchvision,numpy as np
print('VERSIONS',sys.version,torch.__version__,torchvision.__version__,torch.version.cuda,flush=True)
a=torch.arange(4096,device='cuda',dtype=torch.float32).reshape(64,64);b=a@a.T;torch.cuda.synchronize();assert torch.isfinite(b).all(); print('CUDA matmul',b.sum().item(),flush=True)
from pytorch3d.structures import Pointclouds
from pytorch3d.renderer import PointsRasterizationSettings,PointsRenderer,PointsRasterizer,NormWeightedCompositor,FoVPerspectiveCameras
points=torch.tensor([[[0.,0.,2.],[.1,.1,2.]]],device='cuda');colors=torch.ones_like(points)
cloud=Pointclouds(points=points,features=colors)
camera=FoVPerspectiveCameras(device='cuda',fov=60)
raster=PointsRasterizer(cameras=camera,raster_settings=PointsRasterizationSettings(image_size=32,radius=.1,points_per_pixel=2))
fragments=raster(cloud);assert (fragments.idx>=0).any()
image=PointsRenderer(rasterizer=raster,compositor=NormWeightedCompositor())(cloud);torch.cuda.synchronize();assert torch.isfinite(image).all();print('NATIVE POINT PROJECTION',image.shape,image.sum().item(),flush=True)
import vendor.projection
from diffusers import FluxPipeline,StableDiffusionInpaintPipeline
from scaffold.backend import default_contract,attention_slicing
p=StableDiffusionInpaintPipeline.from_pretrained('/workspace/models/stable-diffusion-2-inpainting',torch_dtype=torch.float16,local_files_only=True)
print('REAL SD2 LOADER',default_contract(p,{'num_inference_steps':50,'strength':1.0,'eta':0.0,'num_images_per_prompt':1}),flush=True)
p.enable_model_cpu_offload();print('OFFLOAD/SLICING',attention_slicing(p),flush=True)
del p
from vendor.model.Depth_Anything_V2.metric_depth.depth_anything_v2.dpt import DepthAnythingV2
d=DepthAnythingV2(encoder='vitl',features=256,out_channels=[256,512,1024,1024],max_depth=20)
d.load_state_dict(torch.load('/workspace/models/depth_anything_v2_metric_hypersim_vitl.pth',map_location='cpu')); d=d.to('cuda').eval()
with torch.inference_mode(): z=d.infer_image(np.zeros((64,64,3),dtype=np.uint8),64)
torch.cuda.synchronize();assert np.isfinite(z).all();print('REAL DEPTH LOADER+FORWARD',z.shape,float(z.min()),float(z.max()),flush=True)
subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=root,check=True)
print('SMOKE PASSED; FLUX gated not yet loaded; no generated scenes',flush=True)

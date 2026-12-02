import os,subprocess,time,json,traceback
from pathlib import Path
root=Path('/workspace/deploy-t_fbdb447d');root.mkdir(exist_ok=True)
os.environ.update(UV_PYTHON_INSTALL_DIR='/workspace/.uv-python',UV_CACHE_DIR='/workspace/.uv-cache',TMPDIR=str(root),HF_HOME='/workspace/.hf_home',CUDA_HOME='/usr/local/cuda',TORCH_CUDA_ARCH_LIST='8.6',MAX_JOBS='4')
start=time.monotonic()
def run(args):
 print('RUN',args,flush=True);subprocess.run(args,check=True,cwd=root)
try:
 run(['uv','venv','--python','3.10','--managed-python','/workspace/env-worldexplorer-t_fbdb447d'])
 py='/workspace/env-worldexplorer-t_fbdb447d/bin/python'
 run(['uv','pip','install','--python',py,'torch==2.8.0','torchvision==0.23.0','--index-url','https://download.pytorch.org/whl/cu128'])
 run(['uv','pip','install','--python',py,'diffusers==0.35.1','transformers==4.56.2','accelerate==1.10.1','huggingface-hub==0.35.3','numpy==1.26.4','open3d==0.19.0','opencv-python==4.11.0.86','scipy==1.15.3','Pillow==11.3.0','safetensors==0.6.2','plotly==6.3.0','PyYAML==6.0.2','sentencepiece==0.2.1','protobuf==6.32.1','iopath==0.1.10','fvcore==0.1.5.post20221221','ninja==1.13.0','setuptools==75.8.0','wheel==0.45.1','pip==25.2'])
 run(['git','clone','--branch','v0.7.8','--depth','1','https://github.com/facebookresearch/pytorch3d.git',str(root/'pytorch3d')])
 os.environ['FORCE_CUDA']='1'
 run([py,'-m','pip','install','--no-build-isolation','--no-deps',str(root/'pytorch3d')])
 code=0
except Exception:
 traceback.print_exc();code=1
(root/'env.exit.json').write_text(json.dumps({'exit_code':code,'elapsed_seconds':time.monotonic()-start}))
raise SystemExit(code)

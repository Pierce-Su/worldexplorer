"""Scaffold-only CLI; plan/help/verify never import the production backend."""
import argparse
import json
from . import core


def main(argv=None):
    parser=argparse.ArgumentParser(description='JSON → NWSE four views → eight scaffold views only. No expansion/video/3D path.')
    parser.add_argument('command',choices=['plan','four','inpaint','all','verify'])
    parser.add_argument('--input',required=True,help='Project-authored four-direction sidecar JSON')
    parser.add_argument('--scene',type=int,action='append',help='Repeat to select source_index; default all')
    parser.add_argument('--seed',type=int,default=0,help='Stable scene/four seed base; manual inpaint seed grid remains upstream fixed')
    parser.add_argument('--output',help='Isolated output root; not used or created by plan')
    parser.add_argument('--resume',action='store_true',help='Require matching provenance, never overwrite incomplete stages')
    parser.add_argument('--require-final',action='store_true',help='verify: require eight completed views')
    parser.add_argument('--flux',help='Local FLUX.1-dev diffusers snapshot (never downloaded)')
    parser.add_argument('--inpaint-model',help='Local stable-diffusion-2-inpainting diffusers snapshot')
    parser.add_argument('--depth',help='Local metric hypersim vitl .pth checkpoint')
    args=parser.parse_args(argv)
    try:
        plan=core.plan(args.input,args.scene,args.seed)
        if args.command=='plan': print(json.dumps(plan,ensure_ascii=False,indent=2)); return 0
        core.reject(bool(args.output),'--output is required')
        if args.command=='verify':
            print(json.dumps(core.verify(plan,args.output,args.require_final),indent=2)); return 0
        core.reject(all((args.flux,args.inpaint_model,args.depth)),'execution requires --flux, --inpaint-model and --depth local paths')
        from .backend import UpstreamBackend
        backend=UpstreamBackend(args.flux,args.inpaint_model,args.depth)
        core.run(plan,args.output,args.command,args.resume,backend)
        print(json.dumps(core.verify(plan,args.output,args.command in ('inpaint','all')),indent=2)); return 0
    except (ValueError,OSError,KeyError,TypeError) as exc:
        parser.exit(2,f'error: {exc}\n')

if __name__=='__main__': raise SystemExit(main())

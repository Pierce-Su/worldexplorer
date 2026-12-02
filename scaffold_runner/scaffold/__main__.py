"""Model-free CLI; execution defaults to eight scaffold views, never full GPU."""
import argparse
import json
import subprocess
from . import core, pipeline
from .layout import STAGES


def main(argv=None):
    parser=argparse.ArgumentParser(description='JSON → eight scaffold views; explicit downstream stage/full pipeline execution.')
    parser.add_argument('command',choices=['plan','validate','run','four','inpaint','all','verify',*STAGES[1:]])
    parser.add_argument('--config',help='Portable shared JSON configuration')
    parser.add_argument('--input',help='Project-authored directional sidecar JSON')
    parser.add_argument('--scene',type=int,action='append',help='Repeat source_index selection')
    parser.add_argument('--seed',type=int,help='Stable four seed base; official fast corner seed remains 0')
    parser.add_argument('--output','--output-root',dest='output',help='Explicit absolute output_root; no default')
    parser.add_argument('--resume',action='store_true',help='Verify identity and physical outputs; never overwrite')
    parser.add_argument('--require-final',action='store_true',help='verify scaffold: require completed eight views')
    parser.add_argument('--full',action='store_true',help='Explicitly select scaffold through Gaussian export')
    parser.add_argument('--stage',choices=STAGES,action='append')
    parser.add_argument('--from',dest='start',choices=STAGES)
    parser.add_argument('--to',dest='end',choices=STAGES)
    parser.add_argument('--flux',help='Local FLUX snapshot')
    parser.add_argument('--inpaint-model',help='Local SD2 inpaint snapshot')
    parser.add_argument('--depth',help='Local metric depth checkpoint')
    args=parser.parse_args(argv)
    try:
        config=pipeline.configuration(args.config,{'input':args.input,'output_root':args.output,'scenes':args.scene,'seed':args.seed})
        for k,v in (('flux',args.flux),('inpaint',args.inpaint_model),('depth',args.depth)):
            if v: config['scaffold'][k]=v
        plan=pipeline.make_plan(config)
        selected=pipeline.choose(args.stage,args.start,args.end,args.full)
        if args.command in STAGES[1:]:
            core.reject(not (args.stage or args.start or args.end or args.full),'single-stage command cannot combine stage selectors')
            selected=[args.command]
        if args.command in ('four','inpaint','all'):
            core.reject(not (args.stage or args.start or args.end or args.full),'scaffold command cannot select downstream')
            selected=['scaffold']
        if args.command in ('plan','validate'):
            plan['selected_stages']=selected
            plan['output_root_explicit']=config['output_root'] is not None
            plan['effective_downstream']=config['downstream']
            print(json.dumps(plan,ensure_ascii=False,indent=2)); return 0
        core.reject(config['output_root'] is not None,'--output-root or config.output_root is required')
        if args.command=='verify':
            if selected==['scaffold']:
                result=core.verify(plan,config['output_root'],args.require_final)
            else:
                result=[]
                for scene in plan['scenes']:
                    for stage in selected:
                        receipt=pipeline.verify_stage(plan,config,scene,stage)
                        result.append({'source_index':scene['source_index'],'stage':stage,'receipt_sha256':core.digest(receipt)})
            print(json.dumps(result,indent=2)); return 0
        part=args.command if args.command in ('four','inpaint') else 'all'
        pipeline.run(plan,config,selected,args.resume,scaffold_part=part)
        print(json.dumps({'completed':selected,'output_root':config['output_root']},indent=2)); return 0
    except (ValueError,OSError,KeyError,TypeError,RuntimeError,subprocess.CalledProcessError) as exc:
        parser.exit(2,f'error: {exc}\n')

if __name__=='__main__': raise SystemExit(main())

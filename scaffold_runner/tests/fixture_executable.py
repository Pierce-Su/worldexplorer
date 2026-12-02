"""CPU-only executable used by orchestration tests; NOT a production backend."""
import json
from pathlib import Path
import sys
from PIL import Image

stage, target = sys.argv[1:3]
target=Path(target); payload=target/'payload'; data=payload/'img2trajvid'
payload.mkdir(exist_ok=True)
pose=[[int(i==j) for j in range(4)] for i in range(4)]
if stage=='fail': raise SystemExit(17)
if stage=='expansion':
    data.mkdir(); folder=data/'000_in'; folder.mkdir()
    Image.new('RGB',(8,8),(20,40,60)).save(folder/'008.png')
    (folder/'transforms.json').write_text(json.dumps({'frames':[{'file_path':'008.png','transform_matrix':pose}]}))
    (payload/'global_samples.pt').write_bytes(b'TEST ONLY memory')
elif stage in ('dataset','vggt'):
    doc={'frames':[{'file_path':str(data/'000_in/008.png'),'transform_matrix':pose}], 'w':576,'h':576,'fl_x':498,'fl_y':498,'cx':288,'cy':288}
    if stage=='vggt':
        (data/'vggt_pcl.ply').write_text('ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n')
        (data/'selected_for_vggt').mkdir(); doc['ply_file_path']=str(data/'vggt_pcl.ply')
    (data/'transforms.json').write_text(json.dumps(doc))
elif stage=='train':
    run=payload/'nerfstudio_output/index/splatfacto/fixture'; (run/'nerfstudio_models').mkdir(parents=True)
    (run/'config.yml').write_text('fixture: CPU only\n'); (run/'nerfstudio_models/step.ckpt').write_bytes(b'TEST ONLY checkpoint')
elif stage=='export':
    exports=payload/'exports'; exports.mkdir()
    names=['x','y','z','opacity',*[f'scale_{i}' for i in range(3)],*[f'rot_{i}' for i in range(4)],*[f'f_dc_{i}' for i in range(3)]]
    ply='ply\nformat ascii 1.0\nelement vertex 1\n'+''.join('property float '+n+'\n' for n in names)+'end_header\n'+' '.join(['0']*len(names))+'\n'
    for name in ('splat.ply','splat_rotated.ply'): (exports/name).write_text(ply)
else: raise SystemExit('unknown test stage')
print('CPU TEST FIXTURE executed '+stage)

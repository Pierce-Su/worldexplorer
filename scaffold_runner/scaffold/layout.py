"""GEN-OUTPUT-001: the single authoritative path/stage table."""
from pathlib import Path

STAGES = ('scaffold', 'expansion', 'dataset', 'vggt', 'train', 'export')
STAGE_DIRS = {name: f'stage_{i}_{name}' for i, name in enumerate(STAGES, 1)}

def method_root(output):
    root = Path(output).expanduser()
    if not root.is_absolute():
        raise ValueError('output_root must be explicit and absolute')
    if root.is_symlink() or any(p.is_symlink() for p in root.parents):
        raise ValueError('symlink output root/ancestor forbidden')
    return root / 'WorldExplorer' / 'photorealistic'

def scene_root(output, index):
    if type(index) is not int or not 0 <= index <= 9999:
        raise ValueError('source index must fit four digits')
    return method_root(output) / f'index_{index:04}'

def stage_root(output, index, stage):
    return scene_root(output, index) / STAGE_DIRS[stage]

def receipt_path(output, index, stage):
    return method_root(output) / '.records' / f'index_{index:04}' / f'{STAGE_DIRS[stage]}.json'

def stage_plan(output, index):
    artifacts = {
        'scaffold': ['four/{000,002,004,006}.png', 'inpaint/{001,003,005,007}_candidate_000.png', 'final/000.png..007.png'],
        'expansion': ['payload/global_samples.pt', 'payload/img2trajvid/<view>_<trajectory>/transforms.json', 'payload/img2trajvid/<view>_<trajectory>/{input,samples-rgb}/*.png'],
        'dataset': ['payload/img2trajvid/transforms.json', 'payload/img2trajvid/<view>_<trajectory>/{input,samples-rgb}/*.png'],
        'vggt': ['payload/img2trajvid/transforms.json', 'payload/img2trajvid/vggt_pcl.ply', 'payload/img2trajvid/selected_for_vggt/*.png'],
        'train': ['payload/nerfstudio_output/**/config.yml', 'payload/nerfstudio_output/**/nerfstudio_models/*.ckpt'],
        'export': ['payload/exports/splat.ply', 'payload/exports/splat_rotated.ply'],
    }
    result = []
    for i, stage in enumerate(STAGES):
        previous = stage_root(output, index, STAGES[i-1]) if i else None
        target = stage_root(output, index, stage)
        result.append({'stage': stage, 'input': str(previous) if previous else 'directional JSON prompts',
                       'input_files': [str(previous / p) for p in artifacts[STAGES[i-1]]] if previous else ['directional JSON: NWSE'],
                       'output': str(target), 'output_files': [str(target / p) for p in artifacts[stage]]})
    return result

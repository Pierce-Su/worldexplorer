"""Independent full eight-image validation/contact sheet. Requires real PASS receipt."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw
from framing_four import read_pilot, plan, digest


def verify(root, pilot_path):
    root = Path(root)
    c = read_pilot(pilot_path)
    receipt = json.loads((root / 'receipt.json').read_text())
    assert receipt['status'] == 'PASS' and receipt['exit_code'] == 0
    assert (root / 'exit.code').read_text().strip() == '0'
    records = [json.loads(line) for line in (root / 'calls.jsonl').read_text().splitlines()]
    expected = plan(c)
    assert len(records) == len(expected) and records == receipt['records']
    assert receipt['model_load_calls'] == 1 and receipt['cuda_bf16_smoke'] == 'PASS'
    actual_paths = {str(p.relative_to(root)) for arm in ('A', 'B', 'C', 'D') for p in (root / arm).rglob('*.png')}
    desired_paths = {f"{x['arm']}/photorealistic/index_{x['source_index']:04}/stage_1_scaffold/four/{x['position']:03}.png" for x in expected}
    assert actual_paths == desired_paths
    for index in {r['source_index'] for r in records}:
        paired = [r for r in records if r['source_index'] == index]
        assert len(paired) == 4 * len(c.get('scope', {}).get('arms', ['A', 'B']))
        assert len({r['initial_packed_latents']['sha256'] for r in paired}) == 1
    assert len({tuple(r['initial_packed_latents']['shape']) for r in records}) == 1
    assert {r['initial_packed_latents']['dtype'] for r in records} == {'torch.bfloat16'}
    panel = Image.new('RGB', (576 * 4, 608 * (len(expected) // 4)), 'white')
    draw = ImageDraw.Draw(panel)
    images = []
    for i, (record, item) in enumerate(zip(records, expected)):
        assert all(record[k] == v for k, v in item.items())
        assert record['generator_state_sha256_before'] == item['expected_rng']
        path = root / record['output']
        assert record['output'] in desired_paths and digest(path.read_bytes()) == record['png_sha256']
        with Image.open(path) as im:
            im.load()
            assert im.format == 'PNG' and im.size == (576, 576)
            rgb = im.convert('RGB')
        col, row = i % 4, i // 4
        panel.paste(rgb, (576 * col, 608 * row + 32))
        draw.text((576 * col + 8, 608 * row + 9), f"{record['source_index']:04} / {record['arm']}-new / {record['direction']} / {record['position']:03}", fill='black')
        assert panel.crop((576*col, 608*row+32, 576*(col+1), 608*row+608)).tobytes() == rgb.tobytes()
        images.append(dict(path=record['output'], sha256=record['png_sha256'], seconds=record['seconds']))
    target = root / ('comparison-D-new.png' if c.get('scope', {}).get('arms') == ['D'] else 'comparison-Anew-Bnew.png')
    if target.exists():
        with Image.open(target) as old:
            old.load()
            assert old.convert('RGB').tobytes() == panel.tobytes(), 'Refuse changed existing panel'
    else:
        panel.save(target)
    report = {'status': 'PASS', 'images': images, 'image_count': len(images),
              'all_png_decode_576': True, 'exact_plan_and_prompts': True,
              'initial_packed_latents_equal_within_each_scene': True, 'model_loaded_once': True,
              'sheet_native_uncropped_tiles': len(expected), 'sheet_sha256': digest(target.read_bytes()),
              'generation_seconds_sum': sum(x['seconds'] for x in images),
              'load_seconds': receipt['load_seconds'], 'total_seconds': receipt['total_seconds'],
              'visual_assessment': 'NOT PERFORMED by this program',
              'limitations': 'Scene-specific framing bundles; no geometry/traversability, universal success rate or single-word causality claim.'}
    (root / 'independent-verification.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--pilot', required=True)
    args = p.parse_args()
    print(json.dumps(verify(args.run, args.pilot), indent=2))

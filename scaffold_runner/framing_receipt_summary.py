"""Summarize actual local pilot receipts, arithmetic and preserved warning evidence."""
import json
from pathlib import Path

root = Path('/home/pierce/Documents/research/E3DQA/worldexplorer-framing-pilot/runs/t_bc3ecc21-5090')
r = json.loads((root/'receipt.json').read_text())
v = json.loads((root/'independent-verification.json').read_text())
log = (root/'provenance/driver.log').read_text()
print(json.dumps({'cuda': r['torch_cuda'], 'capability': r['capability'], 'gpu': r['gpu'],
                  'vae_tiling': r['vae_tiling'], 'attention_processors': r['attention_processors'],
                  'load_seconds': r['load_seconds'], 'call_sum_seconds': v['generation_seconds_sum'],
                  'call_sum_minutes': v['generation_seconds_sum']/60,
                  'total_seconds': r['total_seconds'], 'total_minutes': r['total_seconds']/60,
                  'preflight_and_other_seconds': r['total_seconds']-v['generation_seconds_sum']-r['load_seconds'],
                  'clip_truncation_warning_count': log.count('CLIP can only handle sequences up to 77 tokens'),
                  'other_warning_lines': [s for s in log.splitlines() if 'warning' in s.lower() or 'warn' in s.lower()],
                  'current_initial_latents_sha256': r['records'][0]['initial_packed_latents']['sha256'],
                  'before_rng_sha256': r['records'][0]['generator_state_sha256_before'],
                  'source_hashes': r['source_hashes']}, indent=2))

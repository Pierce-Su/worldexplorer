# Approved scaffold preservation: t_94368a19

One-off, CPU-only tools for the already generated WorldExplorer scaffold on approved
Vast instance 63672035. They do not generate images, download weights, stop services,
clean caches, or operate other instances. No standalone repository was created.

Local asset root (outside Vault):
`/home/pierce/Documents/research/E3DQA/worldexplorer-results/`
Open `review/index.html` without a server. Complete provenance and reproduction
limitations live in the asset root's `README.md`, not just this Git branch.

## Exercised commands

From this repository, using the existing local Python/Pillow:

```sh
python3 operations/preserve-t_94368a19/preserve.py inventory
python3 operations/preserve-t_94368a19/preserve.py transfer meta
# Original successful 10-scene groups: 0,1,2,3,4,5.
python3 operations/preserve-t_94368a19/preserve.py transfer 0
# Last 10-scene group exceeded wrapper 120s. After checking it had exited and
# source manifest was unchanged, use smaller ranges (ordinal ranges, NOT IDs):
python3 operations/preserve-t_94368a19/preserve.py transfer 60:65
python3 operations/preserve-t_94368a19/preserve.py transfer 65:70
python3 operations/preserve-t_94368a19/document.py
python3 operations/preserve-t_94368a19/audit_review.py
python3 operations/preserve-t_94368a19/audit_review.py links
python3 -m unittest discover -s operations/preserve-t_94368a19 -p 'test_*.py' -v
```

All remote operations go through the exact authorized canonical wrapper/config/ID.
Noninteractive wrapper stdin is DEVNULL, so the reviewed remote helper is passed
as the Python interpreter's program argument, not stdin. Source inventory is
created first; each read-only gzip archive is base64 framed to isolate remote
banners. Group transfer is resumable only when existing bytes match. No differing
file is overwritten. Source symlinks, destination symlinks, unexpected archive
members, non-regular members, and size/hash mismatches are refused. The source
manifest is rehashed again after transfer. Never blindly replay wrapper timeout
commands: inspect the exact helper/source state first and record the recovery.

The audit compares all original size/SHA, all 1960 stage PNG decodes at 576²,
560 final hashes and 70 manifest hashes to independent prior acceptance, validates
the original input SHA and canonical replanned seed/prompt/code contract, and
executes native model-free core.verify(require_final=True). The saved plan70 CLI
presentation includes downstream diagnostic fields that are NOT part of the
scaffold binding; compare its canonical fields, then verify the canonical plan.
The audit imports no model backend, torch, or GPU library.

The review builder makes 70 eight-view JPEG contact sheets and 71 static HTML
pages. All captions/prompts are HTML-escaped. Links expose the original PNGs,
projections, masks, candidate0 and manifests. A source-backed local NWSE mapping
and numeric camera-convention check are included. These are 8 perspective cameras,
not ERP. Basic luminance/SHA/dHash flags are not scientific quality acceptance.
Actual all-70-scene visual inspection belongs to Researcher t_14776e3f.

Proofs and originals are immutable. The first successful audit records its
verification timestamp, so rerunning the complete audit refuses to overwrite
that report with different bytes. For later independent verification use
`finalize.py verify`; for sheet rebuilds call the builder explicitly after
loading the original prompt. No tool silently replaces historical evidence.

Results exercised on minipc: 2414 originals / 1,324,923,116 bytes; 70 source
indices; 560 final PNGs; 1960 stage PNGs fully decoded; all previous 560 final
and 70 manifest hashes match; first eight unchanged; native verify70.
10 preservation safety tests pass. 2454 generated local HTML references exist.
Browser opened offline index, confirmed70 scene cards and70 sheets, opened a scene
with8 image-map tiles/8 original links, and clicked a tile to a decoded576² PNG.
One wrapper timeout was recovered with smaller groups; zero payload SHA/size
errors. No quality approval or resource-release authorization is implied.

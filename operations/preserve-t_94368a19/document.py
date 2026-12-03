"""Local-only snapshot and source-derived preservation README; no GPU imports."""
import json
from pathlib import Path
import subprocess
from collections import Counter

from preserve import ROOT, HERE, immutable, sha

REPO = HERE.parents[1]
REV = '84a4eff1ae1838238e07b3f08687662c32d2f2d7'


def git(*args):
    return subprocess.check_output(['git','-C',str(REPO),*args])


def main():
    names = git('ls-tree','-r','--name-only',REV,'--','scaffold_runner','operations/3090-t_fbdb447d').decode().splitlines()
    inventory = []
    for name in names:
        raw = git('show',REV+':'+name)
        p = ROOT/'provenance/code'/name
        immutable(p,raw)
        inventory.append(dict(path=str(p.relative_to(ROOT)),size=len(raw),sha256=sha(p),git_revision=REV))
    immutable(ROOT/'proof/code-snapshot.json',(json.dumps(inventory,indent=2)+'\n').encode())
    source=json.loads((ROOT/'proof/source-manifest.json').read_text())
    counts=Counter('scene_originals' if e['path'].startswith('WorldExplorer/photorealistic/index_') else 'external_records' if '/.records/' in e['path'] else 'deploy' if '/deploy-' in e['path'] else 'input' for e in source['files'])
    print(json.dumps(dict(code_files=len(inventory),source_counts=counts),indent=2))
    text='''# WorldExplorer scaffold preservation — t_94368a19

Open review/index.html offline. Copy this ENTIRE directory for the originals, all
provenance, and the lightweight viewer. The viewer needs no server, network,
JavaScript framework, model weights, Python environment, or credentials. Code is
preserved under provenance/code; new preservation tools are on the user fork
branch preserve-t_94368a19, not a separate repository.

## What this backup is / is not

The complete existing /workspace/outputs/WorldExplorer/photorealistic tree from
approved RTX3090 instance 63672035 was retrieved, including hidden .records,
all 70 original four-digit source indices and every stage_1_scaffold artifact:
four, inpaint, final, masks, raw projections, technical Plotly HTML, manifests,
generation/event logs. Original PNGs and original receipts were NOT modified.
This is 8 perspective cameras per scene, NOT an ERP panorama or spherical stitch.
Only scaffold executed; no learned SR, video, VGGT, GS training, or expansion was
run for this preservation task. The 576x576 files are native saved dimensions,
not preview resizes. Model weights are deliberately NOT in this backup.

Additional allowlisted originals: provenance/deploy-t_fbdb447d contains the
executed config, plan70, driver, first/batch exit/timings/verified/log evidence,
environment/build/download verification logs and model provenance. The exact
approved prompt sidecar is under provenance/inputs. Original acceptance evidence
is under provenance/prior-verification. Historical operations README and package
freeze are in provenance/code/operations/3090-t_fbdb447d. That historical README
records status at its original time; its statement that bulk was not downloaded
is superseded by THIS preservation proof, not rewritten in the historical file.

Exclusions: model weights/HF cache and credentials, virtualenvs, curated source
images, 704MB PyTorch3D build tree, transient pid/lock files. Generation did not
persist standalone metric-depth arrays or standalone scaffold camera-transform
JSONs; absence is not a transfer omission. The original Plotly diagnostic embeds
camera/point data. Nothing was regenerated to fill unrecorded evidence.

## Proof and transfer method

proof/source-manifest.json was generated on source before transfer and contains
SHA256, size, original absolute path, local relative path for EVERY allowlisted
original. It is also retained remotely at
/workspace/preserve-t_94368a19/source-manifest.json. Source was rehashed before
each archive group and again after retrieval. Transfer used ONLY canonical
vast-ssh --config /home/pierce/.config/vast-ssh/config.json --non-interactive
--id 63672035; no direct ssh/scp. Wrapper remote banners were observed. Explicit
begin/end framing and base64-wrapped gzip archives avoided binary contamination.
Each extracted member's path/type/size/SHA was validated against that inventory;
existing identical bytes may be resumed, differing bytes are never overwritten.
An initial stdin probe produced no payload (wrapper deliberately uses DEVNULL),
then the reviewed CPU-only source helper was passed as interpreter program argv.
No originals were changed by that probe and no payload corruption occurred.
One group (last 10 scenes) exceeded the wrapper's 120s timeout (exit124). Before
resuming, a read-only process check confirmed the archive helper had exited and
the source-manifest SHA was unchanged. Smaller ranges 60:65 and 65:70 then each
returned0 and verified165 originals. Full history: proof/transfer-notes.json.
There was one wrapper error, zero payload hash/size errors, no overwrite/delete.

proof/local-verification.json records the real local all-file size/SHA check,
complete PNG decodes, 576x576 dimensions, 70 unique source indices, 560 final
hashes and 70 manifest hashes compared to prior acceptance, unchanged first 8,
exact prompt SHA, and the model-free native core.verify(require_final=True).
The prompt was replanned locally and compared with the executed plan, including
source indices, prompts, derived seeds, parameters and code_identity. Native
scaffold receipts in .records were independently checked by core.verify.
proof/code-snapshot.json hashes the pinned runner/deployment code and package
freeze copied from the user fork, not from an unversioned remote checkout.
proof/offline-links.json checks all generated HTML local href/src targets.
The source inventory SHA and final report hashes are in proof/SHA256SUMS.

## Executed generation settings (not a new invocation)

User fork runner commit: 203f25aa820b29b5cd6a543b0b8c8f76c198672c.
Operations snapshot: 84a4eff1ae1838238e07b3f08687662c32d2f2d7.
Upstream audited pin: e661fcc71fb6cf087bcd9cc676345e30e11aa6b2.
Runtime source identity is in every manifest binding; local snapshot identity
was checked against the executed plan. Source configs and logs are linked above.

Input prompt SHA256:
9430487a831c93e7ffe14d14175b3c26f6373602ed771017a56897a29e1d6bd6
The sidecar includes original metadata SHA, exact original captions, source
selection, four authored prompts, and added spatial assumptions. No curated
image bulk was retrieved or used as conditioning. For cross-method evaluation,
use original_caption, not adapter-added objects or the directional prose.

Model snapshots (57-file verified inventory in deploy/models-verified.json):
- black-forest-labs/FLUX.1-dev revision 45d95c497444bbaebe766e1528792fc9158c0c3a
- sd2-community/stable-diffusion-2-inpainting revision 5f74973cbb64c8568780732c17f43eb269d63a0d
- depth-anything/Depth-Anything-V2-Metric-Hypersim-Large revision
  79720800638389a78b2defc92caa885104f69974; vitl metric hypersim weight only.
Actual weight hashes are retained; weights must be independently obtained under
their terms to regenerate. This backup is not a self-contained offline inference
environment. No model was loaded or generated by the retrieval tools.

Environment from generation manifests and historical deployment evidence:
Python 3.10.22; torch 2.8.0+cu128; torchvision 0.23.0+cu128; diffusers 0.35.1;
transformers 4.56.2; accelerate 1.10.1; numpy 1.26.4; PyTorch3D 0.7.8 source
V0.7.8/75ebeeaea0908c5527e7b1e305fbc7681382db47; Open3D 0.19.0;
CUDA toolkit 12.8.93; historical observed driver 580.126.09. The generation
manifests preserve remaining package versions. requirements.freeze.txt is an
observed export, NOT a portable lock: its local PyTorch3D build URL is host-bound.
No container digest, full system package lock, cross-hardware determinism, or
bitwise reproducibility guarantee was recorded. Missing evidence remains missing.

Effective four-stage settings: FLUX bfloat16, enable_model_cpu_offload(), attention
slicing (actual effective result retained in manifest stage details), 576x576,
100 inference steps, guidance_scale 3.5, max_sequence_length 512, one image per
prompt. Base seed 0; per-scene seed = int(SHA256(canonical JSON
[0,source_index,"four"])[:15],16). A new CPU torch.Generator with that SAME
scene seed is reset for EACH of the four directions. Exact seed and generator
state hash are in four/generation.jsonl and the per-scene manifest. NWSE prompts
get the eye-level/horizon suffix once; effective strings are in the manifest.

Geometry: Depth Anything V2 metric hypersim ViT-L, max_depth20, float32 depth
network (no half cast in executed loader), CUDA eval; native depth projection,
576 square, FOV60 degrees, T=[0,0,0], point raster radius0.005, 50 points/pixel.
Mask = fully white projected pixels, dilated 2 iterations with 3x3 structure.
Fast inpaint: SD2 float16 + model CPU offload + attention slicing, one candidate
per corner selected at index0, per-corner new CUDA Generator seed0, guidance7,
prompt "blend", original negative prompt containing person/people retained;
50 steps, strength1, eta0 are checked source defaults. Explicit guidance7
OVERRIDES the signature default7.5 recorded in the manifest; do not confuse them.
No CLIP selection, manual candidate grid, quality reroll, or quantization.
No VAE tiling call appears in this executed backend; observed runtime tiling
state was not separately logged. Do not claim an unrecorded tiling configuration.

Actual invocations are the one-shot /workspace/deploy-t_fbdb447d/run_scaffold.py
first then batch under /workspace/env-worldexplorer-t_fbdb447d/bin/python with
HF_HOME=/workspace/.hf_home, HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1; driver
chdir /workspace/worldexplorer-t_fbdb447d/scaffold_runner. first selects index0,
loads FLUX then SD2/depth; batch resumes index0 unchanged and handles 69 pending
scenes stage-major, loading FLUX once then SD2/depth once. Thus there are TWO
successful driver processes, not a single uninterrupted lifetime. First and batch
exit0 evidence is retained; earlier bootstrap failure (wrong lowercase PyTorch3D
tag) remains distinct in env.exit/log and is not reclassified as success.
Driver monotonic timings use CUDA synchronize at stage boundaries; see original
first/batch exit and timing files. UTC absolute generation timestamps/container
identity were not fully captured in those driver records; never infer them from
local file mtimes. Seeds alone cannot guarantee cross-device identical images.

## View mapping and inspection

review/view-mapping.json cites pinned backend/projection/rotation source lines.
000=N, 002=W, 004=S, 006=E are the four independent prompt outputs.
001=NW between N/W, 003=SW between W/S, 005=SE between S/E, 007=NE between E/N
are projected intermediate cameras followed by fast inpaint, not ERP patches.
Odd-camera R_y angles are [315,225,135,45]; W/S/E cloud rotations are
[270,180,90]. Source actually uses RotateAxisAngle(axis="Y") despite a stale
z-axis comment. The row-vector camera convention is checked numerically in the
review builder. Directions are a synthetic local frame, not georeferenced.
At each scene, links expose unmodified raw rotate/mask/candidate PNGs, manifests,
all eight original final images, common caption and all four/effective prompts.

All 70 contact sheets show all eight complete images at 288x288 (50% linear
scale of 576x576) in a 4x2 grid with external 24px labels. JPEG derivatives are
review-only; originals remain PNG and have no overlays. Sheet HTML maps are fixed
size; on a narrow screen use the explicitly labeled original links. No warped
spherical views or fake ERP stitching was performed. review/basic-flags.json
provides mean/stdev luma, exact SHA duplicates, and within-scene 64-bit dHash
pairs Hamming<=4. These are FLAGS, not visual rejection/approval, and similar
views of the same environment are not automatically a failure. No scene has
been excluded, repaired, or rerolled. Researcher task t_14776e3f owns actual
all-70-scene scientific visual inspection and expansion-readiness assessment.

## Safety and disposition

Preservation touched only approved instance63672035, never A6000. No GPU job,
new rental, service restart, stop, destroy, deletion, cache cleanup, or original
image modification was performed. Remote source/environment/caches remain.
After local visual assessment PM must ask the user to decide resource release;
this successful backup is NOT authorization to stop or destroy the instance.
'''
    immutable(ROOT/'README.md',text.encode())


if __name__=='__main__':
    main()

"""Local-only production adapters for the fork's downstream pipeline.

Artifact contract (all paths in returned ``artifacts`` are target-relative):
* expansion: payload/img2trajvid/{000_in,...}/, payload/global_samples.pt.
* dataset: payload/img2trajvid/transforms.json plus copied trajectory images.
* vggt: the same tree, selected_for_vggt/, vggt_pcl.ply and updated transforms.
* train: that dataset plus payload/nerfstudio_output/**/config.yml and checkpoints.
* export: copied training payload plus payload/exports/splat{,_rotated}.ply.
``native/`` holds executable bridges and per-command logs. Prior artifacts are
copied, never linked for writing; absolute JSON/YAML paths are rebased on copy.
Do not move a stage while it is executing. Rebase-on-copy supports stage directory
renaming between executions, using the payload origin recorded in details.json.

Required weights keys: seva (directory with model.safetensors), vae (Diffusers
sd-vae-ft-mse directory), clip (ViT-H-14/laion2b_s32b_b79k checkpoint file), vggt
(HF VGGT-1B directory with config.json and model.safetensors), video_depth
(Video-Depth-Anything-Small video_depth_anything_vits.pth file, used for collision
checks). Extra weights are hashed but not consumed. These are loader substitutions
only, not new native CLI flags. Hub calls are offline and OpenCLIP is given an
actual checkpoint path. VDA sources are copied under target/model at their native
basenames; its weight is a loader-only symlink. Native SEVA's ignored VDA nonzero
exit/CPU-retry behavior is deliberately replaced by fail-closed execution; VDA's
internal load-on-CPU fallback is unchanged. A stage may fail when collision leaves
no generated images; no placeholder is accepted as an inference result.

load/close own no GPU objects. Stage-major orchestration is supported, but native
demo.py initializes SEVA/VAE/CLIP at import: EACH TRAJECTORY is a new subprocess
and model load. VGGT loads once per scene subprocess, training/export each have
their own process. This adapter does not claim model residency across scenes.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Mapping


STAGES = ("expansion", "dataset", "vggt", "train", "export")
SOURCE_FILES = (
    "model/scene_expansion.py", "model/svc_to_nerf_transform_sparse.py",
    "model/sample_images.py", "model/pred_and_align_with_transforms.py",
    "model/run_vggt.py", "model/rotate_ply.py",
    "model/stable-virtual-camera/demo.py", "model/Video-Depth-Anything/run.py",
)
PACKAGES = ("torch", "torchvision", "numpy", "Pillow", "diffusers", "open-clip-torch",
            "huggingface-hub", "safetensors", "fire", "kornia", "einops", "roma",
            "splines", "gradio", "colorama", "imageio", "imageio-ffmpeg", "opencv-python",
            "open3d", "plyfile", "nerfstudio", "gsplat", "tqdm", "scipy", "easydict", "PyYAML")


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(path):
    path = Path(path)
    if not path.exists():
        return {"path": str(path), "missing": True}
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    return {"path": str(path), "files": {
        str(p.relative_to(path)) if path.is_dir() else p.name: _hash(p) for p in files}}


def _require(path, directory=False):
    path = Path(path)
    if not (path.is_dir() if directory else path.is_file() and path.stat().st_size > 0):
        raise FileNotFoundError(f"Required local {'directory' if directory else 'file'} missing/empty: {path}")
    return path


# Extract the native class, not a forked implementation. Importing scene_expansion
# itself would eagerly import Torch, VGGT, Open3D and rotation for trajectory math.
# Preserve the fork's ordering AND its last-trajectory transformation dictionary.
_TRAJECTORIES = r'''
import ast, json, os, shutil
from pathlib import Path
import numpy as np
from PIL import Image
source = Path(options['repo_root']) / 'model/scene_expansion.py'
tree = ast.parse(source.read_text())
node, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TrajectoryTransformer']
exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), globals())
t = TrajectoryTransformer(options['trajectories'], options['payload'],
    input_folder=options['final'], trajectory_order=options['trajectory_order'],
    translation_scaling_factor=options['translation_scaling'],
    num_images_for_vggt=options['num_images_for_vggt'])
originals = {kind: t.load_transforms(str(Path(options['trajectories']) / kind))
             for kind in options['trajectory_order']}
wrappers = []
for kind, transforms in originals.items():
    wrappers.append(t.create_trajectory_folder('000', kind, transforms, {'000': np.eye(4).tolist()}))
transformations = {}
for kind, transforms in originals.items():
    initial = {Path(f['file_path']).stem: f['transform_matrix'] for f in transforms['frames'][:8]}
    transformations = {image: t.compute_transformation_matrix(initial['000'], initial[image])
                       for image in t.initial_images if image != '000'}
for image in t.initial_images[1:]:
    for kind, transforms in originals.items():
        wrappers.append(t.create_trajectory_folder(image, kind, transforms, transformations))
Path(options['native'], 'wrappers.json').write_text(json.dumps(wrappers))
'''

_VIDEO = r'''
import runpy, subprocess
# The fork calls python3 model/Video-Depth-Anything/run.py relative to cwd
# and ignores failure. Keep its arguments but bind the configured interpreter,
# use the stage-local native tree, and never continue on a failed depth process.
original_run = subprocess.run
def checked_native_run(command, *args, **kwargs):
    if isinstance(command, (list, tuple)) and len(command) > 1 and command[1] == 'model/Video-Depth-Anything/run.py':
        requested = list(command)
        command = [sys.executable, str(Path(options['native']).parent / command[1])] + list(command[2:])
        result = original_run(command, *args, **kwargs)
        path = Path(options['nested_commands'])
        records = json.loads(path.read_text()) if path.exists() else []
        records.append({'argv': command, 'native_requested_argv': requested,
                        'cwd': os.getcwd(), 'returncode': result.returncode})
        path.write_text(json.dumps(records, indent=2))
        if result.returncode:
            print(result.stdout or '', flush=True)
            print(result.stderr or '', file=sys.stderr, flush=True)
            raise subprocess.CalledProcessError(result.returncode, command, result.stdout, result.stderr)
        return result
    return original_run(command, *args, **kwargs)
subprocess.run = checked_native_run
sys.path.insert(0, str(Path(options['repo_root']) / 'model/stable-virtual-camera'))
import seva.utils
original_load = seva.utils.load_model
def local_seva(*args, **kwargs):
    if args or 'pretrained_model_name_or_path' in kwargs:
        raise RuntimeError('Unexpected native SEVA loader contract')
    return original_load(pretrained_model_name_or_path=options['weights']['seva'], **kwargs)
seva.utils.load_model = local_seva
from diffusers.models import AutoencoderKL
original_vae = AutoencoderKL.from_pretrained
@classmethod
def local_vae(cls, name, *args, **kwargs):
    if name != 'stabilityai/sd-vae-ft-mse':
        raise RuntimeError('Unexpected native VAE identity: ' + str(name))
    return original_vae(options['weights']['vae'], *args, local_files_only=True, **kwargs)
AutoencoderKL.from_pretrained = local_vae
import open_clip
original_clip = open_clip.create_model_and_transforms
def local_clip(name, *args, **kwargs):
    if name != 'ViT-H-14' or kwargs.get('pretrained') != 'laion2b_s32b_b79k':
        raise RuntimeError('Unexpected native CLIP identity')
    kwargs['pretrained'] = options['weights']['clip']
    return original_clip(name, *args, **kwargs)
open_clip.create_model_and_transforms = local_clip
sys.argv = [str(Path(options['repo_root']) / 'model/stable-virtual-camera/demo.py')] + options['demo_args']
runpy.run_path(sys.argv[0], run_name='__main__')
'''

_VGGT = r'''
sys.path.insert(0, str(Path(options['repo_root']) / 'model/vggt'))
from model.sample_images import select_images_for_vggt
select_images_for_vggt(options['dataset'], max_images=options['num_images_for_vggt'])
from vggt.models.vggt import VGGT
original_vggt = VGGT.from_pretrained
@classmethod
def local_vggt(cls, name, *args, **kwargs):
    if name != 'facebook/VGGT-1B':
        raise RuntimeError('Unexpected native VGGT identity: ' + str(name))
    return original_vggt(options['weights']['vggt'], *args, local_files_only=True, **kwargs)
VGGT.from_pretrained = local_vggt
from model.pred_and_align_with_transforms import run_vggt_and_align
run_vggt_and_align(options['dataset'])
'''

_EXPORT = r'''
# PyYAML represents pathlib objects as tagged *sequences of components*, not
# necessarily a scalar path. Rebase nodes without constructing Python objects
# (or importing models) and preserve all Nerfstudio config tags and options.
import yaml
from yaml.nodes import ScalarNode, SequenceNode, MappingNode
roots = sorted(options['previous_payload_roots'], key=len, reverse=True)
def rebase_string(value):
    for root in roots:
        if value == root or value.startswith(root + '/'):
            return options['payload'] + value[len(root):]
    return value
def rebase_node(node):
    if isinstance(node, SequenceNode):
        if node.tag in ('tag:yaml.org,2002:python/object/apply:pathlib.PosixPath',
                        'tag:yaml.org,2002:python/object/apply:pathlib.Path'):
            old = str(Path(*(part.value for part in node.value)))
            new = rebase_string(old)
            if new != old:
                node.value = [ScalarNode('tag:yaml.org,2002:str', part) for part in Path(new).parts]
        else:
            for value in node.value: rebase_node(value)
    elif isinstance(node, MappingNode):
        for key, value in node.value: rebase_node(value)
    elif isinstance(node, ScalarNode) and isinstance(node.value, str):
        node.value = rebase_string(node.value)
config = Path(options['config'])
node = yaml.compose(config.read_text())
rebase_node(node)
config.write_text(yaml.serialize(node))
# Native workaround for nerfstudio #3683/#3711, retained verbatim in effect.
os.environ['NERFSTUDIO_DISABLE_TORCH_COMPILE'] = '1'
import torch
original_load = torch.load
torch.load = lambda *a, **k: original_load(*a, **{**k, 'weights_only': False})
sys.argv = ['ns-export', 'gaussian-splat', '--load-config', options['config'],
            '--output-dir', options['exports']]
from nerfstudio.scripts.exporter import entrypoint
entrypoint()
'''

_HEADER = r'''
import os, sys, json, importlib.metadata
from pathlib import Path
options = json.loads(Path(sys.argv[1]).read_text())
sys.path.insert(0, options['repo_root'])
versions = {}
for package in options['packages']:
    try: versions[package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError: versions[package] = 'NOT INSTALLED'
Path(options['runtime_info']).write_text(json.dumps({'python': sys.version, 'executable': sys.executable,
    'versions': versions}, indent=2))
'''


class DownstreamBackend:
    """Native downstream execution; initialization and identity use stdlib only.

    ``config`` may be a mapping or an attribute object. load(stage) checks local
    inputs, never imports models. Nonzero child exits raise CalledProcessError;
    zero exits must still produce validated native artifacts before success.
    """

    def __init__(self, config):
        get = config.get if isinstance(config, Mapping) else lambda k, default=None: getattr(config, k, default)
        root = get("repo_root")
        if root is None:
            raise ValueError("downstream config.repo_root is required")
        self.repo = Path(root).expanduser().resolve()
        self.trajectories = Path(get("trajectories") or self.repo / "predefined_trajectories").expanduser().resolve()
        self.order = list(get("trajectory_order") or ["in", "left", "right", "up"])
        if not self.order or len(set(self.order)) != len(self.order) or any(
                not isinstance(t, str) or not t or Path(t).name != t or t in (".", "..") for t in self.order):
            raise ValueError("trajectory_order must contain unique trajectory basenames")
        self.scaling = float(get("translation_scaling", 3.0))
        if not math.isfinite(self.scaling):
            raise ValueError("translation_scaling must be finite")
        self.num_images = get("num_images_for_vggt", 40)
        if isinstance(self.num_images, bool) or not isinstance(self.num_images, int) or self.num_images <= 0:
            raise ValueError("num_images_for_vggt must be a positive integer")
        self.python = str(get("python") or sys.executable)
        self.ns_train = str(get("ns_train") or "ns-train")
        self.weights = {str(k): str(Path(v).expanduser().resolve()) for k, v in (get("weights") or {}).items()}
        self.stage = None
        self._cached_identity = None

    @property
    def identity(self):
        if self._cached_identity is None:
            sources = {}
            for relative in SOURCE_FILES:
                sources[relative] = _hash(_require(self.repo / relative))
            # Include transitive native model and geometry code, not just entrypoints.
            for directory in ("model/stable-virtual-camera/seva", "model/vggt/vggt",
                              "model/Video-Depth-Anything/video_depth_anything", "model/Video-Depth-Anything/utils"):
                _require(self.repo / directory, directory=True)
                for path in sorted((self.repo / directory).rglob("*.py")):
                    sources[str(path.relative_to(self.repo))] = _hash(path)
            for path in (self.repo / "model/stable-virtual-camera/check_for_collision.py", Path(__file__)):
                sources[str(path)] = _hash(_require(path))
            tools = {}
            for name, executable in (("python", self.python), ("ns_train", self.ns_train)):
                resolved = shutil.which(executable)
                tools[name] = {"requested": executable, "resolved": resolved,
                               "sha256": _hash(resolved) if resolved else None}
            versions = {}
            for package in PACKAGES:
                try:
                    versions[package] = importlib.metadata.version(package)
                except importlib.metadata.PackageNotFoundError:
                    versions[package] = "NOT INSTALLED"
            self._cached_identity = {
                "runner_python": sys.version, "runner_package_versions": versions,
                "backend": "native-downstream-local-only/v1", "repo_root": str(self.repo),
                "sources_sha256": sources, "tools": tools,
                "models": {key: _identity(value) for key, value in sorted(self.weights.items())},
                "trajectories": {kind: _identity(self.trajectories / kind) for kind in self.order},
                "parameters": {"trajectory_order": self.order, "translation_scaling": self.scaling,
                               "num_images_for_vggt": self.num_images},
                "model_load_boundary": "video: per trajectory; VGGT: per scene; train/export: per process",
            }
        return self._cached_identity

    def _weight(self, key, directory=False, files=()):
        if key not in self.weights:
            raise ValueError(f"Missing required local downstream weight: weights.{key}")
        path = _require(self.weights[key], directory)
        for name in files:
            _require(path / name)
        return path

    def load(self, stage):
        if stage not in STAGES:
            raise ValueError(f"Unknown downstream stage: {stage}")
        if not shutil.which(self.python):
            raise FileNotFoundError(f"Python executable not found: {self.python}")
        if stage == "expansion":
            for name in ("model/scene_expansion.py", "model/stable-virtual-camera/demo.py"):
                _require(self.repo / name)
            self._weight("seva", True, ("model.safetensors",))
            self._weight("vae", True, ("config.json",))
            self._weight("clip")
            self._weight("video_depth")
            _require(self.repo / "model/Video-Depth-Anything/run.py")
            for directory in ("video_depth_anything", "utils"):
                _require(self.repo / "model/Video-Depth-Anything" / directory, True)
            self._check_trajectories()
        elif stage == "dataset":
            _require(self.repo / "model/svc_to_nerf_transform_sparse.py")
        elif stage == "vggt":
            self._weight("vggt", True, ("config.json", "model.safetensors"))
            for name in ("model/sample_images.py", "model/pred_and_align_with_transforms.py",
                         "model/run_vggt.py", "model/vggt/vggt/models/vggt.py"):
                _require(self.repo / name)
        elif stage == "train" and not shutil.which(self.ns_train):
            raise FileNotFoundError(f"Native ns-train executable not found: {self.ns_train}")
        elif stage == "export":
            _require(self.repo / "model/rotate_ply.py")
        self.stage = stage

    def close(self):
        self.stage = None  # All model ownership is in checked, synchronous children.

    def _check_trajectories(self):
        for kind in self.order:
            path = _require(self.trajectories / kind / "transforms.json")
            frames = json.loads(path.read_text()).get("frames", [])
            if len(frames) <= 8 or [Path(f["file_path"]).name for f in frames[:8]] != [f"{i:03}.png" for i in range(8)]:
                raise ValueError(f"Trajectory must begin with ordered 000.png..007.png and have targets: {path}")
            names = [Path(f["file_path"]).name for f in frames]
            if len(set(names)) != len(names):
                raise ValueError(f"Duplicate native trajectory image basenames: {path}")
            for frame in frames:
                matrix = frame.get("transform_matrix", [])
                if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
                    raise ValueError(f"Native trajectory requires 4x4 matrices: {path}")
                if not all(isinstance(v, (int, float)) and math.isfinite(v) for row in matrix for v in row):
                    raise ValueError(f"Non-finite trajectory pose: {path}")

    def _run(self, command, target, commands):
        command = [str(x) for x in command]
        log = target / "native" / f"command-{len(commands):03}.log"
        record = {"argv": command, "cwd": str(target), "log": str(log.relative_to(target))}
        commands.append(record)
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_DATASETS_OFFLINE="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
        # Preserve the environment's GPU selection. No CUDA initialization here.
        env["PYTHONPATH"] = str(self.repo) + os.pathsep + env.get("PYTHONPATH", "")
        with log.open("wb") as output:
            result = subprocess.run(command, cwd=target, env=env, stdout=output, stderr=subprocess.STDOUT)
        record["returncode"] = result.returncode
        (target / "native" / "commands.json").write_text(json.dumps(commands, indent=2))
        if result.returncode:
            raise subprocess.CalledProcessError(result.returncode, command, output=f"See {log}")

    def _bridge(self, name, body, options, target, commands):
        script = target / "native" / f"{name}.py"
        settings = target / "native" / f"{name}.json"
        script.write_text(_HEADER + body)
        nested = target / "native" / f"{name}-nested-commands.json"
        options = dict(options, repo_root=str(self.repo), weights=self.weights, packages=PACKAGES,
                       nested_commands=str(nested),
                       runtime_info=str(target / "native" / f"{name}-runtime.json"))
        settings.write_text(json.dumps(options, indent=2))
        self._run([self.python, str(script), str(settings)], target, commands)
        if nested.is_file():
            commands.extend(json.loads(nested.read_text()))
            (target / "native/commands.json").write_text(json.dumps(commands, indent=2))

    @staticmethod
    def _relocate(payload, old_roots):
        """Rebase exact path prefixes only, including nested JSON frame paths."""
        replacements = sorted({str(p).rstrip("/") for p in old_roots}, key=len, reverse=True)
        def rewrite(value):
            if isinstance(value, str):
                for old in replacements:
                    if value == old or value.startswith(old + "/"):
                        return str(payload) + value[len(old):]
                return value
            if isinstance(value, list):
                return [rewrite(v) for v in value]
            if isinstance(value, dict):
                return {k: rewrite(v) for k, v in value.items()}
            return value
        for path in payload.rglob("*.json"):
            data = json.loads(path.read_text())
            path.write_text(json.dumps(rewrite(data), indent=2))
        # Nerfstudio config YAML contains Python object tags. Do not deserialize
        # those in the runner; retain all tags/options and change only path roots.
        for path in payload.rglob("config.yml"):
            text = path.read_text()
            for old in replacements:
                text = text.replace(old + "/", str(payload) + "/")
                # pathlib.PosixPath serialization may end the path at the root.
                text = text.replace("- " + old + "\n", "- " + str(payload) + "\n")
            path.write_text(text)

    def _copy_previous(self, previous, payload, whole=False):
        source = _require(previous / "payload", True)
        old_roots = [source]
        details = previous / "details.json"
        if details.is_file():
            origin = json.loads(details.read_text()).get("payload_origin")
            if origin:
                old_roots.append(Path(origin))
        if whole:
            shutil.copytree(source, payload)
        else:
            payload.mkdir()
            shutil.copytree(_require(source / "img2trajvid", True), payload / "img2trajvid")
        self._relocate(payload, old_roots)
        return [str(root) for root in old_roots]

    @staticmethod
    def _dataset_check(dataset, pcl=False):
        data = json.loads(_require(dataset / "transforms.json").read_text())
        if not data.get("frames"):
            raise ValueError(f"Native dataset contains no frames: {dataset}")
        for frame in data["frames"]:
            image = Path(frame["file_path"])
            image = image if image.is_absolute() else dataset / image
            _require(image)
            if not image.resolve().is_relative_to(dataset.resolve()):
                raise ValueError(f"Dataset image escaped stage-local payload: {image}")
        if pcl:
            cloud = _require(dataset / "vggt_pcl.ply")
            if Path(data.get("ply_file_path", "")).resolve() != cloud.resolve():
                raise ValueError("VGGT transforms do not reference stage-local vggt_pcl.ply")
        return data

    @staticmethod
    def _training_run(payload):
        candidates = [p for p in (payload / "nerfstudio_output").rglob("config.yml")
                      if list((p.parent / "nerfstudio_models").glob("*.ckpt"))]
        if len(candidates) != 1:
            raise RuntimeError(f"Expected exactly one native training config with checkpoints; found {len(candidates)}")
        return candidates[0]

    def execute(self, stage, scene, target: Path, previous: Path):
        if self.stage != stage:
            raise RuntimeError(f"Call load({stage!r}) before execute; loaded={self.stage!r}")
        target, previous = Path(target).resolve(), Path(previous).resolve()
        if target == previous or target.is_relative_to(previous) or previous.is_relative_to(target):
            raise ValueError("Stage target and previous must be separate directories")
        target.mkdir(parents=True, exist_ok=True)
        if (target / "payload").exists() or (target / "native").exists():
            raise FileExistsError(f"Refusing to reuse downstream workspace: {target}")
        (target / "native").mkdir()
        payload = target / "payload"
        dataset = payload / "img2trajvid"
        commands, artifacts = [], []
        options = {"payload": str(payload), "native": str(target / "native"),
                   "trajectories": str(self.trajectories), "trajectory_order": self.order,
                   "translation_scaling": self.scaling, "num_images_for_vggt": self.num_images}
        if stage == "expansion":
            final = _require(previous / "final", True)
            payload.mkdir()
            local_final = payload / "final"
            local_final.mkdir()
            for i in range(8):
                shutil.copy2(_require(final / f"{i:03}.png"), local_final / f"{i:03}.png")
            options["final"] = str(local_final)
            # VDA resolves its checkpoint relative to __file__, unlike SEVA's
            # configurable loaders. Copy source verbatim and expose a read-only
            # weight symlink under the exact native hardcoded basename.
            depth_source = self.repo / "model/Video-Depth-Anything"
            depth_local = target / "model/Video-Depth-Anything"
            for source in sorted(depth_source.rglob("*.py")):
                if any(part in (".git", "__pycache__", "checkpoints") for part in source.relative_to(depth_source).parts):
                    continue
                destination = depth_local / source.relative_to(depth_source)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
            (depth_local / "checkpoints").mkdir(parents=True)
            (depth_local / "checkpoints/video_depth_anything_vits.pth").symlink_to(self.weights["video_depth"])
            self._bridge("trajectories", _TRAJECTORIES, options, target, commands)
            wrappers = json.loads((target / "native/wrappers.json").read_text())
            if len(wrappers) != 8 * len(self.order):
                raise RuntimeError("Native trajectory generation produced an incomplete wrapper set")
            for index, wrapper in enumerate(wrappers):
                args = ["--data_path", wrapper, "--task", "img2trajvid", "--cfg", "3.0,2.3",
                        "--use_traj_prior", "True", "--L_short", "576", "--chunk_strategy", "interp",
                        "--num_inputs", "8", "--work_dir", str(payload), "--global_samples_file",
                        str(payload / "global_samples.pt"), "--translation_scaling_factor", str(self.scaling)]
                self._bridge(f"video-{index:03}", _VIDEO, dict(options, demo_args=args), target, commands)
                name = Path(wrapper).name.removesuffix("_wrapper")
                self._dataset_check(dataset / name)
            _require(payload / "global_samples.pt")
            artifacts = ["payload/img2trajvid", "payload/global_samples.pt"]
        else:
            options["previous_payload_roots"] = self._copy_previous(previous, payload, whole=stage == "export")
            if stage == "dataset":
                self._run([self.python, str(self.repo / "model/svc_to_nerf_transform_sparse.py"),
                           "-r", str(dataset)], target, commands)
                self._dataset_check(dataset)
                artifacts = ["payload/img2trajvid/transforms.json"]
            elif stage == "vggt":
                data = self._dataset_check(dataset)
                # Native selector groups by immediate parent ('samples-rgb'), not
                # trajectory id; preserve this behavior and its non-strict budget.
                groups = {}
                for frame in data["frames"]:
                    path = frame["file_path"]
                    if "input" not in path:
                        groups.setdefault(Path(path).parent.name, []).append(path)
                if not groups:
                    raise ValueError("Native VGGT selection requires generated trajectory frames")
                allowed = self.num_images // len(groups)
                if allowed == 0 or any(len(images) // allowed == 0 for images in groups.values()):
                    raise ValueError("Native VGGT selector would divide by zero or use stride=0; adjust num_images_for_vggt")
                self._bridge("vggt", _VGGT, dict(options, dataset=str(dataset)), target, commands)
                self._dataset_check(dataset, pcl=True)
                _require(dataset / "selected_for_vggt", True)
                artifacts = ["payload/img2trajvid/transforms.json", "payload/img2trajvid/vggt_pcl.ply",
                             "payload/img2trajvid/selected_for_vggt"]
            elif stage == "train":
                self._dataset_check(dataset, pcl=True)
                # Only the experiment label is adapted; all scientific flags are
                # the fork's native scene_expansion.py command, including spelling.
                experiment = str(scene.get("scene_id", scene.get("id", "scene"))) if isinstance(scene, Mapping) else str(scene)
                if not experiment or Path(experiment).name != experiment or experiment in (".", ".."):
                    raise ValueError("Scene experiment identifier must be a nonempty basename")
                command = [self.ns_train, "splatfacto-big", "--data", str(dataset), "--output-dir",
                           str(payload / "nerfstudio_output"), "--experiment-name", experiment,
                           "--vis", "tensorboard", "--steps_per_eval_image", "5000",
                           "--steps_per_eval_all_images", "1000000", "--pipeline.model.camera-optimizer.mode", "off",
                           "--pipeline.model.strategy", "mcmc", "--pipeline.model.rasterize_mode", "antialiased",
                           "--pipeline.model.use_scale_regularization", "True", "--pipeline.model.max_gauss_ratio", "5.0",
                           "--pipeline.model.cull_scale_thresh", "0.1", "--pipeline.model.cull_screen_size", "0.1",
                           "nerfstudio-data", "--eval_mode", "all"]
                self._run(command, target, commands)
                run = self._training_run(payload)
                artifacts = [str(run.relative_to(target)), str((run.parent / "nerfstudio_models").relative_to(target))]
            elif stage == "export":
                self._dataset_check(dataset, pcl=True)
                config = self._training_run(payload)
                exports = payload / "exports"
                exports.mkdir()
                self._bridge("export", _EXPORT, dict(options, config=str(config), exports=str(exports)), target, commands)
                _require(exports / "splat.ply")
                self._run([self.python, str(self.repo / "model/rotate_ply.py"), str(exports / "splat.ply"),
                           str(exports / "splat_rotated.ply")], target, commands)
                _require(exports / "splat_rotated.ply")
                artifacts = ["payload/exports/splat.ply", "payload/exports/splat_rotated.ply"]
        details = {"stage": stage, "artifacts": artifacts, "payload_origin": str(payload),
                   "effective_commands": commands, "model_load_boundary":
                   "video per trajectory subprocess; VGGT per scene subprocess; train/export separate subprocesses",
                   "local_weights_only": True}
        (target / "details.json").write_text(json.dumps(details, indent=2))
        return details

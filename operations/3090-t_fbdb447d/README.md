# 3090 scaffold deployment — task t_fbdb447d

這是已授權 instance 63672035 的一次性操作紀錄，不是通用自動部署器。
未修改既有 scaffold/vendor 科學設定；未執行 downstream；不得直接用原生 `worldexplorer.py generate`。

## 已實測環境

- `/workspace/env-worldexplorer-t_fbdb447d/bin/python`: CPython 3.10.22。
- torch 2.8.0+cu128、torchvision 0.23.0+cu128、CUDA toolkit 12.8.93。
- PyTorch3D 0.7.8：官方 tag **V0.7.8**，commit `75ebeeaea0908c5527e7b1e305fbc7681382db47`。
- diffusers 0.35.1、transformers 4.56.2、accelerate 1.10.1、numpy 1.26.4、Open3D 0.19.0。
- 全部已安裝版本見 requirements.freeze.txt；其中 PyTorch3D 為本機 source-build URL，不能當作可攜式 lock 直接跨主機安裝。
- 原 `/venv/main` 和既有 backup/cache 未修改。所有新增 env、模型及資料在 `/workspace`。

`setup_env.py` 是實際首輪 bootstrap 的歷史原稿；最後 clone 用錯不存在的小寫 v0.7.8 而 exit1，已核官方 tag 後單獨修正，未重灌 torch。
重現時以以下已實際成功的步驟取代該 clone/build（先完成原稿前面的 venv/package 安裝）：

```sh
cd /workspace/deploy-t_fbdb447d
git clone --branch V0.7.8 --depth 1 https://github.com/facebookresearch/pytorch3d.git pytorch3d
# HEAD must be 75ebeeaea0908c5527e7b1e305fbc7681382db47
CUDA_HOME=/usr/local/cuda FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=4 \
  /workspace/env-worldexplorer-t_fbdb447d/bin/python -m pip install --no-build-isolation --no-deps ./pytorch3d
```

Native build耗時410.377s。未聲稱做過第二台 clean-room build。此機 cgroup RAM limit 為64756908032 bytes。

## 模型及輸入

一律 `HF_HOME=/workspace/.hf_home`；登入由使用者互動操作，不複製或保存 token。

- FLUX.1-dev 完整 snapshot，revision `45d95c497444bbaebe766e1528792fc9158c0c3a`。
- sd2-community/stable-diffusion-2-inpainting 完整 snapshot，revision `5f74973cbb64c8568780732c17f43eb269d63a0d`。
- depth-anything/Depth-Anything-V2-Metric-Hypersim-Large，revision `79720800638389a78b2defc92caa885104f69974`，只取 `depth_anything_v2_metric_hypersim_vitl.pth`。
- `verify_models.py` 實算57 files / 85,144,439,871 bytes，檢查HF固定revision inventory/size及所有LFS SHA256；明細見 models-verified.json。
- 正式 input `/workspace/inputs/worldexplorer_photorealistic70_four_directions.v1.json` 唯讀，SHA256 `9430487a831c93e7ffe14d14175b3c26f6373602ed771017a56897a29e1d6bd6`。
- `plan` 實測70景，執行前沒有建立 outputs。
- 模型snapshot下載經單一 `/workspace/models/.worldexplorer-download.lock` owner序列化；沒有下載SEVA/VGGT/video。

## 實際驗證

`smoke.py` 在上述 Python 實跑：pip check、CUDA matrix multiplication、PyTorch3D GPU point rasterization/compositing、實際SD2 checkpoint loader/CPU offload/attention slice、metric depth strict load+CUDA forward；49 CPU regression tests通過。FLUX由首景真loader及sampler驗證。

```sh
HF_HOME=/workspace/.hf_home /workspace/env-worldexplorer-t_fbdb447d/bin/python /workspace/deploy-t_fbdb447d/smoke.py
```

這會使用GPU；先確認無其他compute job，不可在生成時同時跑。

## 執行及監督

`run_scaffold.py first|batch` 為一次性driver，路徑固定於此機。必須先完成downloads及smoke、確認GPU無競爭，並以detached subprocess或tmux包住，將stdout/stderr保存為 `<phase>.log`、PID保存為 `<phase>.pid`。driver的finally寫 `<phase>.exit.json`；exit0後仍須讀回verified結果及檢視首景contact sheet。worker持續監督，不能只看到PID就宣稱完成。

- first: index0000 only，four+depth/projection/fast inpaint+final verify。
- batch: 全70景stage-major，明確resume；驗證首景identity/實體後skip，不重生。每stage跨69個pending scenes只載一次模型。
- 所有輸出 `/workspace/outputs/WorldExplorer/photorealistic/index_xxxx/stage_1_scaffold/`，包含four、inpaint、final、manifest及外部receipt。
- 不改NWSE prompts、seed、576²、100 steps、fast per-corner seed0/guidance7、depth或backbone；沒有量化。
- 首景8張576² PNG/hash/manifest已通過。agent實際看contact sheet，無空白/全黑/崩壞，room type/materials一致；獨立方向存在重複構圖，odd views局部透視/家具扭曲。這不是人類研究品質核可，沒有重抽。
- 批次啟動時尚未完成70景。不能把首景或CPU tests當作整批完成；最終狀態須依remote exit/完整verify更新。

## 首景計時（monotonic、GPU同步）

- identity/完整model hashing 100.803s。
- FLUX load 8.017s，four 371.543s。
- SD2/depth load 12.502s，depth+projection+4 fast inpaint 35.000s。
- verify 0.267s。
- driver端到端535.325s（8.922min）；不含安裝/下載/編譯。
- torch peak allocated four 24,009,432,576 bytes；不是整張卡的總VRAM峰值。
- 首景外推餘69景約7.83h（每stage模型load各算一次）；屬保守估計，不是warm throughput實測或完成保證。

首景詳細 timing與driver hash見 first.exit.json。官方README的約5分鐘/scene只是官方估計，並非本次結果。

## 保留邊界

bulk輸出只留遠端，未授權下載整批；只取小contact sheet/必要logs。沒有stop/destroy instance。後續收取或關機由PM向使用者確認。

# WorldExplorer 分階段操作（CPU 已驗證；GPU 未執行）

## 入口與設定

以下命令均從 fork／portable 解壓根目錄的 `scaffold_runner/` 執行。CPU 本機只跑 help/plan/validate/verify/tests；所有生成命令是未來已授權 GPU 主機的操作說明，本次沒有執行。複製 `config.example.json` 到自己的設定檔，填本地路徑；不要把權重或輸出放 Vault。output_root 尚未指定，因此範例必須由操作者填入絕對 OUT，沒有 repo/task-ID 隱藏預設。

```sh
cd /path/to/worldexplorer/scaffold_runner
CFG=/path/to/run-config.json
INPUT=/path/to/worldexplorer_photorealistic70_four_directions.v1.json
OUT=/approved/absolute/output-root
```

正式唯讀 INPUT：`/home/pierce/Documents/research/E3DQA/worldexplorer-inputs/vv-t-directional-prompts-v1/worldexplorer_photorealistic70_four_directions.v1.json`；SHA256 `9430487a831c93e7ffe14d14175b3c26f6373602ed771017a56897a29e1d6bd6`。程式包不含該 JSON／原圖。scenes=null 表全部；CLI `--scene` 可重複且覆蓋設定。

## 最小操作順序（每條用途／預期）

```sh
# CPU：列入口；不載模型。
python -m scaffold --help
# CPU：驗 JSON/config、列每景六stage I/O；70景或選0/501。均不建OUT、不讀權重。
python -m scaffold plan --config "$CFG" --input "$INPUT" --output-root "$OUT"
python -m scaffold validate --config "$CFG" --input "$INPUT" --output-root "$OUT" --scene 0 --scene 501 --full
# 未來GPU：只做四圖；同stage跨景只載一次FLUX。保留人工檢視停點。
python -m scaffold four --config "$CFG" --input "$INPUT" --output-root "$OUT"
# 未來GPU：驗前四圖後只載SD2/depth，fast四次補圖，形成八張final；不重新載FLUX。
python -m scaffold inpaint --config "$CFG" --input "$INPUT" --output-root "$OUT" --resume
# CPU：完整八圖實體/hash檢查。
python -m scaffold verify --config "$CFG" --input "$INPUT" --output-root "$OUT" --require-final
# 未來GPU：既有八圖後續單stage，無FLUX載入；接著各stage可獨立呼叫。
python -m scaffold expansion --config "$CFG" --input "$INPUT" --output-root "$OUT"
python -m scaffold dataset --config "$CFG" --input "$INPUT" --output-root "$OUT"
python -m scaffold vggt --config "$CFG" --input "$INPUT" --output-root "$OUT"
python -m scaffold train --config "$CFG" --input "$INPUT" --output-root "$OUT"
python -m scaffold export --config "$CFG" --input "$INPUT" --output-root "$OUT"
# 未來GPU：全新OUT明確跑完整鏈；既有結果需加--resume。
python -m scaffold run --config "$CFG" --input "$INPUT" --output-root "$OUT" --full
# 未來GPU：從八圖往後，已完成stage驗證後no-op，缺少未完成stage才執行。
python -m scaffold run --config "$CFG" --input "$INPUT" --output-root "$OUT" --from expansion --to export --resume
# CPU：驗完整鏈到Gaussian PLY；不載權重，只核驗已記錄identity/檔案。
python -m scaffold verify --config "$CFG" --input "$INPUT" --output-root "$OUT" --full
```

`run`／`all` 預設都只到 scaffold，並非 full；`--stage train` 等可重複且依stage表排序。單stage不自動補前置stage；缺前置實體先失敗再 load/execute。`--from/--to` 不與 `--stage` 混用。模型／路徑由共用config傳入；另支援 scaffold 的 `--flux/--inpaint-model/--depth`。plan 未指定OUT時只顯示 `/<output_root>` 符號路徑，執行不接受這個隱藏預設。

## 正式 tree（index保留原來源四位數，無scene_type資料夾）

```text
<output_root>/WorldExplorer/photorealistic/
├── .records/index_0000/stage_{1..6}_*.json  # 外部receipt；整scene/stage遺失仍拒重生
└── index_0000/
    ├── stage_1_scaffold/{manifest.json,events.jsonl,four/,inpaint/,final/000.png..007.png}
    ├── stage_2_expansion/{payload/{final/,global_samples.pt,img2trajvid/,...wrappers},native/,details.json,...}
    ├── stage_3_dataset/{payload/img2trajvid/{transforms.json,...images},native/,...}
    ├── stage_4_vggt/{payload/img2trajvid/{transforms.json,vggt_pcl.ply,selected_for_vggt/,...},native/,...}
    ├── stage_5_train/{payload/{img2trajvid/,nerfstudio_output/**/{config.yml,nerfstudio_models/*.ckpt}},native/,...}
    └── stage_6_export/{payload/{exports/{splat.ply,splat_rotated.ply},...training-copy},native/,...}
```

stage2–6 各有 effective-config.json、details.json、complete.json，native/ 保存實際command、runtime版本與logs。原生硬編 basename 保留在stage內，不污染原repo。下stage複製前stage檔案並 rebasing JSON／Nerfstudio YAML paths，不原地改前stage；代價是複製資料／checkpoint，先確保磁碟足夠。不要執行中搬移stage。

## I/O 與真實接點（非模型重寫）

| stage | 必需輸入／形狀 | 真實執行／依賴 | 成功輸出 |
|---|---|---|---|
| 1 scaffold | 核定sidecar，NWSE四段；source index不重編 | vendor官方four＋projection；FLUX本地snapshot、SD2 snapshot、metric hypersim vitl；相容torch/CUDA/diffusers/PyTorch3D/Open3D等 | four 000/002/004/006，fast奇數各一張，final八張PNG；production576² |
| 2 expansion | stage1完整PNG八張；trajectories每種transforms以000..007開頭、有targets，有限4×4 poses | 原TrajectoryTransformer建立wrappers；demo.py原生 `--data_path --task img2trajvid --cfg 3.0,2.3 --use_traj_prior True --L_short 576 --chunk_strategy interp --num_inputs 8 --work_dir --global_samples_file --translation_scaling_factor` | 每view×trajectory的transforms與可解碼PNG、非空global_samples.pt；原生3×4 poses留到dataset轉4×4 |
| 3 dataset | stage2 video transforms/PNG | `python model/svc_to_nerf_transform_sparse.py -r <local img2trajvid>` | merged transforms.json、4×4 poses、全部stage-local圖；原intrinsics fl498/c288/w=h576 |
| 4 vggt | stage3 merged dataset；generated frames可被原selector取樣 | 原select_images_for_vggt(max_images=40)，run_vggt_and_align；本地VGGT-1B（config.json/model.safetensors） | selected_for_vggt、vggt_pcl.ply、含本地ply_file_path的updated transforms |
| 5 train | stage4 images/poses/初始point cloud | 原 `ns-train splatfacto-big` flags（camera optimizer off、mcmc、antialiased、scale regularization、max ratio5、cull .1）；需fork相容Nerfstudio/gsplat/CUDA | 唯一config.yml與非空checkpoint；不是最終交付PLY |
| 6 export | stage5完整dataset/config/checkpoint | native exporter entrypoint equivalent `ns-export gaussian-splat --load-config ... --output-dir ...`，保留torch.load(weights_only=False) workaround，再跑rotate_ply.py | splat.ply及splat_rotated.ply，須有非零vertex及SH/opacity/scale/rotation Gaussian properties，拒point-cloud假冒 |

下游config：repo_root預設相鄰fork根目錄，trajectories預設該repo predefined_trajectories，python預設當前interpreter，ns_train預設PATH的ns-train；均可明傳。translation_scaling預設3.0，戶外可明設10，trajectory_order預設in/left/right/up，num_images_for_vggt預設40；effective config/commands及相機transforms都進hash鏈。保留原生selector按 immediate parent 分組及非嚴格budget、last-trajectory transformation dictionary行為，不悄悄修改科學設定；會造成zero stride的config明確拒絕。

Expansion權重：weights.seva需含model.safetensors目錄；vae需完整本地Diffusers sd-vae-ft-mse；clip是ViT-H-14/laion2b_s32b_b79k checkpoint檔；video_depth是Small vits.pth（collision檢查）；VGGT用weights.vggt。缺檔即停，不下載。Scaffold-only不碰任何downstream weights。每stage只檢查自己需要的依賴；resume時hash當前全部已設定downstream權重/工具/native source，stream讀不把shard整份塞RAM。

Scaffold模型跨scene各stage載一次。原生demo每trajectory subprocess載SEVA/VAE/CLIP，collision另起VDA；VGGT每scene載一次，train/export各程序。不宣稱所有weight跨整鏈只載一次。真模型import／ABI／VRAM及Nerfstudio flags相容性仍待GPU機台驗證；沿用fork README建議Nerfstudio revision 50e0e3c。無自動安裝環境。

## 驗證／resume與收取

source bytes、seed、code hash、models/tools、有效config、前stage receipt/所有input與output hashes被binding。Resume先驗實體PNG、pose references、checkpoint及Gaussian properties，不只看exit0／manifest。現存完整stage需--resume，驗完no-op；不完整／corrupt／extra／symlink／整stage/scene/final不見一律拒。子程序nonzero即中止不往後，logs保留，不自動刪資產或重抽；VDA原本忽略error/CPU retry外層已改fail closed。舊manual88／舊layout/schema必須新OUT，無遷移或覆寫。Verify只查已記錄model identity，真正resume才重hash本地models/tools；receipt不是防惡意竄改簽章。

收取整個 `OUT/WorldExplorer/photorealistic`（含.records、全部stage/technical/log/provenance），不要只取final；另帶核定INPUT及hash。最終3D成果在stage6/payload/exports/splat_rotated.ply（亦保留未旋轉splat.ply）。絕對dataset/config paths在下一stage copy時重base；離線搬移後不宣稱舊絕對引用仍可直接訓練，需保留原路徑或另核定移轉。

CPU自測：`python -m unittest discover -s tests -v`（本目錄），Pillow/NumPy/PyYAML；原26 tests更新＋23新增＝49，完整執行log見evidence/tests.txt。正式70景及0+501 plan見evidence/plan-*.json；不建輸出。Fixture生成的PLY/checkpoint不是真GPU結果。已測native trajectory/conversion與production fast doubles、fake subprocess全鏈／拆stage同lineage／no-op／fail-closed。未測真GPU、模型import、render/video/VGGT/3DGS與品質。

維護者commit/push後執行 `python tools/package.py`：核exact remote SHA、只封裝tracked code/config/tests/native source/license/trajectories、fresh解壓再實跑49 tests/help；輸出 `.deliverables/` archive、portable-tests.txt及delivery-receipt.json。不含weights/cache/raw outputs。

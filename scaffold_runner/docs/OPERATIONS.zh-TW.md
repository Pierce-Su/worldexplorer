# WorldExplorer scaffold-only 操作手冊

對象：PM 與未來 GPU 主機操作者。此文件是可攜操作說明，不是 GPU 成功紀錄。所有 production four/inpaint/all 命令本次均未執行。只在使用者 fork 的 task branch 修改／發布。

## 主機與工作目錄

CPU 本機 minipc：plan、help、tests、來源校對與打包；不 SSH、不租機、不下載權重、不安裝 GPU 依賴、不啟動完整 pipeline。

未來 GPU 主機：需另行授權，先備妥相容環境與三項本地模型資產，再執行 four/inpaint。從 fork checkout 的 `scaffold_runner/` 目錄執行以下命令。可攜包解壓後同樣進入 `scaffold_runner/`；不必 import repository root 的 worldexplorer.py。

以下 shell 變數設定只定義路徑，不做下載／推論；請改為該主機實際路徑。

```sh
cd /path/to/worldexplorer/scaffold_runner
INPUT=/path/to/worldexplorer_photorealistic70_four_directions.v1.json
OUT=/path/to/runs/approved-scaffold-run
FLUX=/path/to/local/FLUX.1-dev-snapshot
SD2=/path/to/local/sd2-community-stable-diffusion-2-inpainting-snapshot
DEPTH=/path/to/local/depth_anything_v2_metric_hypersim_vitl.pth
```

本機正式來源（只讀）：`/home/pierce/Documents/research/E3DQA/worldexplorer-inputs/vv-t-directional-prompts-v1/worldexplorer_photorealistic70_four_directions.v1.json`。
SHA256：`9430487a831c93e7ffe14d14175b3c26f6373602ed771017a56897a29e1d6bd6`。原始 JSON 不收入程式包、不修改，也不複製來源圖片。移至 GPU 主機時需自行攜帶這份已核定 JSON 並核對 hash。

## 1. Help 與 plan：CPU 可執行

```sh
python -m scaffold --help
python -m scaffold plan --input "$INPUT"
python -m scaffold plan --input "$INPUT" --scene 0 --scene 501
```

用途與預期：help 列五種動作；plan 將計畫 JSON 印至 stdout，全部應為 70 景；選景應為 0、501 共 2 景。`--scene` 可重複；不提供表示全部。方向固定 NWSE，不依 prompts dict 插入順序。plan 不建立 OUT、不讀模型路徑、不 import 模型；即使填不存在的 `--flux` 也不檢查。可由操作者自行將 stdout 存檔，CLI 本身不寫 plan 檔。

schema 版本、target commit、direction_order、source metadata hash、非空 caption/source fields、唯一 index/來源路徑、恰四個非空 prompt keys 都驗證；重複 JSON key、未知或重複 scene、含已加 suffix 的 prompt 一律拒絕。全檔先驗證再選景，未選的壞 scene 亦拒絕。

## 2. Four：未來 GPU 主機，需授權後執行

```sh
python -m scaffold four --input "$INPUT" --scene 0 --scene 501 --seed 0 --output "$OUT" --flux "$FLUX" --inpaint-model "$SD2" --depth "$DEPTH"
```

用途：只載入一次 FLUX，依每景 NWSE 四段英文加一次 eye-level suffix，產生四張 576×576 PNG 後釋放模型。預期兩景各 `four/000.png,002.png,004.png,006.png`，有 manifest.json 與 events.jsonl；沒有 final/ 或補圖。此處就是人工暫停檢視點，但不開選圖政策 UI。

參數：FLUX bf16、CPU offload、100 steps、576²；原生預設 guidance 3.5／max sequence 512／每 prompt 1 張會在真正載入時核對，漂移即拒絕，不暗改。`--seed` 預設 0，對每景 four stage 以 SHA256 衍生穩定 60-bit seed；同景四個 CPU Generator 使用該實際 seed。這是明確的 deterministic adapter 變更，非宣稱等於 upstream 未 seed 的預設 Generator。所有實際 seeds、有效 prompts、參數、初始 generator state hash 進 generation.jsonl／manifest。Python randomized hash 不參與。

為了兩階段完整 identity binding，即使 four 只載入 FLUX，也要求三個本地模型路徑並 hash 三者；這會花磁碟讀取時間，但不載入 SD2/depth、不下載任何檔案。只有 plan 完全不檢查權重。

## 3. Inpaint：另一個獨立呼叫，沿用四圖

```sh
python -m scaffold inpaint --input "$INPUT" --scene 0 --scene 501 --seed 0 --output "$OUT" --resume --flux "$FLUX" --inpaint-model "$SD2" --depth "$DEPTH"
```

用途：先核對 manifest、來源 JSON hash、程式／模型／環境 identity 與四張 PNG 的解碼／hash。只載入一次 metric depth 與一次 SD2，讀磁碟四圖做官方 depth→點雲→projection→mask→manual inpaint，不再載入／呼叫 FLUX。兩景以 stage-major 重用模型，不每張重載 depth。

保留官方幾何：576²、FOV60、相機角 315/225/135/45、點雲轉角270/180/90、radius .005、points_per_pixel50、metric max_depth20、原始座標翻轉與白色區 mask 二次 dilation。取自官方 process_theme L131–193，僅注入 cached depth。此為同中心合成 local north，不宣稱地理配準。

每個補圖位置的 manual grid：

- seeds：0,42,12345,99999999,1234567890,3141592653,2718281828,12344567890。
- guidance scales：7.0,7.5,8.0,9.0,4,5,6.0,10.0,11.0,12.0,13.0。
- 先 scale 再 seed 共 88 候選；同一組 8 個 CUDA Generator 跨 guidance scale 延續狀態，每個 corner 重新初始化。不是 88 次重設 seed，不是 fast 模式。每景此固定 seed/grid 相同且穩定；base seed 只影響 four，不修改官方 manual grid。
- prompt 固定 `blend`；negative 為 `two images, text, sun, lines, dividers, advertisement, ad, poster, banner, inline, person, people, phone`。
- 核對 SD2 隱式 defaults：50 inference steps、strength1、eta0、每 prompt1。實際 callable 全部 defaults 記錄至 manifest；環境若漂移就停止。
- 每候選記錄初始 seed、呼叫前 generator state SHA256、guidance、prompt／negative、index/count。index 0 為第一個 scale7/seed0，固定選該張；所有 352 張補圖候選保留。缺／壞圖是執行錯誤，不拿另一張替代；圖不好仍保留，不 CLIP、不人工挑美圖、不因品質重抽。

預期每景 final/000.png..007.png：偶數從 four 原檔複製，奇數從該位置 candidate_000 複製，hash 應相同。額外 `inpaint/` 保留輸入拷貝、rotate/mask、plotly、全部候選、generation.jsonl，供追蹤。

## 4. Verify：CPU，不讀權重

```sh
python -m scaffold verify --input "$INPUT" --scene 0 --scene 501 --seed 0 --output "$OUT"
python -m scaffold verify --input "$INPUT" --scene 0 --scene 501 --seed 0 --output "$OUT" --require-final
```

第一條允許只完成 four；第二條要求完整八張。只要 manifest 已記錄 final，兩種 verify 和所有 resume 都要求 final/ 是實體目錄，並核對完整八張 000.png..007.png；整個目錄遺失、一般檔案、symlink（含 dangling link）一律失敗，不會偷偷重建或重抽。未記錄卻已存在的 final 路徑同樣拒絕。核對所有 stage artifacts 的 SHA256、PNG 完整解碼與 final 方向／candidate0 hash mapping。缺圖、損毀、有效但被替換的 PNG、額外 stage artifact 都拒絕。verify 只核對已記錄的 backend/model identity，不重新讀模型；真正 resume 會重 hash 本地模型與當前套件版本並比對。verify 不是 GPU 可用性／視覺品質驗收，也不是具抗惡意竄改簽章的 manifest 系統。

## 5. Resume 或 all

```sh
python -m scaffold all --input "$INPUT" --scene 0 --scene 501 --seed 0 --output "$OUT" --resume --flux "$FLUX" --inpaint-model "$SD2" --depth "$DEPTH"
```

完成 four 時只接續 inpaint；已完成全部時只驗證不重生成。fresh run 的 all 移除 `--resume`，則依 four(all scenes)→inpaint(all scenes) 執行。首次輸出目錄每景必須不存在；既有輸出沒有 `--resume` 一律拒絕。來源 bytes、base seed／有效參數、scene provenance、runtime source hash、Python／套件版本、模型實際 bytes 不同，resume 皆拒絕。程式移位置但 bytes 相同不影響 identity。

限制：resume 是完整 stage 邊界的續接，不是 crash 中途逐候選 checkpoint。若中斷留下 incomplete four/inpaint/final，保留全部證據並 fail closed；不要刪檔讓它偷偷重抽，另開新 OUT，記錄事故後由 PM 決定重跑。manifest.next.json 是中斷證據，無自動覆寫清理。每景 log 有 start/complete，部分生成有逐張 generation.jsonl。一次 run 使用目錄 flock 防併發寫入；請勿跨主機同時寫同一輸出目錄。

## 依賴／權重：只列出，未安裝或下載

CPU：Python >=3.10；plan/help 純標準庫；tests/verify 需 Pillow。

GPU：相容 CUDA/PyTorch、torchvision、diffusers、transformers、accelerate、safetensors、huggingface-hub、sentencepiece、protobuf、numpy、open3d、pytorch3d、opencv-python、scipy、Pillow、plotly。fork 的 environment.yml 僅是起點，不是此入口已驗證的完整 lock。GPU 套件的實際 import／ABI、offload 與模型相容性尚待未來主機驗證；本次沒有假裝產出通過的 CUDA lock。不要直接執行 root 完整 pipeline 安裝／checkpoint manager，它可能拉 unrelated 依賴權重。

模型來源僅供未來授權準備：black-forest-labs/FLUX.1-dev（須遵守 gated license）、sd2-community/stable-diffusion-2-inpainting（fork 現用 ID）、Depth-Anything-V2 metric hypersim vitl checkpoint。FLUX/SD2 必須是完整本地 diffusers snapshot，不可填遠端 model ID；depth 為本地 .pth。模型目錄所有實際 bytes 被 hash（HF symlink 跟到本地 cache 內容，攜帶時須帶齊），相同 bytes 可換路徑。載入時強制 local_files_only，並設 HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE。缺檔直接失敗，不下載。

本入口沿用 fork attention slicing max→default（不支援會記錄）；不採 fork 的 xformers failure retry，避免失敗後 RNG 前進造成隱性重抽。遇 CUDA/xformers 失敗直接留下證據。此差異與 fork SD2 model ID 不能誤稱和官方完全相同的模型 bitwise 結果。

## 自測與來源重建

```sh
python -m unittest discover -s tests -v
```

用途：真 CPU PNG fixtures、兩次 stage 呼叫/all 等價、兩景隔離、load counts、resume mismatch、缺／損／替換圖、manual88／generator reuse、suffix/mapping、CLI 與 import 邊界。production 方法用測試專用 pipe/torch/projection doubles，沒有 fake production backend 或 CLI fixture 選項；不能推論 CUDA 或視覺結果已成功。

原始來源重建命令（只在另有官方乾淨 checkout 時執行，非模型命令）：

```sh
python tools/vendor_source.py /path/to/clean-official-checkout-at-e661fcc71fb6cf087bcd9cc676345e30e11aa6b2
```

用途：核對 HEAD 與 clean tree 後，重新拷貝原始來源／license、生成 cached-depth patch 與 projection extraction。`vendor/SOURCE.json` 可逐一對 hash；fork 差異已另存 docs。這不下載 source 或模型。原 fork 主程式無改動，唯一新增路徑為 scaffold_runner/。

## 收取哪些目錄

正式成果應收整個 OUT：每景 manifest.json、events.jsonl、four/、inpaint/、final/（不要只收八張而丟 provenance／候選）。移走後仍可用 verify 核對 bytes。正式 input JSON 另存一份只讀來源及 hash；不得以 expanded prompts 取代共同評估 original_caption。

程式交付：fork branch/commit、scaffold_runner/ code/tests/docs/vendor；portable tar.gz 只含這些程式／文件／測試，不含模型、cache、正式輸出或原圖。手冊與 code package 作為本卡 artifacts 交 PM；PM 獨立驗收與對外交付。

維護者已 commit/push 後，可在 Python >=3.12 的 CPU 主機執行 `python tools/package.py`：讀回 remote branch SHA 必須等於本地 HEAD，以 git archive 打包已追蹤的 scaffold_runner/，解壓實跑 tests/help，產出 `.deliverables/` 下 tar.gz、portable-tests.txt、delivery-receipt.json（包含 commit URL、archive SHA256）。原始 vendored code/license/diff 的既有 trailing whitespace 刻意保留以維持來源 hashes；新寫 scaffold/tests/tools/docs 已另外通過 git diff --check。

## 已驗證與未驗證

已驗證：實際 CPU tests、--help、正式 70 景 plan、0+501 選景 plan；精確結果見 evidence/cpu-validation.json 與 tests.txt。
未驗證：真實模型 import、GPU/CUDA、實際 depth/geometry runtime、生成品質、整個 root pipeline。沒有 SSH／租機／權重下載／GPU／default branch 改動。

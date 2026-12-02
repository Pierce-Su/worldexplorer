# WorldExplorer JSON scaffold runner

此入口位於使用者 fork `Pierce-Su/worldexplorer` 的獨立 task branch；不更動既有 CLI、ERP adapter 或實驗。只做 JSON → NWSE 四張 → depth/projection/manual 補圖 → 八張 scaffold，沒有 expansion/video/VGGT/3DGS 的啟動入口。

快速開始（在本目錄）：

```sh
python -m scaffold --help
python -m scaffold plan --input /path/to/worldexplorer_photorealistic70_four_directions.v1.json --scene 0 --scene 501
python -m unittest discover -s tests -v
```

plan 僅使用 Python 標準庫：不 import 模型、不檢查／下載權重、不建立輸出。CPU tests 另需 Pillow；本機沿用現有 Pillow，未安裝 GPU 套件。四向 prompts 必須是已核定 sidecar schema，不是官方原生 JSON 輸入格式。完整步驟、命令用途與限制見 [操作手冊](docs/OPERATIONS.zh-TW.md)。

政策：000/002/004/006=N/W/S/E；001/003/005/007=N–W/W–S/S–E/E–N。每個補圖位置保留全部 88 個 manual 候選，固定取 index 0；不用 CLIP、不人工挑圖、不因品質重抽。四向英文只加一次官方 eye-level suffix。兩階段可分次呼叫；以 scene-major 目錄隔離、stage-major 載入模型。

來源：官方 pin `e661fcc71fb6cf087bcd9cc676345e30e11aa6b2`；fork base `8e35ffd12a9f52344c73b9c6cad5ac77947aebf6`。`vendor/SOURCE.json` 包含原始碼 hashes，`vendor/depth-cache.patch` 是唯一 depth loading 改動；`vendor/projection.py` 精確擷取官方 process_theme L131–193 加 cached-depth 注入。fork 差異在 `docs/fork-vs-official.patch` 與 `docs/fork-source-comparison.json`。

實際後端採 fork 使用的 `sd2-community/stable-diffusion-2-inpainting` 本地 snapshot（官方 ID 原為 stabilityai），與 fork attention slicing 初始化。所有模型只接受明確本地路徑，記錄實際檔案 hashes；沒有自動下載，也沒有 fork 的 xformers 隱性重試。geometry、manual seed/grid、步數／解析度不降級。

驗證界線：CPU 圖像 orchestration 與 production-method test doubles 已測；模型 import、實際 CUDA、權重相容性、投影 runtime 與影像品質均未 GPU 驗證。請勿把測試 fixture 當成模型生成成果。此 branch 需 PM 獨立驗收，非已核可正式批量生成。

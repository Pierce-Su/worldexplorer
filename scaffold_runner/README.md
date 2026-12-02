# WorldExplorer JSON pipeline runner

使用者 fork `Pierce-Su/worldexplorer` 的薄封裝；不改 root 官方 CLI 或模型。預設只完成八張 scaffold；必須明確 `--full`、`--stage` 或 downstream command 才會往後執行。

在 `scaffold_runner/` 執行：

```sh
python -m scaffold --help
python -m scaffold plan --input /path/to/approved.json --output-root /approved/output-root --scene 0 --scene 501
python -m unittest discover -s tests -v
```

`config.example.json` 為共用設定；`output_root` 刻意留 null，執行必須傳明確絕對路徑。GEN-OUTPUT-001 實作集中於 `scaffold/layout.py`：`WorldExplorer/photorealistic/index_xxxx/stage_x_name/`；scene_type 只留 metadata。各 stage CLI、I/O 契約及收取方式見 [精簡操作手冊](docs/OPERATIONS.zh-TW.md)。

Fast：官方 pin `e661fcc71fb6cf087bcd9cc676345e30e11aa6b2` L195–201，每 corner 新 CUDA Generator seed0、guidance7、blend／同 negative、576²，四次 inpaint。50steps／strength1／eta0 隱式 defaults 真載入時核對；depth/projection 與 four 保持原設定。每景完成八張 `final/000.png..007.png` 可直接給 downstream。不 CLIP、不 grid、不品質重抽。舊 manual88／舊 layout 拒 resume，不移動／改寫歷史資產；不宣稱未測 GPU 的逐 pixel 同一。

四圖採已核定 JSON NWSE，加一次 eye-level suffix；base seed 以 SHA256 對 source_index 衍生四圖 seed，corner 固定0。Scaffold stage-major 載入 FLUX 一次、SD2/depth 一次；後續保留原生 video 每 trajectory 子程序、VGGT 每scene、train/export 各程序的實際 load 邊界。所有權重只讀本地，不下載。

驗證：CPU PNG fixtures、真 backend 方法 doubles、注入 subprocess 全鏈與逐stage、native trajectory/conversion、fail-closed receipts。真模型 import／CUDA／depth projection／video／VGGT／3DGS／生成品質未驗證，需未來另行授權的機台實測。Fixture PLY/checkpoint 只用於測試，並非真研究成果。

來源原始碼／license/hashes 保留在 vendor；fork baseline `def63d0b9729f50ff7090d7e876e1ef4b8a39858`。模型只接受本地資產，沿用 fork SD2 model ID 與 slicing，不採 xformers 隱性 retry。程式包包含必要 native source/trajectories，不含權重、cache 或生成輸出。

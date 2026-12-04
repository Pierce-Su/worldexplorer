# WorldExplorer 0340：5090 同機 A-new / B-new framing-bundle 對照

狀態：executed + mechanically verified；以下為 agent 實際視覺檢視，不是人工批准。

## 執行與驗收

- 唯一 scene：Historic Library，photorealistic/index_0340。A/B 使用原核准完整 effective prompts，沒有重新加 suffix、改標點、換 seed 或重抽。
- RTX5090 / CUDA12.8 / compute capability12.0；Python3.10.22，核心套件版本逐一符合 pilot。真 bf16 CUDA 矩陣運算與 checkpoint-backed 100-step FLUX 生成均成功。
- FLUX.1-dev revision `45d95c497444bbaebe766e1528792fc9158c0c3a`；23個必要 diffusers component 檔共33,746,383,552 bytes，實際 SHA256 全對核准表，shard/index coverage PASS。未下載 monolithic duplicate、SD2、depth 或3D依賴。
- 同一 FluxPipeline 只 load 一次，A-new NWSE 後接 B-new NWSE，共8次；576×576、100steps、guidance3.5、maxseq512、bf16、CPU offload、attention slicing=max、無 negative/image/depth conditioning。實際 VAE tiling=false，attention processor=FluxAttnProcessor。
- 每次重建相同 seed365121325966801498 的 CPU generator；before RNG SHA256 全為 `bd65aa18f2e371539e6769993a09439902b7f86b0025c54910a5c73ecdac2eb6`。
- 八次真正送入 denoising 的 initial packed latents（[1,1296,64]，torch.bfloat16）SHA256 全相同：`f6814a865f54269729f932b1513cb7574c3773076f05db66311fdcddaeea775e`。這是新 A/B 的實算證據，不是聲稱原3090曾保存 latent bytes。
- 八張全部完整 PNG decode、576²、檔名000/002/004/006、prompt逐字、參數、seed、PNG SHA/receipt/calls一致；無 odd/depth/expansion。runner exit0、driver exit0、獨立驗證 PASS。
- `comparison-Anew-Bnew.png`：上A-new／下B-new，NWSE四欄；每張原生576²全幅、標籤在外，不裁切、不調色。歷史3090 A-reference留在原pilot目錄，未混稱A-new。
- 本機收回33個原件／9,162,849 bytes，逐檔 source→destination size/SHA相同；另在本機重跑獨立驗證 PASS。後加本報告不屬該33件傳輸計數。

## 實看四向（全保留，包括未改善處）

底部約25%地板跨度只作窄／中／寬的2D外觀描述，受家具遮擋；不是米制可通行寬度。

|方向|A-new|B-new|配對判讀與代價|
|---|---|---|---|
|北 000|中央巨大水平石板遮住前景大部，兩側窄縫；對稱書架／柱／天花向中央收束，後方中央另有人像雕像。底部自由地板窄且被石板遮擋。|中央石板仍巨大，兩側自由地板仍窄；背牆改成較連續的書架與小碑板，雕像消失。相機／石板／書架依然高度正面、中央對稱。|沒有消除死正或前景中央障礙；較近封口的背牆不能當成較大自由空間。不能宣稱北向改善。|
|西 002|左書架、右連續拱窗與長低台，地板／窗／天花有強長軸，匯向近中央遠端拱門。近前景地板中至寬，但整體讀作長通道。|後方書架端牆明顯靠近，右側窗變成少數近窗；前景地板較開、跨度寬，長向連續窗列與深通道感減弱。左書架仍以透視斜入，端牆本身仍正面。|長廊感下降，非全面去正視。兩層書架／欄杆式端牆及建築配置改變；右側display corner沒有可靠可辨的石板對應。|
|南 004|又是左書架／右拱窗／中央遠門的長軸通道，強集中消失點。底部地板已寬。|較短、較寬的房間端部，背門／書架更靠近、兩側關係較易看成室內面；底部地板仍寬，但左側新增數張桌子，前景有局部家具遮擋。|深通道感下降，不是由窄變寬的簡單前景結論。未被prompt要求的閱讀桌是明顯家具漂移；中央門的正面主構圖仍在。|
|東 006|左書架／右拱窗／中央遠門，強長向收束；底部地板已寬，石板display不易辨識。|較短的端牆／中央門構圖，前景仍寬；左側可見大型直立石板／碑狀面板，右窗變為矩形開口，天花與房間比例也改變。|長廊感下降，左側石板語義較明顯；但中央門仍正面。窗形／建築尺度與石板呈現方式改變，是新增空間／物件配置變異，不能只歸因camera framing。|

整體：B 的西／南／東三向較不像A那種持續延伸的長走廊，且A的W/S/E三張高度重複的遠門長軸主構圖有所分化；但B的S/E仍共享「左書架、右窗、中央門」模式，北向仍是中央石板的對稱正視。不是四向普遍變開闊，也沒有把 frontal 構圖整批消掉。古老圖書館、書架／書籍、石材氛圍仍在，但南向桌子、窗形、端牆、房間比例等漂移不可忽略。

## 計時、警告與限制

- 八次 pipeline call（包含text encoding／CPU offload／noise hash／denoising／decode等，非純sampler）合計314.917532秒≈5.25分鐘；每次36.258–48.084秒。
- `from_pretrained + offload/slicing hook setup`計時1.348434秒；有lazy/mmap與後續權重搬運，不可當成完整weight-I/O開銷。
- runner本體總440.651331秒≈7.34分鐘；包含CPU hash/preflight/import等，排除先前建環境／下載／等待GPU、後續收檔和視覺QA。
- 保留8次CLIP77截斷warning；T5仍送完整原prompt並maxseq512。另有provenance copy的8次cp no-clobber portability warning，driver仍exit0、原件收集hash全匹配。沒有為警告改prompt或重跑。
- Xet傳輸長時間停滯後，經UID+argv確認僅停止本task downloader，原exit143/log保留；同revision、同cache以標準HTTP續傳成功exit0。已完成weights全保留，無force-download、刪搬或其他GPU job干預。
- 一景、一seed、framing bundle探索性對照；改動同時含central aisle、長軸語句與straight-on，不是單詞因果分解。四個yaw文字不是硬相機標定，也未保證同一房間／幾何一致。
- 未執行或證明3D convexity、扣家具camera free-space、orbit／八字路徑可行性或3D重建。此次不延伸seed/grid/補圖。

## 產物與版本

- NAS：`/mnt/NAS/E3DQA_project/test/WorldExplorer/framing-pilot/t_bc3ecc21/`
- 本機：`/home/pierce/Documents/research/E3DQA/worldexplorer-framing-pilot/runs/t_bc3ecc21-5090/`
- 程式／env／cache／weights全部在核准NAS generation_methods之下；不含任何Vault大檔。
- 真runtime commit：`7cce7c241a064cedc4d3b67f22f3d33557c50987`；fork branch `task/t_bc3ecc21-framing-5090`。後續只補已實測收尾工具／文件，不修改本次8張。
- 精確各PNG SHA與每次prompt／noise／計時見 `calls.jsonl`、`receipt.json`、`independent-verification.json`；傳輸見 `transfer-manifest.json`／`transfer-verification.json`；原始stderr與exit見 `provenance/driver.log`／`driver.exit`。

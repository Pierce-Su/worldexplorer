WorldExplorer round2 / t_e4315600 — 三景同機 A/B 實測

結論
完成核准的 0003／0436／0215，每景 A/B 各 NWSE 四張，共24張，全部保留。機械驗收 PASS 不等於構圖通過。實看12組原生576² A/B pairs（24張）後：廚房只有西向明顯變成有限檯面角；lounge 仍反覆生成不同的沙發／窗主視圖；corridor 的 N/S 合理長軸保留，但 W/E 仍是長廊而非玻璃側看。本輪不是三景全面改善，也不能證明同一3D房間。

0003 Cozy Kitchen Corner
  N：A/B 都是窗下水槽／橘子檯面的近正視，沒有顯著解除正面主構圖。B 改木牆、窗格／窗簾、龍頭黑色、橘子集中盤裝等；物件風格已有漂移。N 本來就是合理 caption 主視角，不以消除它為目標。
  W：A 是雙側檯面向端窗延伸的 galley，左爐灶、右水槽、另有端窗。B 轉成近距離 L 型檯面／牆角與右側窗，較像有限側面，這是本輪最清楚的局部視覺變化；但水槽、櫃與擺設仍重新佈置，而且櫃體填滿底部，並非共享地板／可走空間驗證。
  S：A/B 都仍朝端窗看小 galley，不是 prompt 中 opposite-window 的 simple interior wall。B 有木天花、左爐灶／抽油煙機與冰箱、右水槽／洗碗機；不能只因較緊湊就算成功。
  E：B 視覺深度較短、後方檯面形成近 U 型，但仍有端窗與右側大窗，不是要求的左窗牆＋短 return wall。橘子邊緣不明顯，B 新見咖啡機；A 的左冰箱／凳子也未延續。E 只可記有限深度觀感，不可記為方向語義或共享包絡通過。
  四向一起看：B 西較合理，但南／東仍重新建立廚房軸與窗／家電；無證據四張是同一有限廚房的四面。

0436 Modern Office Lounge
  N：A/B 都白沙發正視、窗就在背後、兩側棕櫚，底部有開放木地板；沒有建立 western windows 位於側方的清楚關係。B 改靠墊、窗格、沙發形狀，構圖大致持續。
  W：A 的 L 型沙發／茶几／地毯變成 B 的直沙發／圓茶几；B 有斜看窗角，但仍是另一張完整 seating 主視圖，不是可靠的同一北沙發側看。B 天花由木改淺色，窗佈局也變。
  S：兩者仍大窗＋座椅群，不是較安靜的原 interior edge。B 的深／棕座椅與兩張單椅、茶几和地毯改了家具組合；底部木地板看似寬廣，但不能因此 pass。
  E：植物與左側沙發角色大致在，但 A/B 都在東面重新放背景窗，而非單純受對面西窗照明；B 沙發更棕、窗框由黑改白、天花樑與植物種類／盆數也變。
  四向一起看：木地板色感與植物風格提供弱視覺相似，不足以抵銷窗位／家具／天花與尺度不一致；沒有可確認的前景連續性改善。

0215 Modern Office Corridor
  N：A/B 幾乎同一正視長廊，玻璃側隔間、遠端城市窗與乾淨地面。這個長軸符合 caption，保留合理；未見清楚獨立 minimalist floor lamp。
  W：B 仍朝遠端窗的長消失點，左玻璃沿路延伸，右更像不透明灰色牆／門面；沒有形成 across-corridor 的側隔間主視。門洞／分隔佈局改了，不能把較乾淨就當玻璃側看成功。
  S：兩者仍合理長廊、雙側玻璃、清楚地面；B 變更天花板格／燈光與門片細節，沒有需要取消這個合理軸向。
  E：B 仍沿長廊看，右側不透明大面更強、天花新見長條燈線；不是橫看東玻璃隔間，左北端 floor lamp 也不明顯。
  四向一起看：N/S 保留，但四向都是近似遠端城市窗長廊。此 framing bundle 未解決第三／第四長軸；不能宣稱消除四臂問題或將玻璃成功保留為側向。

跨場景可共用與應分開的措辭
  可共用的候選是：固定 eye-level／horizon/no tilt、明確每景同一點、完整 effective prompt 不再附 suffix、保留 caption 的物件材質與方向角色；去 straight-on 是可測的 framing 選項，不是保證。這次資料只顯示某些局部變化，不能宣稱上述詞有獨立因果功效。
  應依景不同：compact kitchen 可以近牆／轉角與短 return；有家具 lounge 需關注座椅、窗及前景的跨向關係，而不是清空地板；corridor 應保留合理 N/S 主軸，只要求 W/E 轉為既有玻璃隔間側看。0340 library 既有微十字合理性不因本輪被否定，不應全部硬改 convex 或刪走廊。
  本次 across rather than along 在 corridor 沒達到期望；obliquely 在廚房西向伴隨有限角落外觀，但也改了內容，不能分解成單詞功效。不追加第三版、seed 或重抽。

實作／驗證與計時
  PM核准pilot SHA844cc711d08e0f88667557d5c122fe84d750e0263ec3afaa62cabe19bc40e7f2；原prepared/unauthorized歷史欄位未改，實際開跑核可在上游approved completion與本卡PM comment。
  Runtime commit 8837b3bba46eadf0617f3656abcc155ee2d1ec18，fork task/t_e4315600-round2。原0340 runner只加scene loop/path/seed及per-scene hash；FLUX呼叫參數與load/offload/slicing不變。
  真RTX5090 CUDA bf16算術PASS，既有23檔33,746,383,552 bytes模型重新實算hash對原revision，不重下載。FLUX.1-dev revision45d95c497444bbaebe766e1528792fc9158c0c3a。576²／100steps／guidance3.5／max512／bf16／CPUoffload／attention slicing max，VAE tiling observed false。torch2.8.0+cu128、diffusers0.35.1、transformers4.56.2；完整packages/versions見receipt。
  Driver開始2026-12-04T21:42:21+08:00。24 calls合計866.542889秒；runner974.773862秒，含CPU hash/import／構造與全24 calls，不含建環境／下載／等待／後QA。constructor+hooks0.692619秒是lazy/mmap構造，不能當完整權重I/O。call範圍34.334486–41.172317秒，CUDA同步；含encode/offload/noise hash/denoise/decode。driver/runner exit0，原PIDs全exit且GPU已釋放。
  每景8次重設原CPU seed，actual initial packed-noise shape[1,1296,64]/bf16：
    0003 seed594828327653148549 SHA50306197e97afa73bf3cdf1ae957f7445b24c2af566f7f9c7124f6e9bc8a3273，calls307.728651秒
    0436 seed175688654391477333 SHA442d6cd496be1dd3989128fcff42ed3c31911753e32d0728ad41f1c8341abaea，calls282.544356秒
    0215 seed8327750964328415 SHA2b47d09df01bcbc2dba8d8d686c291ce95a279011f2b41cc6e9015dc127e11d3，calls276.269882秒
  同景各8次noise一致，跨景3個不同hash；不是與未保存的歷史latent byte比較。18次CLIP77截斷警告留原stderr/log，T5/full prompt/max512未變。
  原始本機/NAS9 CPU tests PASS；收尾擴充為10 tests，特別覆蓋三個不同scene noise仍合法、同景mismatch拒絕、24 count/exact prompt/extra scene/seed/suffix拒絕及不resume。沒有mock產物混作科學結果。
  Remote及local verifier逐張decode576²/計數/路徑/prompt/params/seed/RNG/noise/PNG SHA驗收PASS，原生面板24 tiles逐像素校驗；41原件20,618,977 bytes source→destination sizeSHA全相符。

成果索引
  NAS /mnt/NAS/E3DQA_project/test/WorldExplorer/framing-pilot/round2/t_e4315600/
  minipc /home/pierce/Documents/research/E3DQA/worldexplorer-framing-pilot/round2/runs/t_e4315600-5090/
  每景 comparison-index_XXXX.png；pair-index_XXXX-direction.png 是實看的12個原生A左/B右配對。comparison-Anew-Bnew.png 是所有24張原生總表。
  results.json、receipt.json、calls.jsonl、transfer-{manifest,verification}.json、provenance/driver.{log,exit}提供全部exact hashes／參數／模型／版本／計時／退出證據。

限制
  只有三景各一原seed、bundle修改，不提供普遍成功率或因果分解；原caption-source單張只供內容參照，不是四向GT，補設方位不是實測。四張獨立text-only圖、寬地板或可見走道都不是同一3D、convex、free-space、orbit或可走證明。不自動批改70景、不改0340/baseline、不加pilot。

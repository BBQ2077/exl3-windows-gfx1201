# ExLlamaV3 1.7.5 · Windows x64 · AMD gfx1201

原生 Windows 的 EXL3 推理環境，適用於 Radeon RX 9070 系列及 Radeon AI PRO R9700。提供本機 Web 聊天、OpenAI 相容 API、工具呼叫、視覺、前文快取、多路生成、MTP 和 DFlash2。可搭配 [GGUFRun](https://github.com/BBQ2077/GGUFRun) 或單獨使用。

## 安裝

從 [Releases](https://github.com/BBQ2077/exl3-windows-gfx1201/releases) 取得同一組套件，兩包解壓到同一個新的空資料夾。A 包包含 CPython 3.12、PyTorch 2.13.0 ROCm 10.1 及 Triton Windows 3.7.1.post27，B 包包含 1.7.5 程式、已編譯核心及介面。使用時只需 Windows 顯示卡驅動。

```text
GGUFRun/
  RUNTIMES/exl3-gfx1201-175/
    python/                 EXL3-gfx1201-A-python-v1.7.5.zip
    app/  native/  web/     EXL3-gfx1201-B-app-v1.7.5.zip
    verify.cmd  server.cmd  chat.cmd
  LLM-MODELS-EXL3/
    <主模型>/
    <草稿模型>/
```

執行 `verify.cmd`，依序完成檔案、GPU、Triton 與原生 RMSNorm 驗證。GGUFRun 有多套 runtime 時，指定 `exl3-gfx1201-175`；也可以從這個目錄執行 `server.cmd`。

## DFlash2 特徵選擇

`--dflash2-tap auto` 為預設。先依主模型結構選擇匯出流程，再讀取草稿 `config.json` 頂層或 `dflash_config` 的 `aux_hidden_state`／`feature_tap_mode`。僅 GatedResidual 主模型使用混合或平均選項。`--dflash2-tap hc_mean`、`--dflash2-tap hc_mix` 可依草稿訓練規格明確指定，也可設 `EXL3_DFLASH2_TAP`。啟動日誌列出 `tap` 與擷取層；API `/props` 的 `draft_tap` 顯示本次解析結果。

| 配對 | 特徵 |
|---|---|
| Qwen4-35B-A3B ＋ [RadixArk DF2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | `hc_mix`：下一個混合位置的單路狀態，對應 `attn_mix` |
| Qwen3.8-Flash-Next ＋ incoai DF2 | `hc_mean`：四路平均。相容 48 層、寬 2560 的 Qwen4Exp 格式 |
| Inkling 2、Nanbeige 循環模型 | `native`：依執行次序及各模型的 embedding 規則 |
| Muse Glimmer 1.5 ＋ 1.5 assistant | `native`：原始 embedding、由草稿控制輸出縮放 |
| 一般 DF2 主模型 | `native`：原生層輸出 |

草稿需與主模型的詞表、維度、擷取層及訓練方式相符。更換草稿重新啟動時重新解析設定。其他推理參數與模型選擇獨立。

### Qwen4-35B-A3B

以 [3.65bpw_h5_ng8](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/tree/3.65bpw_h5_ng8) 和 BF16 草稿為例，`-mcs` 將各層尾端的 mul1 專家交由 CPU：

```bat
server.cmd -m "D:/Models/Qwen4-35B-A3B-exl3-3.65bpw_h5_ng8" ^
  -dm "D:/Models/Qwen4-35B-A3B-Dflash2" -ndt 7 -mcs 96 -cs 8192 -cq 4 -rcs 0.25 -chunk_size 512 --parallel 1 --thinking off
```

使用內建 MTP 時，把 `-dm` 與外掛草稿路徑換成 `-mtp`，並將 `-ndt` 設為 1。大型 n-gram 表預設從磁碟讀取；`EXL3_NGRAM_CACHE_MB` 設定 RAM 快取量。

## 模型下載

### Qwen3.8-27B（主模型）

來源：[turboderp/Qwen3.8-27B-exl3](https://huggingface.co/turboderp/Qwen3.8-27B-exl3)。不同量化放在不同**分支**，下載時要指定分支：

| 分支 | 大小 | 適合 |
|---|---|---|
| `SC_3.00bpw_H4_V4` | 12.1 GiB | **16 GB 顯卡推薦**；視覺塔也量化過（0.42 GiB） |
| `SC_3.00bpw_H4` | 12.5 GiB | 同上，視覺塔未量化（0.86 GiB） |
| `SC_2.20bpw_H3_V3` | 9.6 GiB | 想留更多顯存給長 context |
| `SC_4.00bpw_H5_V6` | 15.3 GiB | 32 GB 的 R9700；16 GB 卡放不下 |

用官方 Hugging Face CLI 下載（`pip install -U huggingface_hub` 後有 `hf` 指令）：

```bat
hf download turboderp/Qwen3.8-27B-exl3 --revision SC_3.00bpw_H4_V4 --local-dir LLM-MODELS-EXL3\Qwen3.8-27B-EXL3-SC3.0bpw-H4-V4
```

也可以在模型頁的「Files and versions」切換分支後，用瀏覽器逐檔下載，全部放進同一個資料夾。

### DFlash2 草稿模型（投機解碼，選配但強烈建議）

來源：[parth-thakre/Qwen3.8-27B-DFlash2-EXL3-3.0bpw](https://huggingface.co/parth-thakre/Qwen3.8-27B-DFlash2-EXL3-3.0bpw)（0.89 GB）。有它寫程式碼約快 3～4 倍（實測約 30 → 104～122 tok/s），輸出內容不變（每個草稿 token 都由主模型驗證）。

```bat
hf download parth-thakre/Qwen3.8-27B-DFlash2-EXL3-3.0bpw --local-dir LLM-MODELS-EXL3\Qwen3.8-27B-DFlash2-EXL3-3.0bpw
```

### Inkling 2 Mini（循環 MoE）

模型：[turboderp/Inkling-2-Mini-exl3](https://huggingface.co/turboderp/Inkling-2-Mini-exl3) 的 `sc_3.10bpw` 分支（10.35 GiB，含 MTP 草稿頭與視覺塔）。
草稿：[incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)（BF16，放在主模型旁邊的 `Inkling-2-Mini-DFlash2-bf16` 資料夾）。

### Muse-Glimmer-1.5-30B（DFlash2 草稿）

主模型：[aktor-lab/Muse-Glimmer-1.5-30B-EXL3-3.0bpw](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-EXL3-3.0bpw)（磁碟 17.02 GB）；草稿：[SharkQuant/Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw](https://huggingface.co/SharkQuant/Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw)（1.879 GB，v1.5 的 `DFlash2DraftModel`）。

- 模型的輸出是 recipient chain（`<|start|>assistant to=self<|message|>…<|eom|>`）；`server.py` 的 `RecipientParser` 會把 `to=self` 放進 `reasoning_content`、`to=user`／`to=commentary` 放進 `content`、`to=<函式名>` 的 `<atem:function_calls>` 區塊解析成 OpenAI 格式的 `tool_calls`（請求有帶 `tools` 時才產出，`content` 裡夾的 atem 區塊也一樣處理）。只對 chat template 同時含 `to=self<|message|>`、`<|eom|>`、`<|start|>assistant` 的模型啟用（Inkling 2 仍走 `InklingParser`）。

**RX 9070 建議設定**：

```bat
server.cmd -m "D:\Models\Muse-Glimmer-1.5-30B-EXL3-3.0bpw" ^
  -cs 98304 -cq 4 -chunk_size 1024 --parallel 1 -rcs 4 --thinking on --vision ram ^
  -dm "D:\Models\Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw" -ndt 7
```

## 不用 GGUFRun：直接使用

### 啟動 API 伺服器＋網頁

```bat
server.cmd -m "D:\Models\Qwen3.8-27B-EXL3-SC3.0bpw-H4-V4" -dm "D:\Models\Qwen3.8-27B-DFlash2-EXL3-3.0bpw" ^
  --port 18437 -cs 32768 -cq 4 -rcs 4 -chunk_size 1024 -ndt 7 --thinking on --vision ram
```

日誌出現 `EXL3_SERVER_READY` 後，瀏覽器開 `http://127.0.0.1:18437/` 就是聊天網頁；OpenAI 相容 API 在 `http://127.0.0.1:18437/v1/chat/completions`。伺服器只監聽本機 `127.0.0.1`。

每次請求期間，日誌每 3 秒印一行進度（比照 llama-server），結束時印總結：

```
[EXL3] 預填 1000/2000 tok（50%）｜3.2 s｜312.2 tok/s
[EXL3] 生成 44 tok｜平均 14.5 tok/s｜近 3 秒 14.2 tok/s｜草稿接受 30/40（75%）
[EXL3] 完成：預填 2000 tok／6.48 s（308.8 tok/s）｜快取重用 0 tok｜生成 120 tok／8.38 s（14.3 tok/s）
```

常用參數：

| 參數 | 說明 |
|---|---|
| `-m` | 主模型資料夾 |
| `-dm`／`-ndt` | DFlash2 草稿模型資料夾／一次草稿幾個 token（建議 7） |
| `-cs` | context 長度（token） |
| `-cq` | KV cache 量化位元，例如 `4`、`8`，或 K、V 分開 `4,6`；不填＝FP16 |
| `-rcs` | 多輪前文快取用的系統 RAM（GB） |
| `-chunk_size` | 讀提示詞時一次送進 GPU 的 token 數；開草稿時建議 1024 |
| `--thinking` | `on`／`off`／`auto` 思考模式 |
| `--reasoning-effort` | 思考強度（模型模板有支援時） |
| `--vision` | `off`／`gpu`／`ram`，依視覺塔放置位置選擇 |
| `-temp -topp -topk -minp` | 預設取樣參數（請求可覆蓋） |
| `--parallel` | 1～8 路，總 KV token 容量為路數乘上 `-cs` |
| `--auto-draft-accept` | 依接受率與每輪耗時自動調整草稿長度 |
| `--auto-draft` | 依不同草稿長度的實測速度選擇 |
| `--gemv-wmma` | RDNA4 多列 WMMA，預設開，2～32 列，含半整數 bpw |
| `-ccs`、`-dcd`、`-dcs` | CPU 快取 GB、磁碟快取目錄及容量 GB |
| `-hdt`、`-ngram` | 重複內容長草稿與 n-gram 草稿 |

`EXL3_DFLASH2_HOST_CB=1` 讓選字查表使用系統 RAM。`EXL3_DRAFT_STATS=1` 會在請求結束時列出每輪草稿接受分布。完整參數見 `server.cmd --help`。視覺輸入使用 OpenAI `image_url` 的內嵌資料格式。

### 終端機聊天

`models.json` 的 `main`、`draft` 指向主模型和草稿（相對路徑以 runtime 資料夾為準；預設值就是 GGUFRun 的資料夾配置）。之後雙擊 `chat-qwen38.cmd`：32K context、Q4 KV、DFlash2、思考開啟。`/think` 切換思考、`/clear` 清空、`/x` 結束。

其他模型用通用入口，自己指定聊天模板：

```bat
chat.cmd -m "D:\Models\另一個EXL3模型" -mode qwen35 -cs 32768 -cq 4 -think -tps
chat.cmd -m "D:\Models\另一個EXL3模型" -modes
```


## 開發

[原生建置](BUILD.md) · [核心環境變數](doc/env_vars.md) · [支援架構](supported-architectures.json)

## 來源與授權

- ExLlamaV3：https://github.com/turboderp-org/exllamav3（MIT）
- PyTorch ROCm（AMD TheRock）：https://github.com/ROCm/TheRock（PyTorch BSD-3-Clause；ROCm 各元件授權見 `licenses/ROCm`）
- Triton Windows：https://github.com/triton-lang/triton-windows（MIT）
- exl3-rdna4-recipe：https://github.com/parth-thakre/exl3-rdna4-recipe（MIT，`licenses/exl3-rdna4-recipe-LICENSE`）
- llama.cpp WebUI：https://github.com/ggml-org/llama.cpp（MIT）
- Python：PSF License（`python/LICENSE.txt`）
- `app/lilicorr.py`、`app/lilicorr_reference/`：可攜式草稿模型（LiLiCorr）的張量運算與參考實作，改寫自 TandemLLM，**這兩個路徑的程式碼為 AGPL-3.0**（全文見 `licenses/TandemLLM-AGPL-3.0.txt`），其餘部分不受影響。

各套件授權另見 `python/Lib/site-packages/*.dist-info`。模型權重不包含在本 runtime 內，授權依各模型頁面。

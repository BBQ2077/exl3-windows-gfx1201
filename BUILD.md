# Windows x64 / gfx1201 原生建置

基底：[ExLlamaV3 v1.7.5](https://github.com/turboderp-org/exllamav3/tree/030a1bd4e710207af7d1020d59dfc69eece2b337)。
`app/exllamav3` 和 `tools/build/setup.py` 是可直接編譯的原始碼。`patches/0001-windows-gfx1201-dflash2.patch` 是相對上游的完整差異，已包含在程式內。

- Windows UTF-8 模型路徑使用寬字元開檔。Windows ROCm：clang-cl、hipBLAS、compiler-rt builtins、相容標頭、AVX 逐函式指令集與 HIP Ninja 標頭相依性。
- [RDNA4 recipe](https://github.com/parth-thakre/exl3-rdna4-recipe/tree/613b4d2fbfc71c7fd1b5017ae96f32e8e5471fdf) 的 features 0001–0004：Q4W split decode、WMMA 2–32 列、半整數 bpw、GatedMLP graph。授權見 `licenses/`。
- DFlash2：依草稿的特徵設定選擇 GatedResidual 匯出方式；循環層對應、embedding 與輸出縮放使用 1.7.5 實作。

## 編譯

使用無空白的工作路徑、Visual Studio 2022 C++ 桌面開發工具（MSVC 14.44）和 uv，從 runtime 根目錄執行：

```bat
tools\build\setup_env.cmd
set MAX_JOBS=12
tools\build\build_ext.cmd
```

建置環境為 CPython 3.12、PyTorch `2.13.0+rocm10.0.0rc4`、ROCm 開發套件 `10.0.0rc4`；免安裝推理環境為 ROCm 10.1。`build_ext.py` 同步異動的原始碼並重建其 hipify 衍生檔，由 Ninja 選擇編譯單元。`--no-install` 只編譯，`--clean` 重建本專案的 `build/src`。完成時顯示 `BUILD_OK`，核心與雜湊寫入 `native/` 和 `provenance.json`。

從上游重建原始碼時，於獨立的 v1.7.5 checkout 執行 `git apply <patch 路徑>`，使用該 checkout 的 `exllamav3/`、`examples/`、`setup.py`。原生核心的 `hip_utils.pyd` 搭配 A 包內的 Triton Windows。

## 建立發版檔

在含 `python/` 的完整 runtime 內執行，輸出目錄放在 runtime 外：

```bat
python\python.exe -I -X utf8 runtime.py script tools/list_architectures.py
python\python.exe -I -X utf8 tools\build_release.py ..\release v1.7.5
verify.cmd
python\python.exe -I -X utf8 runtime.py script tests/port/check_df2_taps.py
```

`manifest.json` 依檔案記錄大小與 SHA-256。`python/` 放 A 包，倉庫程式與原生核心放 B 包。測試快取、使用者日誌、編譯中間檔、模型權重留在封裝之外。

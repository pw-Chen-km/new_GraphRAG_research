# GraphRAG-Bench (Optimized Pipeline)

本專案已經過深度重構，將核心代碼、資料集與執行腳本分離，以達到最佳維護性與可讀性。
這份文件會引導您如何利用自動化腳本，**批次處理多個資料集**並建立「初階知識圖譜 (Naive Graph)」。

---

## 🎯 核心腳本介紹

專案的主要批次腳本為：
```bash
scripts/bash/run_naive_experiments.sh
```
此腳本的用途是**自動化多個資料集的建圖流程**。系統會依次載入您選擇的文本資料，透過 LLM 大語言模型萃取出實體 (Entities) 與關聯 (Relationships)，最終在 `data/processed/` 內生成可以被後續演算法使用的 `naive_intermediate.graphml` 檔案。

這個腳本具有以下優勢：
- **只執行第一階段**：透過 `--build_only` 與 `export ONLY_NAIVE_GRAPH=1`，確保程式在此階段結束後就安全停止，不會繼續進行後續的 Retriever 與查詢 (QA) 測試。
- **支援自動接續**：這代表如果中途遇到 LLM Timeout 或其它錯誤，只要有 checkpoint，演算法就會試圖恢復或重啟。
- **使用優化器元件**：此腳本指定使用您的進階模組 `optimized_producer`，以便支援未來的 SSEC 語義修復和結構洞修復。

---

## 🚀 使用教學：如何修改與執行腳本

### 第一步：下載並放置資料集 (Data Preparation)

因為整個 `data/` 目錄體積龐大，我們將其打包放置於雲端，並不包含在 GitHub 程式碼庫中。
在執行任何實驗之前，您必須先取得完整的資料集並放在專案根目錄。

請從 [您的雲端資料集連結](https://example.com) 下載資料集壓縮檔。
下載完成後，請將其完整解壓縮至專案的「根目錄」下，也就是讓它成為專案底下的 `data/` 資料夾：

```text
GraphRAG-Bench/data/
```

✅ **檢查：** 成功解壓縮放置後，您的核心資料路徑看起來應該會像這樣：
`GraphRAG-Bench/data/processed/UltraDomain/cs/Corpus.json`
`GraphRAG-Bench/data/processed/UltraDomain/legal/Corpus.json`

### 第二步：選擇你要跑的資料集

打開 `scripts/bash/run_naive_experiments.sh` 檔案。
找到第 18 行左右的 `DATASETS` 陣列設定區：

```bash
# Define datasets to process
DATASETS=("cs" "legal" "agriculture") 
```

您可以在這裡**新增或刪除**您需要處理的目標資料集名稱（不用輸入 "UltraDomain/" 前綴，腳本會自動幫您組合）：
- 如果您只要測試一個資料集（例如 `cs`），就改成 `DATASETS=("cs")`。
- 如果您要把剩下的也跑完，可以改成 `DATASETS=("history" "mathematics" "politics")` 等等。

### 第三步：設定 GPU 與環境 (選擇性)

預設情況下，腳本已經幫您處理好大部分的環境問題。包含：
- ✅ 自動啟動 `conda activate kgrag`
- ✅ 修正在伺服器上的 `LD_LIBRARY_PATH`

請確認您的伺服器上有這兩張 GPU：
```bash
CUDA_VISIBLE_DEVICES=0,1 python main.py ...
```
若您希望只用一張或更換，請修改上方腳本裡面的 `CUDA_VISIBLE_DEVICES` 數值。

### 第四步：開始執行

在專案 **根目錄 (GraphRAG-Bench/)** 底下，執行以下指令：

```bash
bash scripts/bash/run_naive_experiments.sh
```

您將會在終端機上看到類似如下的進度條與紀錄：

```text
========================================================
Starting Batch Naive Graph Construction
========================================================
--------------------------------------------------------
>> Running Optimized Graph Builder for [ UltraDomain/cs ]
--------------------------------------------------------
...
[Loading HuggingFace Models...]
...
Building Naive Graph:  50%|████████        | 5/10 [02:41<02:14, 26.92s/chunk]
```

### 第五步：檢查產生的圖譜結果

執行完成後，請前往您的處理後資料存放區檢查檔案：
```text
data/processed/UltraDomain/<您的資料集名稱>/
```

若執行成功，您會在裡面發現以下成品：
1. `Corpus.json` / `Question.json` 等原始文件
2. `naive_intermediate_partial.graphml` (執行途中每一百個 chunk 儲存的斷點)
3. **`naive_intermediate.graphml`** ✨ (最終完成的基礎知識圖譜！)

---

## 🛠️ 常見問題與除錯 

### 1. 執行過程中顯示 `Timeout (120s) parsing chunk!` 就報錯卡住了？
**原因**：這通常是因為 LLM 模型在萃取過長的特殊字元時發生幻覺或死結。 
**解法**：這是正常的除錯訊息，並不會讓整個程式直接崩潰。系統會直接跳過這個「毒性」區塊並繼續執行。如果您希望除錯，可以開啟 `src/graphrag/Logs/` 裡面的每日 Log 來查看該 chunk 的實際內容。 

### 2. 想要手動測試「一小段」而不是跑完幾萬字？
我們特別為您準備了另一個除錯用途的單元腳本：
```bash
bash scripts/bash/run_naive_single.sh
```
這個腳本內部限制了 `export MAX_CHUNKS=10`，代表它只會隨機抓取 10 個區塊來建圖，非常適合「大改 Code 之後的測試驗證」。 

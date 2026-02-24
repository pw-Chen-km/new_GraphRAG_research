#!/bin/bash

# ==============================================================================
# [區域 A] 使用者設定區 - 請在此「取消註解」你要跑的項目
# ==============================================================================

# 1. 設定要跑的資料集 (Target Datasets)
# ------------------------------------------------------------------------------
# 請在你要跑的資料集前面移除井號 #
# 程式會自動加上 "UltraDomain/" 前綴
TARGET_DATASETS=(
    # "UltraDomain/agriculture"
    # "UltraDomain/art"
    # "UltraDomain/biography"
    # "UltraDomain/biology"
    # "UltraDomain/cooking"
    # "UltraDomain/cs"          # 例如我想跑 cs
    # "UltraDomain/fiction"
    # "UltraDomain/fin"
    # "UltraDomain/health"  
    # "UltraDomain/history"
    "UltraDomain/legal"
    # "UltraDomain/literature"
    # "UltraDomain/mathematics"
    # "UltraDomain/music"
    # "UltraDomain/philosophy"
    # "UltraDomain/physics"
    # "UltraDomain/politics"
    # "UltraDomain/psychology"
    # "UltraDomain/technology"
    # "Podcast"
    # "AP_news"
)

# 2. 設定要用的演算法 (Target Methods)
# ------------------------------------------------------------------------------
# 支援多選，腳本會對每個資料集跑過所有選定的方法
TARGET_METHODS=(
    # "hippo_rag"
    # "gr"
    # "tog"
    # "kgp"
    # "raptor"
    # "light_rag"
    # "lgraph_rag"
    # "ggraph_rag"
    # "dalk"
    "optimized_producer"
)

# 3. 參數設定 (Parameters)
# ------------------------------------------------------------------------------
# 確保執行在正確的目錄
cd "$(dirname "$0")/../../src/graphrag" || exit 1

PYTHON_SCRIPT="main.py"
CONFIG_PATH="./Option/merged_config.yaml"

# 若要開啟功能請設為 "true"，關閉請設為 "false"
ENABLE_FORCE_REBUILD="false"    # 是否強制重建圖譜 (--force_rebuild)
ENABLE_SKIP_EVAL="false"        # 是否跳過評估 (--skip_evaluation)

# 若要指定最大查詢數，請填數字 (例如 "10")；若要跑全部，請留空 ("")
SET_MAX_QUERIES="" 


# ==============================================================================
# [區域 B] 自動執行邏輯 (Automated Logic) - 不需修改
# ==============================================================================

# 顏色定義
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m'

# 準備參數字串
CMD_FLAGS=""
if [ "$ENABLE_FORCE_REBUILD" == "true" ]; then CMD_FLAGS="$CMD_FLAGS --force_rebuild"; fi
if [ "$ENABLE_SKIP_EVAL" == "true" ]; then CMD_FLAGS="$CMD_FLAGS --skip_evaluation"; fi
if [ -n "$SET_MAX_QUERIES" ]; then CMD_FLAGS="$CMD_FLAGS --max_queries $SET_MAX_QUERIES"; fi

# 開始迴圈執行
echo -e "${BLUE}=================================================${NC}"
echo -e "${BLUE}   GraphRAG 全自動批次執行 (Batch Mode)        ${NC}"
echo -e "${BLUE}=================================================${NC}"

for dataset in "${TARGET_DATASETS[@]}"; do
    for method in "${TARGET_METHODS[@]}"; do
        
        # 組合路徑
        FULL_DATASET_NAME="$dataset"
        
        echo -e "\n${YELLOW}>>> 正在執行任務:${NC}"
        echo -e "    資料集: ${GREEN}$FULL_DATASET_NAME${NC}"
        echo -e "    演算法: ${GREEN}$method${NC}"
        echo -e "    設定檔: $CONFIG_PATH"
        
        # 組合完整指令
        CMD="python $PYTHON_SCRIPT -opt $CONFIG_PATH -dataset_name $FULL_DATASET_NAME --method $method $CMD_FLAGS --show_info"
        
        echo -e "    指令: $CMD"
        echo -e "${BLUE}-------------------------------------------------${NC}"
        
        # 執行指令
        eval $CMD
        
        # 檢查執行結果
        if [ $? -eq 0 ]; then
            echo -e "${GREEN}✔ 任務完成: $dataset + $method${NC}"
        else
            echo -e "${RED}✘ 任務失敗: $dataset + $method${NC}"
            # 如果希望失敗就完全停止，請取消下面這行的註解
            # exit 1 
        fi
        
        echo -e "${BLUE}-------------------------------------------------${NC}"
        sleep 1 # 稍微休息一下，避免 log 混在一起
    done
done

echo -e "\n${GREEN}🎉 所有排程任務已執行完畢！${NC}"
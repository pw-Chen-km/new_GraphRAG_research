#!/bin/bash
# Gemini API 整合安裝腳本
# Install script for Gemini API integration

echo "=================================="
echo "Gemini API 整合安裝"
echo "=================================="
echo ""

# 檢測是否在正確的目錄
if [ ! -f "requirements.txt" ]; then
    echo "❌ 錯誤: 請在 src/framework 目錄下執行此腳本"
    exit 1
fi

echo "📦 安裝 Google Generative AI SDK..."
echo ""

# 嘗試使用 uv (如果可用)
if command -v uv &> /dev/null; then
    echo "使用 uv 安裝..."
    uv pip install google-generativeai
else
    echo "使用 pip 安裝..."
    pip install google-generativeai
fi

# 檢查安裝是否成功
python -c "import google.generativeai" 2>/dev/null

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ 安裝成功！"
    echo ""
    echo "下一步:"
    echo "1. 取得 API key: https://makersuite.google.com/app/apikey"
    echo "2. 修改 Option/merged_config.yaml 的 llm 區段"
    echo "3. 執行測試: python test_gemini.py"
    echo ""
else
    echo ""
    echo "❌ 安裝失敗，請手動安裝:"
    echo "   pip install google-generativeai"
    echo ""
    exit 1
fi

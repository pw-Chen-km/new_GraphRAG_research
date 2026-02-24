#!/usr/bin/env python
"""
Quick test script for Gemini API integration
測試 Gemini API 整合是否正常運作
"""
import asyncio
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from Config.LLMConfig import LLMConfig, LLMType
from Core.Provider.GeminiApi import GeminiLLM


async def test_gemini():
    """Test basic Gemini functionality"""
    
    print("=" * 60)
    print("Gemini API Integration Test")
    print("=" * 60)
    
    # 配置 - 請替換成你的 API key
    config = LLMConfig(
        api_type=LLMType.GEMINI,
        model="gemini-pro",
        api_key="YOUR_GEMINI_API_KEY",  # 請替換成你的 API key
        temperature=0.7,
        max_token=1024
    )
    
    print(f"\n配置:")
    print(f"  - API Type: {config.api_type}")
    print(f"  - Model: {config.model}")
    print(f"  - Temperature: {config.temperature}")
    
    # 建立 LLM 實例
    llm = GeminiLLM(config)
    print("\n✓ Gemini LLM 實例建立成功")
    
    # 測試 1: 簡單的對話
    print("\n" + "-" * 60)
    print("測試 1: 簡單對話")
    print("-" * 60)
    
    messages = [
        {"role": "user", "content": "What is 2+2? Please answer briefly."}
    ]
    
    print("\n發送訊息:")
    print(f"  User: {messages[0]['content']}")
    
    response = await llm.acompletion_text(messages)
    print(f"\n回應:")
    print(f"  Assistant: {response}")
    
    # 測試 2: 帶系統提示的對話
    print("\n" + "-" * 60)
    print("測試 2: 帶系統提示的對話")
    print("-" * 60)
    
    messages = [
        {"role": "system", "content": "You are a helpful math teacher."},
        {"role": "user", "content": "Explain what a prime number is in one sentence."}
    ]
    
    print("\n發送訊息:")
    print(f"  System: {messages[0]['content']}")
    print(f"  User: {messages[1]['content']}")
    
    response = await llm.acompletion_text(messages)
    print(f"\n回應:")
    print(f"  Assistant: {response}")
    
    # 測試 3: JSON 輸出格式
    print("\n" + "-" * 60)
    print("測試 3: JSON 格式輸出")
    print("-" * 60)
    
    messages = [
        {
            "role": "user", 
            "content": "List 3 programming languages with their primary use case. Return as JSON with keys 'language' and 'use_case'."
        }
    ]
    
    print("\n發送訊息:")
    print(f"  User: {messages[0]['content']}")
    
    response = await llm.acompletion_text(messages, format="json")
    print(f"\n回應 (JSON):")
    print(f"  {response}")
    print(f"  Type: {type(response)}")
    
    # 測試 4: 對話歷史
    print("\n" + "-" * 60)
    print("測試 4: 多輪對話")
    print("-" * 60)
    
    messages = [
        {"role": "user", "content": "My name is Alice."},
        {"role": "assistant", "content": "Hello Alice! Nice to meet you."},
        {"role": "user", "content": "What's my name?"}
    ]
    
    print("\n對話歷史:")
    for msg in messages:
        print(f"  {msg['role'].capitalize()}: {msg['content']}")
    
    response = await llm.acompletion_text(messages)
    print(f"\n最新回應:")
    print(f"  Assistant: {response}")
    
    print("\n" + "=" * 60)
    print("✓ 所有測試完成！")
    print("=" * 60)
    
    # 顯示成本資訊（如果有）
    if llm.cost_manager:
        print("\n成本資訊:")
        costs = llm.cost_manager.get_costs()
        print(f"  Total tokens: {costs.total_tokens}")
        print(f"  Prompt tokens: {costs.prompt_tokens}")
        print(f"  Completion tokens: {costs.completion_tokens}")


def main():
    """Main entry point"""
    
    # 檢查 API key 是否已設定
    if "YOUR_GEMINI_API_KEY" in open(__file__).read():
        print("\n⚠️  警告: 請先設定你的 Gemini API key!")
        print("   在此檔案中將 'YOUR_GEMINI_API_KEY' 替換成你的實際 API key")
        print("   或直接修改 config 物件中的 api_key 參數\n")
        print("   取得 API key: https://makersuite.google.com/app/apikey\n")
        return
    
    # 執行非同步測試
    asyncio.run(test_gemini())


if __name__ == "__main__":
    main()

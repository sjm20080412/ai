# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""
# ==============================================================================
# 【區塊 1：匯入所需套件】
# 邏輯說明：
# - os：用來讀取電腦環境變數（放 API Key 比較安全，不要直接寫死在程式裡）。
# - pandas：用來讀取並篩選 CSV 資料庫表格，做輕量版「檢索（Retrieval）」。
# - genai（來自 google-genai）：Google 官方 Gemini API 套件，用來呼叫 AI 生成白話回覆。
# ==============================================================================
import os
from pathlib import Path
from typing import Optional

from google import genai
import pandas as pd


# ==============================================================================
# 【區塊 2：設定 API 金鑰與匯入資料庫檔案】
# 1. 金鑰位置：建議在環境變數設定 GEMINI_API_KEY；本機測試時可暫時填入備用字串，
#    但傳給組員、推上版控或部署上線前請務必清空，避免外洩。
# 2. 資料庫位置：預設與本 .py 檔放在同一資料夾（資訊報告data.csv）。
# ==============================================================================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
if not GEMINI_API_KEY:
    # 【備用金鑰填入處】本機測試可暫時填入 "AIzaSy..."；正式交接／部署請留空 ""
    GEMINI_API_KEY = "AQ.Ab8RN6J3YH0PuMR5T0n-wTFDy0wyksCV0gM0gPyw_Fz-RvmYQg"

BASE_DIR = Path(__file__).resolve().parent
CSV_FILE_PATH = BASE_DIR / "資訊報告data.csv"
MODEL_NAME = "gemini-3.1-flash-lite"

# 模組層級快取：讓 LINE Bot 多次呼叫 ask_bot() 時不必每次重複讀取 CSV
_CACHED_DF: Optional[pd.DataFrame] = None


# ==============================================================================
# 【區塊 3：載入資料庫】
# ==============================================================================
def load_knowledge_base(csv_path: str | Path = CSV_FILE_PATH) -> pd.DataFrame:
    target_path = Path(csv_path)
    if not target_path.is_absolute():
        target_path = BASE_DIR / target_path

    try:
        return pd.read_csv(target_path, encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"找不到資料庫檔案「{target_path}」，請確認它與此 .py 檔在同一個資料夾。"
        ) from exc


def get_knowledge_base(force_reload: bool = False) -> pd.DataFrame:
    """取得已快取的知識庫 DataFrame，供 LINE Bot 多次查詢共用。"""
    global _CACHED_DF
    if _CACHED_DF is None or force_reload:
        _CACHED_DF = load_knowledge_base(CSV_FILE_PATH)
    return _CACHED_DF


# ==============================================================================
# 【區塊 4：RAG 的 R —— 檢索（Retrieval）】
# ==============================================================================
def retrieve_relevant_rows(
    df: pd.DataFrame, query: str, top_k: int = 3
) -> list[dict]:
    cleaned_query = query.strip().lower()
    if not cleaned_query or df.empty:
        return []

    match_mask = pd.Series(False, index=df.index)
    for col in df.columns:
        col_match = (
            df[col]
            .astype(str)
            .str.lower()
            .str.contains(cleaned_query, na=False, regex=False)
        )
        match_mask = match_mask | col_match

    matched_df = df[match_mask].head(top_k)
    return matched_df.to_dict(orient="records")


# ==============================================================================
# 【區塊 5：RAG 的 A + G —— 增強（Augmentation）與生成（Generation）】
# ==============================================================================
def generate_rag_answer(
    query: str,
    retrieved_rows: list[dict],
    api_key: str = GEMINI_API_KEY,
    model_name: str = MODEL_NAME,
) -> str:
    cleaned_query = query.strip()
    if not cleaned_query:
        return (
            "請輸入想查詢的基因或突變關鍵字（例如 mecA、blaNDM-1、rpoB S531L）。\n"
            "※ 本系統僅供學習與科普參考，非臨床診斷依據。"
        )

    if not api_key:
        return (
            "尚未設定 GEMINI_API_KEY！請先設定環境變數，"
            "或在程式【區塊 2】暫時填入你的 API Key。"
        )

    # 【防呆機制】資料庫查無資料時，直接回覆提示，避免 AI 憑空捏造
    if not retrieved_rows:
        return (
            f"精選資料庫中目前查無「{cleaned_query}」的相關資料。\n"
            "建議檢查基因名稱拼字，或改查資料庫內已收錄的關鍵字（如 mecA、blaNDM-1、rpoB S531L）。\n"
            "※ 本系統僅供學習與科普參考，非臨床診斷依據。"
        )

    context_blocks = []
    for idx, row in enumerate(retrieved_rows, start=1):
        lines = [
            f"- {col_name}: {val}"
            for col_name, val in row.items()
            if pd.notna(val) and str(val).strip() != ""
        ]
        context_blocks.append(f"【資料庫紀錄 {idx}】\n" + "\n".join(lines))
    context_text = "\n\n".join(context_blocks)

    prompt = f"""
你是一位親切、擅長用白話解釋的生科系助教。
請嚴格依據下方「檢索到的資料庫資料」回答使用者的問題：
1. 使用大一生物學程度能聽懂的繁體中文說明，段落精簡、條列清楚，適合手機閱讀。
2. 清楚整理「相關對象/菌種或基因」與「核心機制（可搭配簡單生活比喻）」；若有多筆紀錄請分開標示，避免混淆。
3. 資料庫中未提及的細節請勿自行猜測或編造；若資料不足請誠實說明。
4. 最後附上簡短免責聲明：本系統僅供學習與科普參考，非臨床診斷依據。

【檢索到的資料庫資料】
{context_text}

【使用者查詢】
{cleaned_query}
"""

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
        )
        return (response.text or "").strip() or "模型未回傳文字內容，請稍後再試。"
    except Exception:
        return (
            "目前查詢服務暫時忙碌或連線異常，請稍後再試一次。\n"
            "※ 本系統僅供學習與科普參考，非臨床診斷依據。"
        )


# ==============================================================================
# 【區塊 5.5：給 LINE Bot 直接 import 呼叫的單一入口函式】
# 使用方式：
#   from ai import ask_bot
#   reply_text = ask_bot(user_message)
# ==============================================================================
def ask_bot(
    query: str,
    top_k: int = 3,
    api_key: Optional[str] = None,
) -> str:
    """接收使用者文字訊息，完成檢索與白話生成後直接回傳字串給 LINE Bot。"""
    if not isinstance(query, str) or not query.strip():
        return (
            "請輸入想查詢的基因或突變關鍵字（例如 mecA、blaNDM-1、rpoB S531L）。\n"
            "※ 本系統僅供學習與科普參考，非臨床診斷依據。"
        )

    effective_key = (
        api_key.strip() if isinstance(api_key, str) and api_key.strip() else GEMINI_API_KEY
    )

    try:
        kb_df = get_knowledge_base()
    except FileNotFoundError as exc:
        return f"系統知識庫尚未就緒：{exc}"

    found_rows = retrieve_relevant_rows(kb_df, query, top_k=top_k)
    return generate_rag_answer(query, found_rows, api_key=effective_key)


# ==============================================================================
# 【區塊 6：終端機互動測試流程】
# ==============================================================================
if __name__ == "__main__":
    kb_df = get_knowledge_base()
    print(f"資料庫載入成功！共 {len(kb_df)} 筆資料，欄位為：{list(kb_df.columns)}")
    print("請在下方輸入想查詢的菌種（輸入 exit 結束測試）：")

    while True:
        user_query = input("\n查詢關鍵字 > ").strip()
        if user_query.lower() in ("exit", "quit", "q"):
            print("已結束測試。")
            break

        found_rows = retrieve_relevant_rows(kb_df, user_query, top_k=3)
        print(f"[檢索結果] 找到 {len(found_rows)} 筆相關資料。")

        reply = generate_rag_answer(user_query, found_rows, api_key=GEMINI_API_KEY)
        print("\n[系統回覆]\n" + reply)
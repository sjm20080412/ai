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
from google import genai
import pandas as pd


# ==============================================================================
# 【區塊 2：設定 API 金鑰與匯入資料庫檔案（★ 放現有資訊的位置 ★）】
# 1. 金鑰位置：建議在環境變數設定 GEMINI_API_KEY；若在 Spyder 想快速測試，
#    也可暫時填入下方備用字串（但交報告或傳給組員前務必清空，避免外洩）。
# 2. 資料庫位置：將你的 CSV 檔（例如 data.csv）放在和本 .py 檔同一個資料夾，
#    若檔名或路徑不同，修改 CSV_FILE_PATH 即可。
# ==============================================================================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
if not GEMINI_API_KEY:
    # 【備用金鑰填入處】若環境變數沒設好，可暫時貼在引號內測試：例如 "AIzaSy..."
    GEMINI_API_KEY = "AQ.Ab8RN6JFQ_we4WLa3ZnJjj1ZKS73912KgqP6HdNaLFpWJHP-GQ"

CSV_FILE_PATH = "資訊報告data.csv"  # 【資料庫檔案匯入處】修改為你的 CSV 檔名或完整路徑


# ==============================================================================
# 【區塊 3：載入資料庫】
# 邏輯說明：程式啟動時先將 CSV 讀成 DataFrame（表格），後續每次查詢都從記憶體
# 搜尋，速度較快。若找不到檔案或編碼有問題，會清楚印出提示方便排查。
# ==============================================================================
def load_knowledge_base(csv_path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        return df
    except FileNotFoundError:
        raise FileNotFoundError(
            f"找不到資料庫檔案「{csv_path}」，請確認它與此 .py 檔在同一個資料夾。"
        )


# ==============================================================================
# 【區塊 4：RAG 的 R —— 檢索（Retrieval）】
# 邏輯說明：
# 使用者輸入查詢詞（例如 "mecA" 或 "rpoB S531L"）後：
# 1. 去除前後空白並轉小寫，避免大小寫不同查不到。
# 2. 掃描資料表所有欄位，找出包含該關鍵字的資料列。
# 3. 最多取出前 3 筆最相關的資料，避免一次塞太多字給 AI。
# ==============================================================================
def retrieve_relevant_rows(df: pd.DataFrame, query: str, top_k: int = 3) -> list[dict]:
    cleaned_query = query.strip().lower()
    if not cleaned_query or df.empty:
        return []

    # 建立一個全 False 的布林遮罩，逐欄比對是否包含查詢字串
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
# 邏輯說明：
# 1. 防呆判斷：如果資料庫沒查到任何資料，直接回傳固定提示，不讓 AI 亂編。
# 2. 增強（Augmentation）：把檢索到的表格欄位整理成純文字「參考資料」，
#    連同「生科助教角色設定＋防幻覺規則」一起組裝成 Prompt。
# 3. 生成（Generation）：透過 genai.Client 呼叫 Gemini 模型產生白話回覆。
# ==============================================================================
def generate_rag_answer(query: str, retrieved_rows: list[dict], api_key: str) -> str:
    if not api_key:
        return (
            "尚未設定 GEMINI_API_KEY！請先設定環境變數，"
            "或在程式【區塊 2】暫時填入你的 API Key。"
        )

    # 【防呆機制】資料庫查無資料時，直接回覆提示，避免 AI 憑空捏造
    if not retrieved_rows:
        return (
            f"精選資料庫中目前查無「{query}」的相關資料。\n"
            "建議檢查基因名稱拼字，或改查資料庫內已收錄的關鍵字（如 mecA、blaNDM-1、rpoB S531L）。\n"
            "※ 本系統僅供學習與科普參考，非臨床診斷依據。"
        )

    # 將檢索到的每一筆資料轉成清楚的文字段落（Augmentation）
    context_blocks = []
    for idx, row in enumerate(retrieved_rows, start=1):
        lines = [
            f"- {col_name}: {val}"
            for col_name, val in row.items()
            if pd.notna(val) and str(val).strip() != ""
        ]
        context_blocks.append(f"【資料庫紀錄 {idx}】\n" + "\n".join(lines))
    context_text = "\n\n".join(context_blocks)

    # 【Prompt 設計處】可依組員討論調整語氣或輸出格式
    prompt = f"""
你是一位親切、擅長用白話解釋的生科系助教。
請嚴格依據下方「檢索到的資料庫資料」回答使用者的問題：
1. 使用大一生物學程度能聽懂的繁體中文說明。
2. 清楚整理「相關對象/菌種或基因」、與「核心機制（可搭配簡單生活比喻）」。
3. 資料庫中未提及的細節請勿自行猜測或編造；若資料不足請誠實說明。
4. 最後附上簡短免責聲明：本系統僅供學習與科普參考，非臨床診斷依據。

【檢索到的資料庫資料】
{context_text}

【使用者查詢】
{query}
"""

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=prompt,
    )
    return response.text or "模型未回傳文字內容，請稍後再試。"
def ask_bot(query: str) -> str:
    df = load_knowledge_base(CSV_FILE_PATH)
    retrieved_rows = retrieve_relevant_rows(df, query, top_k=3)
    return generate_rag_answer(query, retrieved_rows, GEMINI_API_KEY)

# ==============================================================================
# 【區塊 6：主程式測試流程】
# 邏輯說明：在 Spyder 執行後，會先載入資料庫，接著在右下角 IPython Console
# 出現輸入提示；輸入關鍵字即可看到檢索結果與 AI 白話回答，輸入 exit 結束。
# ==============================================================================
if __name__ == "__main__":
    kb_df = load_knowledge_base(CSV_FILE_PATH)
    print(f"資料庫載入成功！共 {len(kb_df)} 筆資料，欄位為：{list(kb_df.columns)}")
    print("請在下方輸入想查詢的基因（輸入 exit 結束測試）：")

    while True:
        user_query = input("\n查詢關鍵字 > ").strip()
        if user_query.lower() in ("exit", "quit", "q"):
            print("已結束測試。")
            break

        # 步驟 1：檢索（R）
        found_rows = retrieve_relevant_rows(kb_df, user_query, top_k=3)
        print(f"[檢索結果] 找到 {len(found_rows)} 筆相關資料。")

        # 步驟 2 & 3：增強並生成白話回答（A + G）
        reply = generate_rag_answer(user_query, found_rows, GEMINI_API_KEY)
        print("\n[系統回覆]\n" + reply)



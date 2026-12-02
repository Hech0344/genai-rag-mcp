# genai-rag-mcp：課程教材 RAG 助教（MCP Server）

「生成式 AI 基礎與應用」課程作業。

在 LM Studio 裡跟本機的 LLaMA 3 對話，就能讓它：

1. **自動下載課程教材**：登入中原大學 iLearning，抓下 PDF / PPTX 教材。
2. **建立 RAG 向量索引**：解析教材、切分文字、產生 embedding。
3. **回答課程問題**：用向量相似度檢索相關投影片，並附上週次與頁碼。

以上三個功能都包成 MCP 工具，由 LLM 自行判斷何時呼叫。

## 系統架構

```
User ⇄ LLaMA 3 (LM Studio) ⇄ MCP Server (server.py) ⇄ Vector Store (RAG Index)
                                       │
               ┌───────────────────────┼───────────────────────┐
     downloader_cycu.py       build_ppt_index.py           rag_query.py
       資料獲取                    向量化索引                  檢索與生成
  iLearning → PDF/PPTX     Discover → Extract → Chunk     問題 → 相似度搜尋
                           → Embed → Build Index           → 相關段落
```

| 檔案 | 說明 |
|---|---|
| `server.py` | FastMCP 伺服器，把三個模組包成工具，並以背景 job 管理長時間任務 |
| `downloader_cycu.py` | 用 Playwright 經 CYCU M365 登入 iLearning 並下載教材 |
| `build_ppt_index.py` | 解析 PDF/PPTX、切 chunk、呼叫 LM Studio embedding，輸出 `embeddings.npy` / `metadata.jsonl` |
| `rag_query.py` | 讀取向量庫，回傳最相關的教材片段 |

MCP 工具：`start_download_assets`、`build_ppt_index_with_args`、`rag_query`、`get_job_status`、`list_jobs`、`ping`

## 安裝

```bash
pip install -r requirements.txt
playwright install chromium
```

LM Studio 需要：
- 載入對話模型（例如 `meta-llama-3-8b-instruct`）
- 載入 embedding 模型 `nomic-embed-text-v1.5`，並開啟本機伺服器（`http://127.0.0.1:1234`）

## 設定

```bash
cp .env.example .env   # Windows：copy .env.example .env
```

在 `.env` 填入自己的 iLearning 帳號密碼。**`.env` 已列在 `.gitignore`，不會被上傳。**

## 在 LM Studio 中掛上 MCP Server

編輯 LM Studio 的 `mcp.json`：

```json
{
  "mcpServers": {
    "cycu-ilearning-downloader": {
      "command": "C:/path/to/python.exe",
      "args": ["C:/path/to/genai-rag-mcp/server.py"]
    }
  }
}
```

接著就可以直接用自然語言下指令，例如：
- 「幫我下載生成式人工智慧這堂課的上課資料」
- 「幫我建立 RAG 的 INDEX」
- 「請問哪一週有教到 RAG 實作？告訴我第幾頁」

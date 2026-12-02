from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import requests


# =========================
# Config
# =========================

VECTOR_DIR = Path(os.getenv("RAG_VECTOR_DIR", str(Path(__file__).resolve().parent / "vector_store")))
EMB_FILE = VECTOR_DIR / "embeddings.npy"
META_FILE = VECTOR_DIR / "metadata.jsonl"
MANIFEST_FILE = VECTOR_DIR / "index_manifest.json"

LMSTUDIO_EMB_URL = os.getenv("LMSTUDIO_EMBED_URL", "http://127.0.0.1:1234/v1/embeddings")
LMSTUDIO_EMB_MODEL = os.getenv("LMSTUDIO_EMBED_MODEL", "nomic-embed-text-v1.5")

# 讀入後會快取在記憶體（CLI/工具多次呼叫時更快）
_CACHE: Dict[str, Any] = {}


# =========================
# Loaders
# =========================
def load_meta(meta_path: Path) -> List[Dict[str, Any]]:
    if not meta_path.exists():
        raise FileNotFoundError(f"meta not found: {meta_path}")

    metas: List[Dict[str, Any]] = []
    with meta_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            metas.append(json.loads(line))
    return metas


def load_embeddings(emb_path: Path) -> np.ndarray:
    if not emb_path.exists():
        raise FileNotFoundError(f"embeddings not found: {emb_path}")
    mat = np.load(emb_path)
    if not isinstance(mat, np.ndarray):
        raise ValueError("embeddings.npy is not a numpy array")
    mat = mat.astype(np.float32)
    if mat.ndim != 2:
        raise ValueError(f"embeddings.npy must be 2D, got ndim={mat.ndim}")
    return mat


def get_store() -> Dict[str, Any]:
    """
    回傳：
      {
        "matrix": (N, D) float32,
        "matrix_norm": (N, D) float32 (已做 L2 normalize),
        "metas": List[...], len==N
      }
    """
    cache_key = str(VECTOR_DIR.resolve())
    if cache_key in _CACHE:
        return _CACHE[cache_key]

    matrix = load_embeddings(EMB_FILE)
    metas = load_meta(META_FILE)

    if len(metas) != matrix.shape[0]:
        raise ValueError(
            f"metadata.jsonl count != embeddings rows: metas={len(metas)} rows={matrix.shape[0]}"
        )

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix_norm = (matrix / norms).astype(np.float32)

    store = {"matrix": matrix, "matrix_norm": matrix_norm, "metas": metas}
    _CACHE[cache_key] = store
    return store


# =========================
# LM Studio embedding
# =========================
def embed_query_lmstudio(text: str) -> np.ndarray:
    resp = requests.post(
        LMSTUDIO_EMB_URL,
        json={"model": LMSTUDIO_EMB_MODEL, "input": [text]},
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json().get("data", [])
    if not data:
        raise ValueError("LM Studio embeddings returned empty data")
    data = sorted(data, key=lambda x: x.get("index", 0))
    vec = np.array(data[0]["embedding"], dtype=np.float32)
    if vec.ndim != 1:
        raise ValueError("LM Studio embedding must be a 1D vector")
    n = float(np.linalg.norm(vec))
    if n == 0.0:
        n = 1.0
    return (vec / n).astype(np.float32)


# =========================
# Formatting for LLM
# =========================
def format_contexts_for_llm(contexts: List[Dict[str, Any]]) -> str:
    if not contexts:
        return ""

    lines: List[str] = []
    for i, c in enumerate(contexts, start=1):
        src = (
            f'{c.get("course_name")} / {c.get("week")} / {c.get("file_name")} '
            f'/ page {c.get("page_number")} (index {c.get("page_index")})'
        )

        text = (c.get("text") or "").strip()
        lines.append(f"[{i}] SOURCE: {src}\n{text}\n")
    return "\n".join(lines).strip()


# =========================
# Query logic
# =========================
def _matches_filters(
    meta_item: Dict[str, Any],
    course_name: Optional[str],
    file_name: Optional[str],
) -> bool:
    md = meta_item.get("metadata", {}) or {}

    cn = (md.get("course_name") or "").lower()
    fn = (md.get("file_name") or "").lower()

    # course_name: 改為「包含」匹配
    if course_name:
        q = course_name.lower()
        if q not in cn:
            return False

    # file_name: 也改為「包含」匹配（支援 week6、GAI_week6 等）
    if file_name:
        qf = file_name.lower()
        if qf not in fn:
            return False

    return True

def _safe_get_context_item(meta_item: Dict[str, Any], score: float) -> Dict[str, Any]:
    md = meta_item.get("metadata", {}) or {}
    return {
        "text": meta_item.get("text", ""),
        "course_name": md.get("course_name"),
        "week": md.get("week"),
        "file_name": md.get("file_name"),
        "file_path": md.get("file_path"),
        "page_index": md.get("page_index"),
        "page_number": md.get("page_number"),
        "score": float(score),
        "chunk_id": meta_item.get("chunk_id"),
    }



def query_pdf_rag(
    question: str,
    top_k: int = 5,
    course_name: Optional[str] = None,
    file_name: Optional[str] = None,
    fetch_multiplier: int = 8,
) -> Dict[str, Any]:
    if not question or not question.strip():
        raise ValueError("question is empty")
    if top_k <= 0:
        raise ValueError("top_k must be > 0")

    store = get_store()
    matrix_norm: np.ndarray = store["matrix_norm"]
    metas: List[Dict[str, Any]] = store["metas"]

    q = embed_query_lmstudio(question)  # (D,)

    if matrix_norm.shape[1] != q.shape[0]:
        raise ValueError(
            f"dim mismatch: embeddings_dim={matrix_norm.shape[1]} query_dim={q.shape[0]}"
        )

    # cosine similarity (因為都已 normalize)
    scores = matrix_norm @ q  # (N,)

    fetch_k = max(top_k * fetch_multiplier, top_k)
    k = min(fetch_k, scores.shape[0])

    if k <= 0:
        ids: List[int] = []
    else:
        cand = np.argpartition(scores, -k)[-k:]
        cand = cand[np.argsort(scores[cand])[::-1]]
        ids = cand.tolist()

    contexts: List[Dict[str, Any]] = []
    seen_chunk_ids = set()

    scanned = 0
    matched = 0

    for idx in ids:
        scanned += 1
        meta_item = metas[idx]
        if not _matches_filters(meta_item, course_name, file_name):
            continue
        matched += 1

        file_key = (
            (meta_item.get("metadata") or {}).get("file_path")
            or meta_item.get("relpath")
            or meta_item.get("doc_id")
        )
        chunk_id = meta_item.get("chunk_id")

        key = (file_key, chunk_id)
        if file_key is not None and chunk_id is not None:
            if key in seen_chunk_ids:
                continue
            seen_chunk_ids.add(key)

        contexts.append(_safe_get_context_item(meta_item, float(scores[idx])))

        if len(contexts) >= top_k:
            break


    result = {
        "question": question,
        "top_k": top_k,
        "filters": {"course_name": course_name, "file_name": file_name},
        "contexts": contexts,
        "context_text": format_contexts_for_llm(contexts),
        "stats": {
            "vector_dir": str(VECTOR_DIR),
            "fetched_from_numpy": k,
            "scanned": scanned,
            "matched_filters": matched,
            "returned": len(contexts),
            "meta_records": len(metas),
            "dim": int(matrix_norm.shape[1]) if matrix_norm.ndim == 2 else 0,
            "embed_provider": "lmstudio",
            "embed_model": LMSTUDIO_EMB_MODEL,
        },
    }
    return result


# =========================
# JSON stdin/stdout mode (方便接 MCP / tool runner)
# =========================
def run_json_stdin_stdout() -> None:
    import sys

    raw_bytes = sys.stdin.buffer.read()
    if not raw_bytes:
        raise ValueError("stdin is empty (expected JSON)")

    raw = raw_bytes.decode("utf-8", errors="replace").strip()
    if not raw:
        raise ValueError("stdin is empty after decode (expected JSON)")

    payload = json.loads(raw)
    question = payload.get("question") or payload.get("q")
    top_k = int(payload.get("top_k", 5))
    course_name = payload.get("course_name")
    file_name = payload.get("file_name")
    fetch_multiplier = int(payload.get("fetch_multiplier", 8))

    out = query_pdf_rag(
        question=str(question),
        top_k=top_k,
        course_name=course_name,
        file_name=file_name,
        fetch_multiplier=fetch_multiplier,
    )
    sys.stdout.write(json.dumps(out, ensure_ascii=False, indent=2))
    sys.stdout.flush()



# =========================
# CLI entry
# =========================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--q", help="你的問題（CLI 模式）")
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--course_name", type=str, default=None)
    parser.add_argument("--file_name", type=str, default=None)
    parser.add_argument("--fetch_multiplier", type=int, default=8)
    parser.add_argument("--json_stdin", action="store_true", help="從 stdin 讀 JSON，輸出 JSON（適合工具呼叫）")
    args = parser.parse_args()

    if args.json_stdin:
        run_json_stdin_stdout()
    else:
        if not args.q:
            raise ValueError("CLI mode requires --q, or use --json_stdin")
        out = query_pdf_rag(
            question=args.q,
            top_k=args.top_k,
            course_name=args.course_name,
            file_name=args.file_name,
            fetch_multiplier=args.fetch_multiplier,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))
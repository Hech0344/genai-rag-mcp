from __future__ import annotations
import requests
import threading
import argparse
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
import numpy as np

# =========================
# Defaults / Config
# =========================
DEFAULT_EXTS = {".pdf", ".pptx"}
DEFAULT_CACHE_DIR = os.getenv("HF_HOME", str(Path(__file__).resolve().parent / "hf_cache"))


def _ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(msg, flush=True)


def step_start(step: str) -> None:
    log(f"{_ts()} STEP={step} start")


def step_ok(step: str, **kwargs: Any) -> None:
    extra = " ".join([f"{k}={v}" for k, v in kwargs.items()])
    log(f"{_ts()} STEP={step} ok {extra}".rstrip())


def step_warn(step: str, msg: str) -> None:
    log(f"{_ts()} STEP={step} warn {msg}")


def step_fail(step: str, msg: str) -> None:
    log(f"{_ts()} STEP={step} fail {msg}")


def read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

"""
def setup_hf_cache(cache_dir: str) -> None:
    os.environ["HF_HOME"] = cache_dir
    os.environ["HF_HUB_CACHE"] = cache_dir
    # os.environ["TRANSFORMERS_CACHE"] = cache_dir  # deprecated, do not use
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
"""
def setup_hf_cache(cache_dir: str) -> None:
    # 1. 設定快取路徑
    os.environ["HF_HOME"] = cache_dir
    os.environ["HF_HUB_CACHE"] = cache_dir
    # ==========================================

    #os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def sha1_hex(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()


@dataclass
class FileEntry:
    relpath: str
    abspath: str
    size: int
    mtime: float
    signature: str
    doc_id: str


def compute_signature(p: Path) -> str:
    st = p.stat()
    # Fast signature: mtime + size. Enough for courseware.
    return f"{int(st.st_mtime)}|{st.st_size}"


def compute_doc_id(relpath: str, signature: str) -> str:
    # Important: unchanged file keeps same doc_id across runs.
    return sha1_hex(relpath.replace("\\", "/") + "|" + signature)[:16]


def discover_files(root: Path, exts: set[str]) -> List[FileEntry]:
    out: List[FileEntry] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in exts:
            continue
        rel = str(p.relative_to(root))
        sig = compute_signature(p)
        doc_id = compute_doc_id(rel, sig)
        st = p.stat()
        out.append(
            FileEntry(
                relpath=rel,
                abspath=str(p),
                size=int(st.st_size),
                mtime=float(st.st_mtime),
                signature=sig,
                doc_id=doc_id,
            )
        )
    out.sort(key=lambda x: x.relpath.lower())
    return out


# =========================
# Extractors
# =========================
def extract_pdf_pages(path: Path) -> List[Dict[str, Any]]:
    from pypdf import PdfReader  # type: ignore

    reader = PdfReader(str(path))
    out: List[Dict[str, Any]] = []
    for pi, page in enumerate(reader.pages):
        t = (page.extract_text() or "").strip()
        if t:
            out.append({"page_index": pi, "text": t})
    return out


def extract_pptx_pages(path: Path) -> List[Dict[str, Any]]:
    from pptx import Presentation  # type: ignore

    prs = Presentation(str(path))
    out: List[Dict[str, Any]] = []
    for si, slide in enumerate(prs.slides):
        parts: List[str] = []
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                t = (shape.text or "").strip()
                if t:
                    parts.append(t)
        t = "\n".join(parts).strip()
        if t:
            out.append({"page_index": si, "text": t})
    return out


def extract_pages(path: Path) -> List[Dict[str, Any]]:
    suf = path.suffix.lower()
    if suf == ".pdf":
        return extract_pdf_pages(path)
    if suf == ".pptx":
        return extract_pptx_pages(path)
    return []


# =========================
# Chunking
# =========================
def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    if chunk_size <= 0:
        return [text]

    chunks: List[str] = []
    start = 0
    n = len(text)
    step = max(1, chunk_size - max(0, overlap))
    while start < n:
        end = min(n, start + chunk_size)
        chunks.append(text[start:end])
        if end >= n:
            break
        start += step
    return chunks


# =========================
# Embedder
# =========================
class Embedder:
    def __init__(self, model_name: str, cache_dir: str, device: str = "cpu"):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.device = device
        self.dim = None

        # ✅ 改用 LM Studio embeddings
        self._mode = "lmstudio"
        self._emb_url = "http://127.0.0.1:1234/v1/embeddings"
        self._emb_model = "nomic-embed-text-v1.5"  # LM Studio 裡啟用的 embedding model

        log(f"{_ts()} Embedder: use LM Studio embeddings model={self._emb_model}")


    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        import requests
        import numpy as np

        if not texts:
            return np.zeros((0, int(self.dim or 0)), dtype=np.float32)

        vecs = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]

            resp = requests.post(
                self._emb_url,
                json={
                    "model": self._emb_model,
                    "input": batch,
                },
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()["data"]

            # OpenAI-compatible format
            data = sorted(data, key=lambda x: x["index"])
            for item in data:
                vecs.append(item["embedding"])

        mat = np.array(vecs, dtype=np.float32)
        self.dim = int(mat.shape[1])
        return mat

# =========================
# Pipeline
# =========================
def run(
    dest_dir: Path,
    out_dir: Path,
    cache_dir: Path,
    mode: str,
    model_name: str,
    chunk_size: int,
    overlap: int,
    batch_size: int,
    device: str,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    run_id = time.strftime("run_%Y%m%d_%H%M%S")
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    meta_path = run_dir / "run_meta.json"
    write_json(
        meta_path,
        {
            "run_id": run_id,
            "created_at": _ts(),
            "dest_dir": str(dest_dir),
            "out_dir": str(out_dir),
            "cache_dir": str(cache_dir),
            "mode": mode,
            "model_name": model_name,
            "chunk_size": chunk_size,
            "overlap": overlap,
            "batch_size": batch_size,
            "device": device,
        },
    )

    # Prior state (for incremental)
    current_path = out_dir / "current.json"
    prev_manifest: Dict[str, Any] = {}
    prev_run_dir: Optional[Path] = None

    if mode == "incremental":
        cur = read_json(current_path, default={})
        prev_run_id = cur.get("run_id")
        if prev_run_id:
            prev_run_dir = runs_dir / str(prev_run_id)
            prev_manifest_path = prev_run_dir / "files_manifest.json"
            prev_manifest = read_json(prev_manifest_path, default={})

    # Step 1: discover
    t0 = time.time()
    step_start("discover")
    files = discover_files(dest_dir, DEFAULT_EXTS)
    files_manifest = {
        "run_id": run_id,
        "files": [vars(f) for f in files],
    }
    write_json(run_dir / "files_manifest.json", files_manifest)

    prev_sig_map: Dict[str, str] = {}
    if isinstance(prev_manifest, dict):
        for raw in prev_manifest.get("files", []) or []:
            try:
                relp = str(raw["relpath"])
                prev_sig_map[relp] = str(raw["signature"])
            except Exception:
                continue

    todo: List[FileEntry] = []
    skipped: int = 0
    skipped_doc_ids: List[str] = []

    for f in files:
        if mode == "incremental":
            old_sig = prev_sig_map.get(f.relpath)
            if old_sig and old_sig == f.signature:
                # Only skip when previous run has the required embedding artifacts for this doc.
                can_skip = False
                if prev_run_dir is not None:
                    prev_vec = prev_run_dir / "embeddings" / f"{f.doc_id}.npy"
                    prev_meta = prev_run_dir / "embeddings" / f"{f.doc_id}.meta.jsonl"
                    if prev_vec.exists() and prev_meta.exists():
                        can_skip = True
                if can_skip:
                    skipped += 1
                    skipped_doc_ids.append(f.doc_id)
                    continue
        todo.append(f)

    write_json(run_dir / "todo_files.json", {"run_id": run_id, "todo": [vars(x) for x in todo]})
    step_ok("discover", total=len(files), todo=len(todo), skipped=skipped, elapsed=f"{time.time()-t0:.2f}s")

    # Prep output subdirs
    extracted_dir = run_dir / "extracted"
    chunks_dir = run_dir / "chunks"
    emb_dir = run_dir / "embeddings"
    index_dir = run_dir / "index"
    extracted_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    emb_dir.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)

    # For incremental mode, carry over embeddings for unchanged documents so this run's index is complete.
    if mode == "incremental" and prev_run_dir is not None and skipped_doc_ids:
        prev_emb_dir = prev_run_dir / "embeddings"
        for doc_id in skipped_doc_ids:
            src_vec = prev_emb_dir / f"{doc_id}.npy"
            src_meta = prev_emb_dir / f"{doc_id}.meta.jsonl"
            dst_vec = emb_dir / f"{doc_id}.npy"
            dst_meta = emb_dir / f"{doc_id}.meta.jsonl"
            try:
                if src_vec.exists() and not dst_vec.exists():
                    dst_vec.write_bytes(src_vec.read_bytes())
                if src_meta.exists() and not dst_meta.exists():
                    dst_meta.write_bytes(src_meta.read_bytes())
            except Exception as e:
                step_warn("discover", f"carry_over doc_id={doc_id} err={e}")

    # Step 2: extract
    t0 = time.time()
    step_start("extract")
    ok_count = 0
    fail_count = 0
    for f in todo:
        in_path = Path(f.abspath)
        out_path = extracted_dir / f"{f.doc_id}.pages.jsonl"
        try:
            pages = extract_pages(in_path)
            with out_path.open("w", encoding="utf-8") as wf:
                for item in pages:
                    wf.write(json.dumps(item, ensure_ascii=False) + "\n")
            ok_count += 1
        except Exception as e:
            fail_count += 1
            step_warn("extract", f"doc_id={f.doc_id} rel={f.relpath} err={e}")
    step_ok("extract", ok=ok_count, skipped=0, failed=fail_count, elapsed=f"{time.time()-t0:.2f}s")

    # Step 3: chunk
    t0 = time.time()
    step_start("chunk")
    chunk_ok = 0
    chunk_skip = 0
    for f in todo:
        in_path = extracted_dir / f"{f.doc_id}.pages.jsonl"
        out_path = chunks_dir / f"{f.doc_id}.jsonl"
        if not in_path.exists():
            chunk_skip += 1
            continue
        try:
            items: List[Dict[str, Any]] = []
            with in_path.open("r", encoding="utf-8", errors="replace") as rf:
                for line in rf:
                    if line.strip():
                        items.append(json.loads(line))

            chunk_id = 0
            with out_path.open("w", encoding="utf-8") as wf:
                for it in items:
                    page_index = int(it.get("page_index", -1))
                    page_text = str(it.get("text", "") or "")
                    parts = chunk_text(page_text, chunk_size=chunk_size, overlap=overlap)
                    for part in parts:
                        wf.write(
                            json.dumps(
                                {"chunk_id": chunk_id, "page_index": page_index, "text": part},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        chunk_id += 1
            chunk_ok += 1
        except Exception as e:
            step_warn("chunk", f"doc_id={f.doc_id} rel={f.relpath} err={e}")
    step_ok("chunk", ok=chunk_ok, skipped=chunk_skip, elapsed=f"{time.time()-t0:.2f}s")

    # Step 4: embed
    t0 = time.time()
    step_start("embed")
    log(f"{_ts()} STEP=embed enter")  # 新增：確認真的進到 embed
    stop_hb = threading.Event()

    def _heartbeat():
        last = time.time()
        while not stop_hb.is_set():
            time.sleep(5)  # 每 5 秒檢查一次
            now = time.time()
            if now - last >= 20:  # 每 20 秒印一次
                log(f"{_ts()} STEP=embed heartbeat alive")
                last = now

    hb_thread = threading.Thread(target=_heartbeat, daemon=True)
    hb_thread.start()

    setup_hf_cache(str(cache_dir))
    
    import sys, os
    print("[dbg] exe =", sys.executable, flush=True)
    print(
        "[dbg] HF_HUB_OFFLINE =", os.getenv("HF_HUB_OFFLINE"),
        "TRANSFORMERS_OFFLINE =", os.getenv("TRANSFORMERS_OFFLINE"),
        "HF_HOME =", os.getenv("HF_HOME"),
        flush=True,
    )
    log(f"{_ts()} STEP=embed model_load start model={model_name} device={device} cache_dir={cache_dir}")  # 新增
    try:
        embedder = Embedder(model_name=model_name, cache_dir=str(cache_dir), device=device)
    except Exception as e:
        stop_hb.set()
        step_fail("embed", str(e))
        return 2
    log(f"{_ts()} STEP=embed model_load ok mode={getattr(embedder, '_mode', '?')} dim={embedder.dim}")  # 新增


    emb_ok = 0
    emb_skip = 0
    emb_fail = 0

    for f in todo:
        in_path = chunks_dir / f"{f.doc_id}.jsonl"
        vec_path = emb_dir / f"{f.doc_id}.npy"
        meta_path = emb_dir / f"{f.doc_id}.meta.jsonl"

        if vec_path.exists() and meta_path.exists():
            emb_skip += 1
            continue
        if not in_path.exists():
            emb_fail += 1
            continue

        try:
            chunk_texts: List[str] = []
            chunk_ids: List[int] = []
            page_indexes: List[int] = []

            with in_path.open("r", encoding="utf-8", errors="replace") as rf:
                for line in rf:
                    obj = json.loads(line)
                    chunk_ids.append(int(obj["chunk_id"]))
                    chunk_texts.append(str(obj["text"]))
                    page_indexes.append(int(obj.get("page_index", -1)))

            if not chunk_texts:
                # Still create empty artifacts to make incremental safe.
                np.save(vec_path, np.zeros((0, int(embedder.dim or 0)), dtype=np.float32))
                meta_path.write_text("", encoding="utf-8")
                emb_ok += 1
                continue

            total = len(chunk_texts)
            total_batches = (total + batch_size - 1) // batch_size
            log(f"{_ts()} STEP=embed doc_start doc_id={f.doc_id} chunks={total} batches={total_batches} rel={f.relpath}")

            vec_parts: List[np.ndarray] = []
            for bi, start in enumerate(range(0, total, batch_size), start=1):
                batch = chunk_texts[start : start + batch_size]

                # 這裡每批都呼叫一次 encode，確保會有機會插入 progress log
                vec_part = embedder.encode(batch, batch_size=batch_size)
                vec_parts.append(vec_part)

                # 每 10 批（或第一批/最後一批）印一次
                if bi == 1 or bi == total_batches or (bi % 10 == 0):
                    done = min(start + batch_size, total)
                    log(f"{_ts()} STEP=embed progress doc_id={f.doc_id} batch={bi}/{total_batches} chunks_done={done}/{total}")

            vecs = np.vstack(vec_parts).astype(np.float32) if vec_parts else np.zeros((0, int(embedder.dim or 0)), dtype=np.float32)
            np.save(vec_path, vecs)


            with meta_path.open("w", encoding="utf-8") as wf:
                for i, cid in enumerate(chunk_ids):
                    rel = f.relpath.replace("\\", "/")
                    p = Path(rel)
                    week = None
                    m = re.search(r"(week\d+)", p.name, re.IGNORECASE)
                    if m:
                        week = m.group(1)
                    wf.write(
                        json.dumps(
                            {
                                "doc_id": f.doc_id,
                                "relpath": rel,
                                "chunk_id": cid,
                                "text": chunk_texts[i],
                                "metadata": {
                                    "course_name": p.parts[0] if len(p.parts) > 1 else None,
                                    "file_name": p.name,
                                    "file_path": rel,
                                    "week": week, 
                                    "page_index": page_indexes[i] if page_indexes[i] >= 0 else None,
                                    "page_number": (page_indexes[i] + 1) if page_indexes[i] >= 0 else None,
                                },
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            emb_ok += 1
        except Exception as e:
            emb_fail += 1
            step_warn("embed", f"doc_id={f.doc_id} rel={f.relpath} err={e}")
    stop_hb.set()
    step_ok("embed", ok=emb_ok, skipped=emb_skip, failed=emb_fail, elapsed=f"{time.time()-t0:.2f}s")

    # Step 5: build index (flat numpy + jsonl)
    t0 = time.time()
    step_start("build_index")

    vec_blocks: List[np.ndarray] = []
    meta_all: List[Dict[str, Any]] = []

    for meta_file in sorted(emb_dir.glob("*.meta.jsonl")):
        vec_file = meta_file.parent / (meta_file.name.replace(".meta.jsonl", ".npy"))
        if not vec_file.exists():
            continue
        try:
            vecs = np.load(vec_file)
            vec_blocks.append(vecs.astype(np.float32))
            with meta_file.open("r", encoding="utf-8", errors="replace") as rf:
                for line in rf:
                    if line.strip():
                        meta_all.append(json.loads(line))
        except Exception as e:
            step_warn("build_index", f"load {meta_file.name} err={e}")

    if vec_blocks:
        matrix = np.vstack(vec_blocks).astype(np.float32)
    else:
        matrix = np.zeros((0, int(embedder.dim or 0)), dtype=np.float32)

    np.save(index_dir / "embeddings.npy", matrix)

    with (index_dir / "metadata.jsonl").open("w", encoding="utf-8") as wf:
        for m in meta_all:
            wf.write(json.dumps(m, ensure_ascii=False) + "\n")

    write_json(
        index_dir / "index_manifest.json",
        {
            "run_id": run_id,
            "model_name": model_name,
            "dim": int(matrix.shape[1]) if matrix.ndim == 2 else 0,
            "count": int(matrix.shape[0]) if matrix.ndim == 2 else 0,
        },
    )

    step_ok(
        "build_index",
        count=int(matrix.shape[0]) if matrix.ndim == 2 else 0,
        dim=int(matrix.shape[1]) if matrix.ndim == 2 else 0,
        elapsed=f"{time.time()-t0:.2f}s",
    )

    # Step 6: validate
    t0 = time.time()
    step_start("validate")
    manifest = read_json(index_dir / "index_manifest.json", default={})
    ok = True
    if not isinstance(manifest, dict) or manifest.get("count") is None:
        ok = False
    write_json(
        run_dir / "validate.json",
        {
            "run_id": run_id,
            "ok": ok,
            "index_manifest": manifest,
        },
    )
    step_ok("validate", ok=ok, elapsed=f"{time.time()-t0:.2f}s")

    # Publish current
    write_json(out_dir / "current.json", {"run_id": run_id, "updated_at": _ts()})

    # Copy index to vector_store root for RAG
    for fname in ["embeddings.npy", "metadata.jsonl", "index_manifest.json"]:
        src = index_dir / fname
        dst = out_dir / fname
        if src.exists():
            dst.write_bytes(src.read_bytes())
            
    log(f"{_ts()} PUBLISH current.json run_id={run_id}")
    return 0


# =========================
# CLI
# =========================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build RAG index from PDFs/PPTX (with HF cache)")
    p.add_argument("--dest_dir", required=True, help="Input folder containing PDFs/PPTX (recursive)")
    p.add_argument("--out_dir", required=True, help="Output vector_store folder")
    p.add_argument("--cache_dir", default=DEFAULT_CACHE_DIR, help="HF cache folder")
    p.add_argument("--mode", choices=["auto", "full", "incremental"], default="auto")
    p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2", help="Embedding model name")
    p.add_argument("--chunk_size", type=int, default=900, help="Chars per chunk")
    p.add_argument("--overlap", type=int, default=120, help="Chars overlap")
    p.add_argument("--batch_size", type=int, default=32, help="Embedding batch size")
    p.add_argument("--device", default="cpu", help="cpu or cuda")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    dest_dir = Path(args.dest_dir)
    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)

    # Early sanity
    step_start("init")
    if not dest_dir.exists():
        step_fail("init", f"dest_dir not found: {dest_dir}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Make HF cache deterministic early
    setup_hf_cache(str(cache_dir))

    # Auto mode: first build uses full, later runs use incremental
    effective_mode = args.mode
    if args.mode == "auto":
        root_ready = (
            (out_dir / "embeddings.npy").exists()
            and (out_dir / "metadata.jsonl").exists()
            and (out_dir / "index_manifest.json").exists()
        )
        effective_mode = "incremental" if root_ready else "full"

    step_ok(
        "init",
        dest_dir=str(dest_dir),
        out_dir=str(out_dir),
        cache_dir=str(cache_dir),
        mode=effective_mode,
        requested_mode=args.mode,
        model=args.model,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        batch_size=args.batch_size,
        device=args.device,
    )

    try:
        rc = run(
            dest_dir=dest_dir,
            out_dir=out_dir,
            cache_dir=cache_dir,
            mode=effective_mode,
            model_name=args.model,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            batch_size=args.batch_size,
            device=args.device,
        )
        return rc
    except KeyboardInterrupt:
        step_fail("main", "KeyboardInterrupt")
        return 130
    except Exception as e:
        step_fail("main", f"Unhandled exception: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

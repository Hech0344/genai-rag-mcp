# server.py
from __future__ import annotations

import json
import os
import sys
import time
import uuid
import threading
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Optional, List

from fastmcp import FastMCP

# =========================
# Environment (可用環境變數覆寫)
# =========================
_HERE = Path(__file__).resolve().parent
FIXED_PYTHON = os.getenv("RAG_PYTHON", sys.executable)
FIXED_DOWNLOAD_DIR = os.getenv("RAG_DOWNLOAD_DIR", str(_HERE / "downloads"))
FIXED_VECTOR_STORE_DIR = os.getenv("RAG_VECTOR_DIR", str(_HERE / "vector_store"))
FIXED_HF_CACHE_DIR = os.getenv("HF_HOME", str(_HERE / "hf_cache"))

# =========================
# App / Paths
# =========================
APP_NAME = "ai-cs545t-mcp-server"
BASE_DIR = Path(__file__).resolve().parent
STATE_DIR = BASE_DIR / "state"
LOG_DIR = BASE_DIR / "logs"

STATE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

JOBS_STATE_PATH = STATE_DIR / "jobs_state.json"

# =========================
# Helpers
# =========================
def _ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _now_epoch() -> float:
    return time.time()


def _safe_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _safe_read_json(path: Path, default: Any) -> Any:
    try:
        if not path.exists():
            return default
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _tail_lines(path: Path, max_lines: int = 40) -> List[str]:
    if not path.exists():
        return []
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            block = 4096
            data = b""
            pos = size
            while pos > 0 and data.count(b"\n") <= max_lines:
                read_size = block if pos >= block else pos
                pos -= read_size
                f.seek(pos, os.SEEK_SET)
                data = f.read(read_size) + data
            text = data.decode("utf-8", errors="replace")
            lines = text.splitlines()
            return lines[-max_lines:]
    except Exception as e:
        return [f"{_ts()} [server] tail error: {e}"]


def _ensure_fixed_paths() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python_exists": Path(FIXED_PYTHON).exists(),
        "download_dir_exists": Path(FIXED_DOWNLOAD_DIR).exists(),
        "vector_store_dir_exists": Path(FIXED_VECTOR_STORE_DIR).exists(),
    }
    # vector_store dir can be created automatically
    try:
        Path(FIXED_VECTOR_STORE_DIR).mkdir(parents=True, exist_ok=True)
        info["vector_store_dir_created_or_exists"] = True
    except Exception as e:
        info["vector_store_dir_created_or_exists"] = False
        info["vector_store_dir_error"] = str(e)
    return info


# =========================
# Job model
# =========================
@dataclass
class JobRecord:
    job_id: str
    job_type: str  # build_ppt_index / downloader_cycu / rag_query
    status: str    # queued / running / succeeded / failed
    created_at: float
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    params: Dict[str, Any] = None
    log_path: str = ""
    pid: Optional[int] = None
    returncode: Optional[int] = None
    error: Optional[Dict[str, Any]] = None
    last_update: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_jobs_lock = threading.Lock()
_jobs: Dict[str, JobRecord] = {}


def _persist_jobs_state() -> None:
    with _jobs_lock:
        payload = {jid: rec.to_dict() for jid, rec in _jobs.items()}
    _safe_write_json(JOBS_STATE_PATH, payload)


def _load_jobs_state_on_boot() -> None:
    payload = _safe_read_json(JOBS_STATE_PATH, default={})
    if not isinstance(payload, dict):
        return
    with _jobs_lock:
        _jobs.clear()
        for jid, raw in payload.items():
            try:
                rec = JobRecord(
                    job_id=raw["job_id"],
                    job_type=raw["job_type"],
                    status=raw["status"],
                    created_at=raw["created_at"],
                    started_at=raw.get("started_at"),
                    finished_at=raw.get("finished_at"),
                    params=raw.get("params") or {},
                    log_path=raw.get("log_path") or "",
                    pid=raw.get("pid"),
                    returncode=raw.get("returncode"),
                    error=raw.get("error"),
                    last_update=raw.get("last_update"),
                )
                _jobs[jid] = rec
            except Exception:
                continue


def _new_job_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


# =========================
# Subprocess runner
# =========================

def _build_ppt_index_cmd(script_path: Path, extra_args: Optional[List[str]] = None) -> List[str]:
    cmd = [
        FIXED_PYTHON,
        "-u",
        str(script_path),
        "--dest_dir",
        FIXED_DOWNLOAD_DIR,
        "--out_dir",
        FIXED_VECTOR_STORE_DIR,
    ]
    if extra_args:
        cmd.extend(extra_args)
    return cmd

def _build_downloader_cmd(
    script_path: Path,
    *,
    mode: str,
    course_keyword: Optional[str],
    semester_prefix: Optional[str],
    headless: bool,
) -> List[str]:
    cmd = [
        FIXED_PYTHON,
        "-u",
        str(script_path),
        "--mode",
        mode,
        "--dest_dir",
        FIXED_DOWNLOAD_DIR,
        "--headless",
        "true" if headless else "false",
    ]

    if mode == "single" and course_keyword:
        cmd.extend(["--course_keyword", course_keyword])

    if mode == "semester" and semester_prefix:
        cmd.extend(["--semester_prefix", semester_prefix])

    return cmd

def _run_subprocess_job(job_id: str, cmd: List[str], cwd: Optional[Path] = None) -> None:
    with _jobs_lock:
        rec = _jobs.get(job_id)
        if not rec:
            return
        rec.status = "running"
        rec.started_at = _now_epoch()
        rec.last_update = rec.started_at
        log_path = Path(rec.log_path)

    _persist_jobs_state()

    log_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with log_path.open("a", encoding="utf-8", errors="replace") as lf:
            lf.write(f"{_ts()} [server] START job_id={job_id}\n")
            lf.write(f"{_ts()} [server] python={FIXED_PYTHON}\n")
            lf.write(f"{_ts()} [server] download_dir={FIXED_DOWNLOAD_DIR}\n")
            lf.write(f"{_ts()} [server] vector_store_dir={FIXED_VECTOR_STORE_DIR}\n")
            lf.write(f"{_ts()} [server] cmd={cmd}\n")
            lf.flush()
            
            env = os.environ.copy()
            env["HF_HOME"] = FIXED_HF_CACHE_DIR
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
            env["TOKENIZERS_PARALLELISM"] = "false"
            env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
            env["HF_HUB_DISABLE_TELEMETRY"] = "1"
            p = subprocess.Popen(
                cmd,
                cwd=str(cwd) if cwd else None,
                stdout=lf,
                stderr=lf,
                text=True,
                bufsize=1,
                env=env,
            )

            with _jobs_lock:
                rec = _jobs.get(job_id)
                if rec:
                    rec.pid = p.pid
                    rec.last_update = _now_epoch()
            _persist_jobs_state()

            rc = p.wait()

        with _jobs_lock:
            rec = _jobs.get(job_id)
            if rec:
                rec.returncode = rc
                rec.finished_at = _now_epoch()
                rec.last_update = rec.finished_at
                if rc == 0:
                    rec.status = "succeeded"
                else:
                    rec.status = "failed"
                    tail = _tail_lines(log_path, max_lines=80)
                    rec.error = {
                        "type": "subprocess_nonzero_exit",
                        "returncode": rc,
                        "log_tail": tail[-20:],
                    }

        _persist_jobs_state()

        with log_path.open("a", encoding="utf-8", errors="replace") as lf2:
            lf2.write(f"{_ts()} [server] END job_id={job_id} returncode={rc}\n")

    except Exception as e:
        with _jobs_lock:
            rec = _jobs.get(job_id)
            if rec:
                rec.status = "failed"
                rec.finished_at = _now_epoch()
                rec.last_update = rec.finished_at
                rec.error = {
                    "type": "server_exception",
                    "message": str(e),
                }
        _persist_jobs_state()


# =========================
# MCP server + tools
# =========================
mcp = FastMCP(APP_NAME)
_load_jobs_state_on_boot()

@mcp.tool()
def ping() -> dict:
    print("[MCP] ping tool called", file=sys.stderr, flush=True)
    return {"ok": True}


@mcp.tool()
def list_jobs(limit: int = 50) -> Dict[str, Any]:
    with _jobs_lock:
        items = list(_jobs.values())
    items.sort(key=lambda r: r.created_at, reverse=True)
    items = items[: max(1, min(int(limit), 200))]

    def _short(rec: JobRecord) -> Dict[str, Any]:
        return {
            "job_id": rec.job_id,
            "job_type": rec.job_type,
            "status": rec.status,
            "created_at": rec.created_at,
            "started_at": rec.started_at,
            "finished_at": rec.finished_at,
            "pid": rec.pid,
            "returncode": rec.returncode,
        }

    return {"code": 200, "jobs": [_short(r) for r in items]}


@mcp.tool()
def get_job_status(job_id: str, tail: int = 40) -> Dict[str, Any]:
    with _jobs_lock:
        rec = _jobs.get(job_id)
        if not rec:
            return {"code": 404, "message": f"job_id not found: {job_id}"}
        log_path = Path(rec.log_path) if rec.log_path else None

    tail_n = max(0, min(int(tail), 200))
    last_log = _tail_lines(log_path, max_lines=tail_n) if log_path else []

    return {"code": 200, "job": rec.to_dict(), "last_log": last_log}

@mcp.tool()
def build_ppt_index_with_args(extra_args: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    建立或更新課程教材的 RAG 向量索引（PDF / PPTX → 可查詢資料）。

    使用者只需要表達「要不要重建」，其餘參數全部由系統自動處理。

    【使用方式】
    - 一般建立 / 不確定 → mode="auto"
    - 明確表示「全部重建 / 重新建立 / 全部重做」→ mode="full"
    - 明確表示「更新 / 增量更新 / 只處理新增檔案」→ mode="incremental"

    【規則】
    - 只要使用者意圖是建立、更新或重建 RAG / 索引，就直接呼叫此工具
    - 不詢問額外參數
    - 不顯示內部流程或設定細節

    【回覆方式】
    工具呼叫完成後，只回覆一句：
    「已開始建立 RAG 索引，請用 get_job_status 查詢進度（帶入 job_id）。」
    """

    script_path = BASE_DIR / "build_ppt_index.py"
    if not script_path.exists():
        return {"code": 500, "message": f"missing build_ppt_index.py at: {script_path}"}

    env_check = _ensure_fixed_paths()
    if not env_check.get("python_exists", False):
        return {
            "code": 500,
            "message": f"FIXED_PYTHON not found: {FIXED_PYTHON}",
            "environment_check": env_check,
        }
    if not env_check.get("download_dir_exists", False):
        return {
            "code": 500,
            "message": f"FIXED_DOWNLOAD_DIR not found: {FIXED_DOWNLOAD_DIR}",
            "environment_check": env_check,
        }
    if not env_check.get("vector_store_dir_created_or_exists", False):
        return {
            "code": 500,
            "message": f"FIXED_VECTOR_STORE_DIR cannot be created/used: {FIXED_VECTOR_STORE_DIR}",
            "environment_check": env_check,
        }

    job_id = _new_job_id("buildidx")
    log_path = LOG_DIR / f"{job_id}.log"

    rec = JobRecord(
        job_id=job_id,
        job_type="build_ppt_index",
        status="queued",
        created_at=_now_epoch(),
        params={
            "python": FIXED_PYTHON,
            "dest_dir": FIXED_DOWNLOAD_DIR,
            "out_dir": FIXED_VECTOR_STORE_DIR,
            "extra_args": extra_args or [],
        },
        log_path=str(log_path),
    )

    with _jobs_lock:
        _jobs[job_id] = rec
    _persist_jobs_state()

    cmd = _build_ppt_index_cmd(script_path=script_path, extra_args=extra_args or [])

    t = threading.Thread(
        target=_run_subprocess_job,
        args=(job_id, cmd, BASE_DIR),
        daemon=True,
    )
    t.start()

    return {
        "code": 202,
        "job_id": job_id,
        "message": "accepted",
        "environment": {
            "python": FIXED_PYTHON,
            "download_dir": FIXED_DOWNLOAD_DIR,
            "vector_store_dir": FIXED_VECTOR_STORE_DIR,
        },
        "next": {"tool": "get_job_status", "args": {"job_id": job_id}},
    }

@mcp.tool()
def start_download_assets(
    mode: str,
    course_keyword: Optional[str] = None,
    semester_prefix: Optional[str] = None,
    headless: bool = True,
) -> Dict[str, Any]:
    """
    下載 iLearning 2.0 課程的教材檔案（PDF / PPT）。

    使用時機（當使用者說以下任一種話時，應使用此工具）：
    - 幫我下載某一門課的教材
    - 幫我下載生成式人工智慧
    - 下載 CS545T 的投影片
    - 把某一學期的課程檔案全部抓下來
    - download course materials / slides / ppt / pdf

    使用方式：
    - 若使用者提到「某一門課 / 課名 / 關鍵字」
      → mode="single"，course_keyword=課名或關鍵字
    - 若使用者提到「某學期 / 整個學期」
      → mode="semester"，semester_prefix=學期代碼（例如 1141）

    參數說明：
    - headless=true：背景執行，不顯示瀏覽器畫面
    - headless=false：顯示實際瀏覽器畫面（適合除錯）

    此工具會回傳 job_id，之後必須搭配 get_job_status 追蹤進度。
    """
    script_path = BASE_DIR / "downloader_cycu.py"
    if not script_path.exists():
        return {"code": 500, "message": f"missing downloader_cycu.py at: {script_path}"}

    if mode not in ("single", "semester"):
        return {"code": 400, "message": "mode must be 'single' or 'semester'"}

    if mode == "single" and not course_keyword:
        return {"code": 400, "message": "single mode requires course_keyword"}

    if mode == "semester" and not semester_prefix:
        return {"code": 400, "message": "semester mode requires semester_prefix"}

    job_id = _new_job_id("download")
    log_path = LOG_DIR / f"{job_id}.log"

    rec = JobRecord(
        job_id=job_id,
        job_type="downloader_cycu",
        status="queued",
        created_at=_now_epoch(),
        params={
            "mode": mode,
            "course_keyword": course_keyword,
            "semester_prefix": semester_prefix,
            "headless": headless,
            "dest_dir": FIXED_DOWNLOAD_DIR,
        },
        log_path=str(log_path),
    )

    with _jobs_lock:
        _jobs[job_id] = rec
    _persist_jobs_state()

    cmd = _build_downloader_cmd(
        script_path=script_path,
        mode=mode,
        course_keyword=course_keyword,
        semester_prefix=semester_prefix,
        headless=headless,
    )

    t = threading.Thread(
        target=_run_subprocess_job,
        args=(job_id, cmd, BASE_DIR),
        daemon=True,
    )
    t.start()

    return {
        "code": 202,
        "job_id": job_id,
        "message": "accepted",
        "next": {"tool": "get_job_status", "args": {"job_id": job_id}},
    }


@mcp.tool()
def rag_query(
    question: str,
    top_k: int = 5,
    course_name: Optional[str] = None,
    file_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    即時 RAG 查詢（讀取既有 vector_store）。

使用規則（非常重要）：

請不要在對使用者的回覆中描述你正在使用/已使用本工具、查詢向量庫、搜尋證據等過程。

請直接輸出「最終答案」。

若需要引用依據，只能引用本工具回傳的 contexts 內容；不得捏造週次、文件、頁碼。

若 contexts 不足以回答，請直接說「資料不足以回答」並說明缺少什麼關鍵資訊。

After calling the rag_query tool:
1.For each user question, you should call rag_query at most once.
2.When the tool returns:
  - First, read the context_text field. It contains nicely formatted text from the course slides/notes.
  - If needed, look into the contexts list for more details such as text, week, file_name, and page_number.
3.Then, compose a final natural-language answer to the user, based on these contents. Do not call rag_query again for the same question.
4.If you cannot find enough information in context_text and contexts, explicitly say that the course materials do not mention it, and only then optionally add general knowledge, clearly labeled as such.
    """
    script_path = BASE_DIR / "rag_query.py"
    if not script_path.exists():
        return {"code": 500, "message": f"missing rag_query.py at: {script_path}"}

    payload = {
        "question": question,
        "top_k": top_k,
        "course_name": course_name,
        "file_name": file_name,
    }

    try:
        env = os.environ.copy()
        env["RAG_VECTOR_DIR"] = FIXED_VECTOR_STORE_DIR
        env.setdefault("LMSTUDIO_EMBED_URL", "http://127.0.0.1:1234/v1/embeddings")
        env.setdefault("LMSTUDIO_EMBED_MODEL", "nomic-embed-text-v1.5")
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        p = subprocess.Popen(
            [
                FIXED_PYTHON,
                "-u",
                str(script_path),
                "--json_stdin",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )

        stdout, stderr = p.communicate(
            json.dumps(payload, ensure_ascii=False),
            timeout=300,
        )

        if p.returncode != 0:
            return {
                "code": 500,
                "message": "rag_query failed",
                "stderr": (stderr or "")[-4000:],
                "stdout": (stdout or "")[-2000:],

            }

        out_text = (stdout or "").strip()
        try:
            data = json.loads(out_text)
        except Exception as e:
            return {
                "code": 500,
                "message": "rag_query output is not valid JSON",
                "error": str(e),
                "stdout_tail": (stdout or "")[-2000:],
                "stderr_tail": (stderr or "")[-4000:],
            }
        
        inner = data.get("data", data)
        return {
            "code": data.get("code", 200),
            "data": inner,  # 內層完整結果還是保留在 data 裡
            "context_text": inner.get("context_text", ""),
            "contexts": inner.get("contexts", []),
        }

    except Exception as e:
        return {
            "code": 500,
            "message": "rag_query exception",
            "error": str(e),
        }

def eprint(*args):
    print(*args, file=sys.stderr, flush=True)

def main() -> None:
    #eprint("===== [server] bootstrap =====")
    #eprint("[server] sys.executable =", sys.executable)
    #eprint("[server] sys.version =", sys.version)
    #eprint("[server] BASE_DIR =", str(BASE_DIR))
    #eprint("[server] STATE_DIR =", str(STATE_DIR))
    #eprint("[server] LOG_DIR =", str(LOG_DIR))
    #eprint("[server] jobs_state =", str(JOBS_STATE_PATH))
    #eprint("[server] FIXED_PYTHON =", FIXED_PYTHON)
    #eprint("[server] FIXED_DOWNLOAD_DIR =", FIXED_DOWNLOAD_DIR)
    #eprint("[server] FIXED_VECTOR_STORE_DIR =", FIXED_VECTOR_STORE_DIR)
    mcp.run()



if __name__ == "__main__":
    main()
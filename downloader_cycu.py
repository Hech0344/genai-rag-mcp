# downloader_cycu.py  （refactor: functions + CLI + json_stdin）
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import threading
import pathlib
import urllib.parse as urlparse
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Any
from urllib.parse import urljoin

import requests
from dotenv import load_dotenv
from playwright.sync_api import (
    sync_playwright,
    BrowserContext,
    TimeoutError as PlaywrightTimeoutError,
)

# 黑名單：永遠不要列出
EXCLUDED_COURSES = {
    "網站操作說明(教師篇)",
    "網站操作說明(學習者篇)",
    "智財權參考資料",
}

PAT_FILE = re.compile(r"\.(pdf|pptx?|pptm)$", re.I)

# -------------------------
# Logging helpers
# -------------------------
def log(*args) -> None:
    msg = " ".join(str(a) for a in args)
    print(msg, flush=True)

def tnow() -> float:
    return time.time()

def log_step(tag: str, t0: float, **kv) -> None:
    dt = time.time() - t0
    extra = " ".join([f"{k}={v!r}" for k, v in kv.items()])
    log(f"[step] {tag} dt={dt:.3f}s {extra}".strip())

# -------------------------
# Data models
# -------------------------
@dataclass
class DownloaderConfig:
    base_url: str
    courses_page: str
    user: str
    password: str
    req_timeout_ms: int = 120000
    nav_timeout_ms: int = 60000
    headless: bool = False

@dataclass
class RunSpec:
    mode: str  # single / semester
    course_keyword: str = ""
    semester_prefix: str = ""
    dest_dir: pathlib.Path = pathlib.Path("./downloads")
    excluded_courses: Optional[set[str]] = None

# -------------------------
# Env / config
# -------------------------
def load_env(env_path: Optional[pathlib.Path] = None) -> None:
    if env_path is None:
        env_path = pathlib.Path(__file__).resolve().parent / ".env"
    log("===== [downloader] env check =====")
    log("[downloader] ENV_PATH =", env_path)
    log("[downloader] ENV_PATH exists =", env_path.exists())
    load_dotenv(dotenv_path=env_path)
    log("[downloader] LMS_USER exists =", bool(os.getenv("LMS_USER")))
    log("[downloader] LMS_PASS exists =", bool(os.getenv("LMS_PASS")))
    log("=================================")

def build_config_from_env() -> DownloaderConfig:
    base_url = os.getenv("LMS_BASE_URL", "https://ilearning.cycu.edu.tw").rstrip("/")
    user = os.getenv("LMS_USER", "")
    password = os.getenv("LMS_PASS", "")
    req_timeout_ms = int(os.getenv("REQ_TIMEOUT_MS", "120000"))
    nav_timeout_ms = int(os.getenv("NAV_TIMEOUT_MS", "60000"))
    headless = os.getenv("HEADLESS", "false").lower() == "true"

    return DownloaderConfig(
        base_url=base_url,
        courses_page=f"{base_url}/my/courses.php",
        user=user,
        password=password,
        req_timeout_ms=req_timeout_ms,
        nav_timeout_ms=nav_timeout_ms,
        headless=headless,
    )

def build_runspec_from_env() -> RunSpec:
    mode = os.getenv("MODE", "single").lower()
    course_keyword = os.getenv("COURSE_KEYWORD", "").strip()
    semester_prefix = os.getenv("SEMESTER_PREFIX", "").strip()
    dest_dir = pathlib.Path(os.getenv("DEST_DIR", "./downloads")).resolve()
    return RunSpec(
        mode=mode,
        course_keyword=course_keyword,
        semester_prefix=semester_prefix,
        dest_dir=dest_dir,
        excluded_courses=set(EXCLUDED_COURSES),
    )

def validate_spec(cfg: DownloaderConfig, spec: RunSpec) -> List[str]:
    missing: List[str] = []
    if not cfg.user:
        missing.append("LMS_USER")
    if not cfg.password:
        missing.append("LMS_PASS")

    if spec.mode not in ("single", "semester"):
        missing.append("MODE(single|semester)")

    if spec.mode == "single" and not spec.course_keyword:
        missing.append("COURSE_KEYWORD")
    if spec.mode == "semester" and not spec.semester_prefix:
        missing.append("SEMESTER_PREFIX")

    return missing

# -------------------------
# Filename helpers
# -------------------------
def ensure_dir(p: pathlib.Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def sanitize(name: str) -> str:
    name = "".join(ch for ch in name if ord(ch) >= 32)
    name = re.sub(r'[\\/:*?"<>|]+', "_", name)
    return name.strip()

def fix_mojibake(name: str) -> str:
    try:
        return name.encode("latin-1").decode("utf-8")
    except UnicodeError:
        return name

def pick_filename_from_headers(url: str, headers: Dict[str, str]) -> str:
    cd = headers.get("content-disposition") or headers.get("Content-Disposition")
    if cd:
        m = re.search(r"filename\*=(?:UTF-8\'\')?([^;]+)", cd, re.I)
        if m:
            raw = m.group(1).strip().strip('"')
            name = urlparse.unquote(raw)
            name = fix_mojibake(name)
            return sanitize(name)

        m = re.search(r'filename="?([^\";]+)"?', cd, re.I)
        if m:
            raw = m.group(1).strip()
            name = urlparse.unquote(raw)
            name = fix_mojibake(name)
            return sanitize(name)

    name = urlparse.unquote(urlparse.urlparse(url).path.split("/")[-1])
    name = fix_mojibake(name)
    return sanitize(name)

# -------------------------
# Playwright context + login
# -------------------------
def create_context(pw, headless: bool) -> BrowserContext:
    browser = pw.chromium.launch(
        headless=headless,
        args=["--disable-blink-features=AutomationControlled"],
    )
    return browser.new_context(accept_downloads=True)

def login_m365_and_enter_ilearning(ctx: BrowserContext, cfg: DownloaderConfig):
    page = ctx.new_page()
    log("開啟 iLearning 登入頁面...")
    page.goto(f"{cfg.base_url}/login/index.php?loginredirect=1", wait_until="domcontentloaded")

    clicked = False
    for sel in [
        'role=link[name=/CYCU M365 Login/i]',
        'role=button[name=/CYCU M365 Login/i]',
        "text=CYCU M365 Login",
    ]:
        try:
            page.locator(sel).first.click(timeout=3000)
            clicked = True
            break
        except Exception:
            pass
    if not clicked:
        raise RuntimeError("找不到『CYCU M365 Login』按鈕/連結，請確認頁面文案或 selector。")

    page.wait_for_url(re.compile(r"login\.microsoftonline\.com"), timeout=60000)

    log("填入帳號...")
    try:
        page.wait_for_selector('input[name="loginfmt"], input[type="email"]', state="visible", timeout=30000)
        page.fill('input[name="loginfmt"], input[type="email"]', cfg.user)
    except Exception:
        try:
            page.get_by_label(re.compile("電子郵件|Email|Skype", re.I)).fill(cfg.user)
        except Exception:
            page.get_by_role("textbox").first.fill(cfg.user)

    try:
        page.get_by_role("button", name=re.compile("下一步|Next", re.I)).click(timeout=5000)
    except Exception:
        page.click("#idSIButton9")

    try:
        page.wait_for_timeout(1000)
        btn = page.get_by_role("button", name=re.compile("使用我的密碼|Use my password", re.I))
        if btn.is_visible():
            log("偵測到『選擇登入方式』畫面，點擊『使用我的密碼』")
            btn.click()
    except Exception:
        pass

    log("填入密碼...")
    page.wait_for_selector('input[name="passwd"], input[type="password"]', state="visible", timeout=60000)
    page.fill('input[name="passwd"], input[type="password"]', cfg.password)

    try:
        page.get_by_role("button", name=re.compile("登入|Sign in", re.I)).click(timeout=5000)
    except Exception:
        page.click("#idSIButton9")

    try:
        page.wait_for_selector("#idSIButton9, #idBtn_Back", timeout=30000)
        if page.locator("#idSIButton9").is_visible():
            log("點擊『保持登入』: 是")
            page.click("#idSIButton9")
        else:
            log("點擊『保持登入』: 否")
            page.click("#idBtn_Back")
    except Exception:
        log("沒有出現『保持登入？』畫面，略過。")

    log("等待 SSO 完成跳轉回 iLearning...")
    page.wait_for_load_state("networkidle", timeout=60000)
    log("登入流程結束，目前 URL:", page.url)
    return page

# -------------------------
# Course discovery / filtering
# -------------------------
def is_valid_course_name(name: str, excluded: set[str]) -> bool:
    if name in excluded:
        return False
    if not re.search(r"\[[A-Za-z0-9]{6}\]$", name):
        return False
    return True

def parse_courses_from_my(ctx: BrowserContext, cfg: DownloaderConfig, excluded: set[str]) -> List[Tuple[str, str]]:
    page = ctx.new_page()
    page.goto(cfg.courses_page, wait_until="domcontentloaded")

    try:
        page.wait_for_selector("body#page-my-index", timeout=15000)
        log("登入檢查通過：偵測到 body#page-my-index，已進入『我的課程』頁。")
    except PlaywrightTimeoutError:
        log("登入異常：在『我的課程』頁面沒有看到 body#page-my-index。")
        log("LOGIN_ERROR")
        sys.exit(1)

    page.wait_for_timeout(5000)

    links = page.locator('a[href*="course/view.php?id="]').all()
    if not links:
        log("警告：雖然已進入『我的課程』頁，但沒有抓到任何課程連結。")

    out: List[Tuple[str, str]] = []
    seen_urls = set()

    for a in links:
        href = a.get_attribute("href") or ""
        text = (a.inner_text() or "").strip()
        if not href or not text:
            continue

        url = urljoin(cfg.courses_page, href)
        if url in seen_urls:
            continue
        if not is_valid_course_name(text, excluded):
            continue

        seen_urls.add(url)
        out.append((text, url))

    page.close()
    return out

def filter_courses_single(courses: List[Tuple[str, str]], keyword: str) -> List[Tuple[str, str]]:
    kw = keyword.lower()
    return [(t, u) for (t, u) in courses if kw in t.lower()]

def filter_courses_semester(courses: List[Tuple[str, str]], prefix: str) -> List[Tuple[str, str]]:
    pre = prefix.strip()
    if not pre:
        return []
    return [(t, u) for (t, u) in courses if pre in t]

def select_target_courses(all_courses: List[Tuple[str, str]], spec: RunSpec) -> List[Tuple[str, str]]:
    if spec.mode == "single":
        return filter_courses_single(all_courses, spec.course_keyword)
    return filter_courses_semester(all_courses, spec.semester_prefix)

# -------------------------
# Course file listing
# -------------------------
def list_course_files(ctx: BrowserContext, cfg: DownloaderConfig, course_title: str, course_url: str) -> List[Tuple[str, str]]:
    page = ctx.new_page()
    page.set_default_timeout(cfg.nav_timeout_ms)

    log(f"掃描課程：{course_title}")
    page.goto(course_url, wait_until="domcontentloaded")
    page.wait_for_load_state("networkidle")

    anchors = page.locator("a").all()
    results: List[Tuple[str, str]] = []
    seen = set()

    for a in anchors:
        href = a.get_attribute("href") or ""
        text = (a.inner_text() or "").strip()
        if not href:
            continue

        url = urljoin(course_url, href)
        if url in seen:
            continue

        is_resource_entry = "/mod/resource/view.php" in href
        is_direct_file = ("pluginfile.php" in href) or bool(PAT_FILE.search(href)) or bool(PAT_FILE.search(text))
        if is_resource_entry or is_direct_file:
            seen.add(url)
            name = text or urlparse.unquote(urlparse.urlparse(url).path.split("/")[-1])
            results.append((name, url))

    log(f"  找到檔案 {len(results)} 個")
    page.close()
    return results

# -------------------------
# Resolve + download
# -------------------------
def resolve_download_url(ctx: BrowserContext, cfg: DownloaderConfig, url: str) -> str:
    if "/mod/resource/view.php" not in url:
        return url

    t0 = tnow()
    log(f"[resolve] start url={url}")

    resp = ctx.request.get(url, timeout=cfg.req_timeout_ms)
    log_step("[resolve] request.get done", t0, ok=resp.ok, status=resp.status, final_url=resp.url)

    if not resp.ok:
        return url

    final_url = resp.url
    if "pluginfile.php" in final_url:
        log(f"[resolve] direct pluginfile final_url={final_url}")
        return final_url

    headers = {k.lower(): v for k, v in resp.headers.items()}
    ctype = (headers.get("content-type", "") or "").lower()
    clen = headers.get("content-length", "")

    log(f"[resolve] headers ctype={ctype!r} content-length={clen!r}")

    if ("application/pdf" in ctype) or ("powerpoint" in ctype) or ("presentation" in ctype):
        log(f"[resolve] treat as file by ctype, final_url={final_url}")
        return final_url

    t1 = tnow()
    try:
        html = resp.text()
        log_step("[resolve] resp.text done", t1, html_len=len(html))
    except Exception as e:
        log(f"[resolve] resp.text failed err={repr(e)} final_url={final_url}")
        return final_url

    m = re.search(r'href="([^"]*pluginfile\.php[^"]*)"', html, re.I)
    if m:
        resolved = urljoin(final_url, m.group(1))
        log(f"[resolve] found pluginfile href -> {resolved}")
        return resolved

    m = re.search(r'href="([^"]*\.(?:pdf|ppt|pptx|pptm)(?:\?[^"]*)?)"', html, re.I)
    if m:
        resolved = urljoin(final_url, m.group(1))
        log(f"[resolve] found file href -> {resolved}")
        return resolved

    log(f"[resolve] fallback final_url={final_url}")
    return final_url

def _copy_playwright_cookies_to_requests_session(ctx: BrowserContext) -> requests.Session:
    sess = requests.Session()
    for c in ctx.cookies():
        sess.cookies.set(
            c["name"],
            c["value"],
            domain=c.get("domain"),
            path=c.get("path", "/"),
        )
    return sess

def download_file_via_requests(
    ctx: BrowserContext,
    cfg: DownloaderConfig,
    url: str,
    dest_dir: pathlib.Path,
    display_name: Optional[str] = None,
) -> str:
    ensure_dir(dest_dir)

    t0 = tnow()
    log(f"[dl] start name={display_name!r} url={url}")

    log("[dl] before resolve_download_url")
    url2 = resolve_download_url(ctx, cfg, url)
    log(f"[dl] after resolve_download_url url2={url2}")

    sess = _copy_playwright_cookies_to_requests_session(ctx)

    connect_timeout = 30
    read_timeout = 120

    log(f"[dl] before requests.get url2={url2} timeout=({connect_timeout},{read_timeout})")
    t_req = tnow()
    r = sess.get(url2, stream=True, timeout=(connect_timeout, read_timeout))
    log_step("[dl] after requests.get", t_req, status=r.status_code, final_url=r.url)

    r.raise_for_status()

    headers = {k.lower(): v for k, v in r.headers.items()}
    ctype = (headers.get("content-type", "") or "").lower()
    clen = headers.get("content-length", "")

    log(f"[dl] headers ctype={ctype!r} content-length={clen!r}")

    ext = ""
    url_path = urlparse.urlparse(r.url).path
    url_ext = os.path.splitext(url_path)[1].lower()
    if url_ext in (".pdf", ".ppt", ".pptx", ".pptm"):
        ext = url_ext
    if not ext:
        if "pdf" in ctype:
            ext = ".pdf"
        elif "powerpoint" in ctype or "presentation" in ctype:
            ext = ".pptx"

    if display_name:
        base = display_name
    else:
        base = pick_filename_from_headers(url2, headers)

    base = fix_mojibake(base)
    base = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", base).strip()

    filename = base
    if ext and not filename.lower().endswith(ext):
        filename = filename + ext

    path = dest_dir / filename

    t_write = tnow()
    log(f"[dl] writing file ... path={path}")

    total = 0
    first = True
    try:
        with open(path, "wb") as f:
            log("[dl] iter_content start chunk_size=1048576")
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                if first:
                    log("[dl] first chunk received")
                    first = False
                f.write(chunk)
                total += len(chunk)
            log(f"[dl] iter_content finished total_bytes={total}")
    finally:
        try:
            r.close()
        except Exception:
            pass

    log_step("[dl] write file done", t_write, path=str(path), bytes=total)
    log_step("[dl] total", t0, saved=str(path))
    return str(path)

# -------------------------
# High-level pipeline
# -------------------------
def download_course_assets(
    ctx: BrowserContext,
    cfg: DownloaderConfig,
    course_title: str,
    files: List[Tuple[str, str]],
    base_dir: pathlib.Path,
) -> Dict[str, Any]:
    import traceback

    target_dir = base_dir / sanitize(course_title)
    saved: List[str] = []
    failed: List[Tuple[str, str, str]] = []

    for name, url in files:
        log(f"  下載：{name}")
        log(f"    url: {url}")
        try:
            log(f"    [caller] calling download_file_via_requests name={name!r}")
            path = download_file_via_requests(ctx, cfg, url, target_dir, display_name=name)
            log(f"  ✔ saved: {path}")
            saved.append(path)
        except Exception as e:
            log(f"  ✘ 下載失敗：{name}")
            log(f"    err: {repr(e)}")
            log("    traceback:")
            log(traceback.format_exc())
            failed.append((name, url, repr(e)))
            continue

    log(f"  本課程完成：成功 {len(saved)}/{len(files)}，失敗 {len(failed)}/{len(files)}")
    if failed:
        log("  失敗清單：")
        for name, url, err in failed:
            log(f"    - {name} | {url} | {err}")

    return {"course": course_title, "saved": saved, "failed": failed}

def run_download(cfg: DownloaderConfig, spec: RunSpec) -> Dict[str, Any]:
    ensure_dir(spec.dest_dir)

    with sync_playwright() as pw:
        ctx = create_context(pw, headless=cfg.headless)

        log("開始自動登入 M365 / iLearning（每次都會重新登入）...")
        login_m365_and_enter_ilearning(ctx, cfg)

        all_courses = parse_courses_from_my(ctx, cfg, excluded=spec.excluded_courses or set())

        log("--------------------------------------------------")
        log("在『我的課程』頁面找到以下課程：")
        for idx, (name, _url) in enumerate(all_courses, start=1):
            log(f" {idx}. {name}")
        log("--------------------------------------------------")
        log(f"在『我的課程』頁面找到 {len(all_courses)} 門課。")

        targets = select_target_courses(all_courses, spec)
        if not targets:
            msg = "找不到符合條件的課程。"
            if spec.mode == "single":
                msg = f"找不到名稱包含「{spec.course_keyword}」的課程。"
            else:
                msg = f"找不到學期前綴包含「{spec.semester_prefix}」的課程。"
            log(msg)
            ctx.close()
            return {"ok": False, "message": msg, "targets": [], "results": []}

        log("將處理下列課程：")
        for t, _ in targets:
            log(" -", t)

        results: List[Dict[str, Any]] = []
        total_saved = 0
        total_failed = 0

        for course_title, course_url in targets:
            files = list_course_files(ctx, cfg, course_title, course_url)
            r = download_course_assets(ctx, cfg, course_title, files, spec.dest_dir)
            results.append(r)
            total_saved += len(r["saved"])
            total_failed += len(r["failed"])

        log(f"全部完成，共下載 成功={total_saved} 失敗={total_failed}")
        ctx.close()

        return {
            "ok": True,
            "mode": spec.mode,
            "course_keyword": spec.course_keyword,
            "semester_prefix": spec.semester_prefix,
            "dest_dir": str(spec.dest_dir),
            "total_saved": total_saved,
            "total_failed": total_failed,
            "results": results,
        }

# -------------------------
# Entrypoints (CLI / json_stdin)
# -------------------------
def _parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["single", "semester"], default=None)
    p.add_argument("--course_keyword", default=None)
    p.add_argument("--semester_prefix", default=None)
    p.add_argument("--dest_dir", default=None)
    p.add_argument("--headless", choices=["true", "false"], default=None)
    p.add_argument("--env_path", default=None)
    p.add_argument("--json_stdin", action="store_true")
    return p.parse_args(argv)

def _runspec_from_args_and_env(args: argparse.Namespace) -> RunSpec:
    spec = build_runspec_from_env()

    if args.mode is not None:
        spec.mode = args.mode
    if args.course_keyword is not None:
        spec.course_keyword = args.course_keyword
    if args.semester_prefix is not None:
        spec.semester_prefix = args.semester_prefix
    if args.dest_dir is not None:
        spec.dest_dir = pathlib.Path(args.dest_dir).resolve()

    spec.excluded_courses = set(EXCLUDED_COURSES)
    return spec

def _config_from_args_and_env(args: argparse.Namespace) -> DownloaderConfig:
    cfg = build_config_from_env()
    if args.headless is not None:
        cfg.headless = (args.headless.lower() == "true")
    return cfg

def _read_json_stdin() -> Dict[str, Any]:
    raw = sys.stdin.read()
    if not raw.strip():
        return {}
    return json.loads(raw)

def main(argv: Optional[List[str]] = None) -> None:
    args = _parse_args(argv or sys.argv[1:])

    env_path = pathlib.Path(args.env_path).resolve() if args.env_path else None
    load_env(env_path=env_path)

    if args.json_stdin:
        payload = _read_json_stdin()

        # payload overrides
        # expected keys:
        # mode, course_keyword, semester_prefix, dest_dir, headless
        spec = build_runspec_from_env()
        cfg = build_config_from_env()

        if "mode" in payload and payload["mode"]:
            spec.mode = str(payload["mode"]).lower()
        if "course_keyword" in payload and payload["course_keyword"] is not None:
            spec.course_keyword = str(payload["course_keyword"])
        if "semester_prefix" in payload and payload["semester_prefix"] is not None:
            spec.semester_prefix = str(payload["semester_prefix"])
        if "dest_dir" in payload and payload["dest_dir"]:
            spec.dest_dir = pathlib.Path(str(payload["dest_dir"])).resolve()
        if "headless" in payload and payload["headless"] is not None:
            cfg.headless = bool(payload["headless"])

        spec.excluded_courses = set(EXCLUDED_COURSES)

    else:
        spec = _runspec_from_args_and_env(args)
        cfg = _config_from_args_and_env(args)

    log("[downloader] MODE =", spec.mode)
    log("[downloader] COURSE_KEYWORD =", spec.course_keyword)
    log("[downloader] SEMESTER_PREFIX =", spec.semester_prefix)
    log("[downloader] DEST_DIR =", spec.dest_dir)
    log("[downloader] HEADLESS =", cfg.headless)
    log("[downloader] REQ_TIMEOUT_MS =", cfg.req_timeout_ms)
    log("[downloader] NAV_TIMEOUT_MS =", cfg.nav_timeout_ms)

    missing = validate_spec(cfg, spec)
    if missing:
        msg = "缺少必要設定：" + ", ".join(missing)
        log(msg)
        out = {"ok": False, "message": msg, "missing": missing}
        if args.json_stdin:
            print(json.dumps(out, ensure_ascii=False))
        return

    result = run_download(cfg, spec)
    if args.json_stdin:
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""fetch_acm_pdf.py

用「真实浏览器会话」下载 ACM Digital Library 的 PDF，
可穿过 Cloudflare 的 "Just a moment..." 人机校验（仅用于你本身有权访问的内容）。

用法:
  python fetch_acm_pdf.py 10.1145/3799902.3811105
  python fetch_acm_pdf.py https://dl.acm.org/doi/epdf/10.1145/3799902.3811105 -o D:\papers
  python fetch_acm_pdf.py 10.1145/a 10.1145/b 10.1145/c -o ./papers
"""
from __future__ import annotations

import argparse
import base64
import re
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

CF_HINTS = ("just a moment", "checking your browser", "attention required", "cf-chl", "verify you are human")


def to_pdf_url(u: str) -> str:
    u = u.strip().split("#")[0]
    if re.fullmatch(r"10\.\d{4,9}/.+", u):
        u = "https://dl.acm.org/doi/" + u
    if "/doi/epdf/" in u:
        return u.replace("/doi/epdf/", "/doi/pdf/")
    if "/doi/pdf/" in u:
        return u
    if re.search(r"/doi/10\.\d{4,9}/.+", u):
        return u.replace("/doi/", "/doi/pdf/", 1)
    return u


def landing_of(pdf_url: str) -> str:
    return pdf_url.replace("/doi/pdf/", "/doi/", 1)


def doi_of(pdf_url: str) -> str:
    m = re.search(r"/doi/(?:pdf/|epdf/)?(10\.\d{4,9}/.+)$", pdf_url)
    return m.group(1) if m else ""


def safe(name: str, limit: int = 110) -> str:
    name = re.sub(r'[\\/:*?"<>|\r\n\t]', " ", name.replace(".pdf", ""))
    name = re.sub(r"\s+", " ", name).strip(" .")
    return name[:limit] or "acm_paper"


def launch(p, profile: Path, headless: bool):
    last = None
    for kw in ({"channel": "chrome"}, {"channel": "msedge"}, {}):
        try:
            return p.chromium.launch_persistent_context(
                user_data_dir=str(profile),
                headless=headless,
                accept_downloads=True,
                viewport={"width": 1440, "height": 900},
                args=["--disable-blink-features=AutomationControlled"],
                **kw,
            )
        except Exception as e:
            last = e
    raise RuntimeError(f"no usable browser: {last}")


def wait_challenge(page, seconds: float) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        try:
            title = page.title()
        except Exception:
            title = ""
        if not any(h in title.lower() for h in CF_HINTS):
            return True
        time.sleep(1.5)
    return False


def meta_title(page) -> str:
    try:
        t = page.evaluate(
            "() => { const m = document.querySelector('meta[name=\"dc.Title\"],"
            "meta[name=\"citation_title\"]'); return m ? m.content : ''; }"
        )
        if t and t.strip():
            return t.strip()
    except Exception:
        pass
    try:
        return page.title().split("|")[0].strip()
    except Exception:
        return ""


def fetch_via_page(page, pdf_url: str, landing: str) -> bytes | None:
    """在同一浏览器会话内用 fetch 取 PDF，指纹与 Cookie 完全一致。"""
    if page.url.split("#")[0] != landing:
        page.goto(landing, wait_until="domcontentloaded", timeout=90000)
        wait_challenge(page, 30)
    path = "/" + "/".join(pdf_url.split("/")[3:])
    try:
        b64 = page.evaluate(
            """async (p) => {
                const r = await fetch(p, {credentials: 'include', cache: 'no-store'});
                if (!r.ok) return 'STATUS:' + r.status;
                const buf = await r.arrayBuffer();
                const bytes = new Uint8Array(buf);
                let s = '';
                const CH = 0x8000;
                for (let i = 0; i < bytes.length; i += CH) {
                    s += String.fromCharCode.apply(null, bytes.subarray(i, i + CH));
                }
                return btoa(s);
            }""",
            path,
        )
    except Exception as e:
        print(f"  fetch error: {e}", flush=True)
        return None
    if not b64 or b64.startswith("STATUS:"):
        print(f"  fetch returned {b64 or 'empty'}", flush=True)
        return None
    return base64.b64decode(b64)


def fetch_via_download(ctx, page, pdf_url: str, landing: str) -> bytes | None:
    try:
        with page.expect_download(timeout=120000) as info:
            page.goto(pdf_url)
        d = info.value
        tmp = Path(d.path())
        data = tmp.read_bytes() if tmp.exists() else b""
        try:
            d.save_as(str(Path.cwd() / (d.suggested_filename or "acm_download.pdf")))
        except Exception:
            pass
        return data if data[:5] == b"%PDF-" else None
    except Exception as e:
        print(f"  download fallback error: {e}", flush=True)
        return None


def fetch_via_api(ctx, pdf_url: str, landing: str) -> bytes | None:
    ua = ctx.pages[0].evaluate("() => navigator.userAgent") if ctx.pages else None
    headers = {"Referer": landing, "Accept": "application/pdf,*/*"}
    if ua:
        headers["User-Agent"] = ua
    try:
        r = ctx.request.get(pdf_url, timeout=240000, headers=headers)
        body = r.body()
        if r.status == 200 and body[:5] == b"%PDF-":
            return body
        print(f"  api returned HTTP {r.status}", flush=True)
    except Exception as e:
        print(f"  api error: {e}", flush=True)
    return None


def save(outdir: Path, stem: str, data: bytes) -> Path:
    out = outdir / f"{stem}.pdf"
    n = 2
    while out.exists() and out.stat().st_size != len(data):
        out = outdir / f"{stem} ({n}).pdf"
        n += 1
    out.write_bytes(data)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="下载 ACM DL PDF")
    ap.add_argument("urls", nargs="+", help="DOI 或 ACM DL 链接")
    ap.add_argument("-o", "--outdir", default=".", help="保存目录")
    ap.add_argument(
        "--profile",
        default=str(Path.home() / ".acm_pdf_profile"),
        help="持久化浏览器配置目录，可复用 cf_clearance",
    )
    ap.add_argument("--headless", action="store_true", help="无头模式（Cloudflare 通常无法通过）")
    ap.add_argument("--challenge-wait", type=float, default=60, help="等待人机校验的最长秒数")
    a = ap.parse_args()

    outdir = Path(a.outdir).expanduser()
    outdir.mkdir(parents=True, exist_ok=True)
    urls = [to_pdf_url(x) for x in a.urls]

    ok = fail = 0
    with sync_playwright() as p:
        ctx = launch(p, Path(a.profile).expanduser(), a.headless)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        try:
            for i, pdf_url in enumerate(urls, 1):
                print(f"[{i}/{len(urls)}] {pdf_url}", flush=True)
                landing = landing_of(pdf_url)
                doi = doi_of(pdf_url)
                try:
                    page.goto(landing, wait_until="domcontentloaded", timeout=90000)
                    passed = wait_challenge(page, a.challenge_wait)
                    if not passed:
                        print("  人机校验未通过，请在弹出的浏览器里手动点击验证后重试", flush=True)
                    title = meta_title(page)
                    stem = safe(title) if title else safe(doi.replace("/", "_"))
                    data = (
                        fetch_via_page(page, pdf_url, landing)
                        or fetch_via_download(ctx, page, pdf_url, landing)
                        or fetch_via_api(ctx, pdf_url, landing)
                    )
                    if not data:
                        raise RuntimeError("三种方式均未取到 PDF")
                    out = save(outdir, stem, data)
                    print(f"  -> OK {len(data) / 1048576:.1f} MB  {out}", flush=True)
                    ok += 1
                except Exception as e:
                    print(f"  -> FAIL {e}", flush=True)
                    fail += 1
        finally:
            ctx.close()

    print(f"完成: {ok} 成功, {fail} 失败", flush=True)
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
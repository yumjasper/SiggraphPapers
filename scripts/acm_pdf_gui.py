#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""acm_pdf_gui.py

ACM DL PDF 下载器的图形界面。
底层复用同目录下已验证可用的 fetch_acm_pdf.py：
  1) 启动本机 Chrome 真实会话，过 Cloudflare 人机校验
  2) 在页面内用 fetch 取 PDF 二进制
  3) 失败时依次回退到浏览器原生下载 / ctx.request

运行:
  python acm_pdf_gui.py
  python acm_pdf_gui.py --selftest 10.1145/3799902.3811105   # 自检，不弹窗
"""
from __future__ import annotations

import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = ROOT / "downloads"
CLI = HERE / "fetch_acm_pdf.py"
PROFILE = Path.home() / ".acm_pdf_profile"

# 只取 DOI 主体，避免 URL 各种形态（/doi/、/doi/abs/、/doi/epdf/、/doi/pdf/）
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"'<>，。；、）】]+", re.I)
TRAILING = ".,;:)]}>\"'"


def clean_doi(raw: str) -> str:
    d = raw.strip()
    while d and d[-1] in TRAILING:
        d = d[:-1]
    return d


def extract_targets(text: str) -> tuple[list[str], list[str]]:
    """从任意文本中抽取 DOI；抽不到的行按原始链接处理。"""
    dois: list[str] = []
    others: list[str] = []
    seen: set[str] = set()

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        hits = [clean_doi(m.group(0)) for m in DOI_RE.finditer(line)]
        hits = [h for h in hits if h]
        if hits:
            for h in hits:
                if h.lower() not in seen:
                    seen.add(h.lower())
                    dois.append(h)
        elif re.match(r"https?://", line, re.I):
            if line.lower() not in seen:
                seen.add(line.lower())
                others.append(line)
    return dois, others


def run_cli_cmd(targets: list[str], outdir: Path, show_browser: bool, wait: int) -> list[str]:
    cmd = [sys.executable, str(CLI), *targets, "-o", str(outdir)]
    if not show_browser:
        cmd.append("--headless")
    cmd += ["--challenge-wait", str(wait)]
    return cmd


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("ACM DL PDF 下载器")
        self.root.geometry("880x640")
        self.root.minsize(740, 540)

        self.q: queue.Queue = queue.Queue()
        self.proc: subprocess.Popen | None = None
        self.saved: list[Path] = []
        self.total = 0
        self.done_code: int | None = None
        self.on_done_hook = None

        self._style()
        self._build()
        self._poll()

    # ---------- UI ----------
    def _style(self) -> None:
        st = ttk.Style()
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        base = ("Microsoft YaHei UI", 9)
        st.configure(".", font=base)
        st.configure("H1.TLabel", font=("Microsoft YaHei UI", 14, "bold"))
        st.configure("Hint.TLabel", foreground="#666666", font=("Microsoft YaHei UI", 8))
        st.configure("Go.TButton", font=("Microsoft YaHei UI", 10, "bold"))
        st.configure("TLabelframe.Label", font=("Microsoft YaHei UI", 9, "bold"))

    def _build(self) -> None:
        root = self.root
        root.columnconfigure(0, weight=1)
        root.rowconfigure(3, weight=1)

        head = ttk.Frame(root, padding=(14, 12, 14, 4))
        head.grid(row=0, column=0, sticky="ew")
        head.columnconfigure(0, weight=1)
        ttk.Label(head, text="ACM DL PDF 下载器", style="H1.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(
            head,
            text="粘贴论文链接、DOI 或整段网页文字均可识别。若弹出人机校验，请在浏览器窗口内点击确认。",
            style="Hint.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(2, 0))

        box = ttk.LabelFrame(root, text="论文链接", padding=8)
        box.grid(row=1, column=0, sticky="ew", padx=14, pady=(6, 4))
        box.columnconfigure(0, weight=1)
        self.urls = tk.Text(box, height=6, wrap="word", undo=True, font=("Consolas", 9))
        self.urls.grid(row=0, column=0, sticky="ew")
        sb = ttk.Scrollbar(box, command=self.urls.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.urls.configure(yscrollcommand=sb.set)
        self.urls.bind("<<Modified>>", self._on_modified)
        self.count_var = tk.StringVar(value="识别到 0 篇")
        ttk.Label(box, textvariable=self.count_var, style="Hint.TLabel").grid(
            row=1, column=0, sticky="w", pady=(4, 0)
        )

        opt = ttk.LabelFrame(root, text="下载选项", padding=8)
        opt.grid(row=2, column=0, sticky="nsew", padx=14, pady=4)
        opt.columnconfigure(1, weight=1)

        ttk.Label(opt, text="保存到").grid(row=0, column=0, sticky="w", padx=(0, 6))
        self.outdir = tk.StringVar(value=str(OUTPUT))
        ttk.Entry(opt, textvariable=self.outdir).grid(row=0, column=1, sticky="ew")
        ttk.Button(opt, text="浏览…", width=8, command=self._pick_dir).grid(row=0, column=2, padx=(6, 0))

        self.show_browser = tk.BooleanVar(value=True)
        self.open_after = tk.BooleanVar(value=True)
        self.keep_profile = tk.BooleanVar(value=True)
        row = ttk.Frame(opt)
        row.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        ttk.Checkbutton(row, text="显示浏览器窗口", variable=self.show_browser).pack(side="left")
        ttk.Checkbutton(row, text="完成后打开文件夹", variable=self.open_after).pack(side="left", padx=(14, 0))
        ttk.Checkbutton(row, text="复用校验会话", variable=self.keep_profile).pack(side="left", padx=(14, 0))

        ttk.Label(opt, text="校验等待(秒)").grid(row=2, column=0, sticky="w", pady=(8, 0))
        self.wait = tk.IntVar(value=60)
        ttk.Spinbox(opt, from_=20, to=300, increment=10, textvariable=self.wait, width=8).grid(
            row=2, column=1, sticky="w", pady=(8, 0)
        )

        act = ttk.Frame(opt)
        act.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(12, 0))
        self.go = ttk.Button(act, text="开始下载", style="Go.TButton", width=14, command=self.start)
        self.go.pack(side="left")
        self.stop = ttk.Button(act, text="停止", width=10, command=self.stop, state="disabled")
        self.stop.pack(side="left", padx=(8, 0))
        ttk.Button(act, text="打开文件夹", width=12, command=self._open_dir).pack(side="left", padx=(8, 0))
        ttk.Button(act, text="清除会话", width=12, command=self._clear_profile).pack(side="right")

        logbox = ttk.LabelFrame(root, text="日志", padding=6)
        logbox.grid(row=3, column=0, sticky="nsew", padx=14, pady=(4, 6))
        logbox.columnconfigure(0, weight=1)
        logbox.rowconfigure(0, weight=1)

        self.log = tk.Text(logbox, wrap="word", state="disabled", font=("Consolas", 9), background="#fbfbfb")
        self.log.grid(row=0, column=0, sticky="nsew")
        lsb = ttk.Scrollbar(logbox, command=self.log.yview)
        lsb.grid(row=0, column=1, sticky="ns")
        self.log.configure(yscrollcommand=lsb.set)
        self.log.tag_configure("ok", foreground="#1a7f37")
        self.log.tag_configure("fail", foreground="#c62828")
        self.log.tag_configure("warn", foreground="#b26a00")
        self.log.tag_configure("info", foreground="#3a3a3a")

        bar = ttk.Frame(root, padding=(14, 0, 14, 10))
        bar.grid(row=4, column=0, sticky="ew")
        bar.columnconfigure(0, weight=1)
        self.status = tk.StringVar(value="就绪")
        ttk.Label(bar, textvariable=self.status, style="Hint.TLabel").grid(row=0, column=0, sticky="w")
        self.bar = ttk.Progressbar(bar, mode="determinate", length=200)
        self.bar.grid(row=0, column=1, sticky="e")

    # ---------- 状态 ----------
    def _on_modified(self, _evt=None) -> None:
        if not self.urls.edit_modified():
            return
        self.urls.edit_modified(False)
        dois, others = extract_targets(self.urls.get("1.0", "end"))
        n = len(dois) + len(others)
        txt = f"识别到 {n} 篇"
        if dois:
            txt += f"（DOI {len(dois)}）"
        if others:
            txt += f"（其他链接 {len(others)}）"
        self.count_var.set(txt)

    def _append(self, text: str, tag: str = "info") -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n", tag)
        lines = int(self.log.index("end-1c").split(".")[0])
        if lines > 4000:
            self.log.delete("1.0", f"{lines - 3000}.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _pick_dir(self) -> None:
        d = filedialog.askdirectory(initialdir=self.outdir.get() or str(OUTPUT))
        if d:
            self.outdir.set(d)

    def _open_dir(self) -> None:
        d = Path(self.outdir.get() or str(OUTPUT))
        if not d.exists():
            messagebox.showwarning("提示", f"目录不存在：\n{d}")
            return
        os.startfile(str(d))  # type: ignore[attr-defined]

    def _clear_profile(self) -> None:
        if not PROFILE.exists():
            messagebox.showinfo("提示", "当前没有可清除的会话目录。")
            return
        ok = messagebox.askyesno(
            "确认",
            f"将删除浏览器会话目录：\n{PROFILE}\n\n仅影响本工具的校验 Cookie，不影响浏览器书签与密码。",
        )
        if not ok:
            return
        shutil.rmtree(PROFILE, ignore_errors=True)
        self._append("[clean] 会话目录已清除，下次下载会重新过校验。", "warn")

    # ---------- 下载 ----------
    def start(self) -> None:
        if self.proc and self.proc.poll() is None:
            return
        dois, others = extract_targets(self.urls.get("1.0", "end"))
        targets = dois + others
        if not targets:
            messagebox.showwarning("缺少输入", "请先粘贴论文链接或 DOI。")
            return
        outdir = Path(self.outdir.get().strip() or str(OUTPUT))
        try:
            outdir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            messagebox.showerror("目录不可用", f"{outdir}\n{e}")
            return
        if not CLI.exists():
            messagebox.showerror("缺少脚本", f"未找到 {CLI}\n请把它与本程序放在同一目录。")
            return

        if not self.keep_profile.get() and PROFILE.exists():
            shutil.rmtree(PROFILE, ignore_errors=True)

        self.saved = []
        self.total = len(targets)
        self.done_code = None
        self.bar.configure(maximum=self.total, value=0)
        self.status.set(f"开始下载，共 {self.total} 篇…")
        self._append(f"[start] 共 {self.total} 篇 -> {outdir}", "info")

        cmd = run_cli_cmd(targets, outdir, self.show_browser.get(), int(self.wait.get()))
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(outdir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=flags,
            )
        except Exception as e:
            messagebox.showerror("启动失败", str(e))
            return

        self.go.configure(state="disabled")
        self.stop.configure(state="normal")
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self) -> None:
        assert self.proc and self.proc.stdout
        for line in self.proc.stdout:
            self.q.put(("log", line.rstrip()))
        self.proc.wait()
        self.q.put(("done", self.proc.returncode))

    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "log":
                    self._on_line(str(payload))
                else:
                    self._on_done(int(payload))
        except queue.Empty:
            pass
        self.root.after(80, self._poll)

    def _on_line(self, line: str) -> None:
        s = line.strip()
        if not s:
            return
        tag = "info"
        if s.startswith("-> OK") or s.startswith("[ok]"):
            tag = "ok"
            m = re.search(r"(\S.*\.pdf)\s*$", s)
            if m:
                self.saved.append(Path(m.group(1)))
        elif "FAIL" in s:
            tag = "fail"
        elif "校验" in s or "wait" in s.lower():
            tag = "warn"
        m = re.match(r"\[(\d+)/(\d+)\]", s)
        if m:
            self.bar.configure(value=int(m.group(1)) - 1)
            self.status.set(f"正在处理第 {m.group(1)} / {m.group(2)} 篇…")
        self._append(line, tag)

    def _on_done(self, code: int) -> None:
        self.done_code = code
        self.go.configure(state="normal")
        self.stop.configure(state="disabled")
        mx = int(float(self.bar.cget("maximum")))
        if code == 0:
            self.bar.configure(value=mx)
        ok = len(self.saved)
        self._append(f"[end] 进程结束，成功 {ok} / {self.total}", "ok" if code == 0 else "fail")
        self.status.set(f"完成：成功 {ok} / {self.total}")
        if self.open_after.get() and ok:
            try:
                os.startfile(str(Path(self.outdir.get())))  # type: ignore[attr-defined]
            except Exception:
                pass
        if self.on_done_hook:
            self.on_done_hook(code, self.saved)

    def stop(self) -> None:
        p = self.proc
        if not p or p.poll() is not None:
            return
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(p.pid), "/T", "/F"],
                    capture_output=True,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            else:
                p.terminate()
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
        self._append("[stop] 已请求终止。", "warn")
        self.status.set("已停止")

    def run_until_done(self, timeout: float = 300.0) -> int:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            self.root.update()
            while not self.q.empty():
                kind, payload = self.q.get()
                if kind == "log":
                    self._on_line(str(payload))
                else:
                    self._on_done(int(payload))
            if self.done_code is not None:
                return self.done_code
            time.sleep(0.05)
        return -1


def main() -> int:
    root = tk.Tk()
    app = App(root)

    if "--selftest" in sys.argv:
        i = sys.argv.index("--selftest")
        url = sys.argv[i + 1] if len(sys.argv) > i + 1 else "10.1145/3799902.3811105"
        tmp = ROOT / "_tmp_gui_selftest"
        root.withdraw()
        app.urls.insert("1.0", url)
        app.outdir.set(str(tmp))
        app.show_browser.set(True)
        app.open_after.set(False)
        app.start()
        code = app.run_until_done(timeout=420)
        files = sorted(tmp.glob("*.pdf"))
        detail = [(f.name, f.stat().st_size) for f in files]
        print("exit_code:", code)
        print("files:", detail)
        ok = code == 0 and any(s > 200_000 for _, s in detail)
        print("selftest:", "PASS" if ok else "FAIL")
        root.destroy()
        return 0 if ok else 1

    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())

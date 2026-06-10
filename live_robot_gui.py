# -*- coding: utf-8 -*-
"""
Bilibili 直播间 AI 聊天机器人 - 可视化配置界面

依赖安装（在 Agent3.8 环境）：
    pip install requests pillow qrcode

运行：
    python live_robot_gui.py
"""

import json
import os
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Optional

import requests

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_robot_config.json")

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)

DEFAULTS = {
    "deepseek_api_key": "",
    "deepseek_base_url": "https://api.deepseek.com",
    "deepseek_model": "deepseek-v4-pro",
    "deepseek_thinking_enabled": True,
    "deepseek_reasoning_effort": "high",
    "deepseek_timeout_sec": 60,
    "deepseek_max_tokens": 512,
    "room_id": 1771622522,
    "cookie_raw": "",
    "bili_jct": "",
    "trigger_new_danmaku_count": 10,
    "use_latest_n_danmaku": 10,
    "send_min_gap_sec": 60,
    "send_jitter_sec": 10,
    "max_backoff_sec": 600,
    "memory_limit": 20,
    "enable_persistent_chat_memory": True,
    "chat_memory_dir": "pipi_live_chat_memories",
    "max_chat_memory_lines_for_prompt": 120,
    "max_chat_memory_chars_for_prompt": 9000,
    "min_reply_chars": 10,
    "max_reply_chars": 40,
    "bot_name": "皮皮酱1丶",
    "bot_mention_names": "皮皮酱1丶,皮皮酱",
    "ignored_keywords": "钓鱼,抽卡,打劫",
    "ignore_self_danmaku": True,
}

# ---------------------------------------------------------------------------
# 配色方案
# ---------------------------------------------------------------------------
C = {
    "bg":           "#0B1020",
    "sidebar":      "#11182B",
    "sidebar_hover":"#1B2540",
    "sidebar_active":"#FF6FB5",
    "card_bg":      "#151C33",
    "card_shadow":  "#2B3B5E",
    "card_border":  "#314362",
    "text":         "#F4F7FF",
    "text_secondary":"#B9C3D9",
    "text_muted":   "#77819A",
    "text_white":   "#F4F7FF",
    "primary":      "#7C5CFF",
    "primary_hover":"#43D9FF",
    "success":      "#58E6B9",
    "success_bg":   "#12372F",
    "success_text": "#9AF3D8",
    "danger":       "#FF6D7A",
    "danger_hover": "#FF9A76",
    "warning_bg":   "#3C3016",
    "warning_text": "#FFD166",
    "accent":       "#222C4A",
    "accent_text":  "#A2F1FF",
    "input_bg":     "#080C18",
    "input_border": "#30405F",
    "input_focus":  "#43D9FF",
    "toggle_off":   "#3C4662",
    "disabled_bg":  "#273047",
    "log_bg":       "#080C18",
    "log_fg":       "#EAF2FF",
}

FONT_TITLE      = ("Microsoft YaHei UI", 18, "bold")
FONT_SUBTITLE   = ("Microsoft YaHei UI", 11)
FONT_HEADER     = ("Microsoft YaHei UI", 12, "bold")
FONT_BODY       = ("Microsoft YaHei UI", 10)
FONT_SMALL      = ("Microsoft YaHei UI", 9)
FONT_TINY       = ("Microsoft YaHei UI", 8)
FONT_MONO       = ("Consolas", 9)
FONT_SIDEBAR    = ("Microsoft YaHei UI", 10)
FONT_SIDEBAR_ACTIVE = ("Microsoft YaHei UI", 10, "bold")


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def parse_cookie_to_dict(cookie_raw: str) -> dict:
    out = {}
    for part in cookie_raw.split(";"):
        part = part.strip()
        if not part or "=" not in part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def extract_bili_jct(cookie_raw: str) -> str:
    return parse_cookie_to_dict(cookie_raw).get("bili_jct", "").strip()


# ---------------------------------------------------------------------------
# QR 登录线程
# ---------------------------------------------------------------------------
class BiliQRLoginThread(threading.Thread):
    def __init__(self, session, qrcode_key, callback_success, callback_fail):
        super().__init__(daemon=True)
        self.session = session
        self.qrcode_key = qrcode_key
        self.callback_success = callback_success
        self.callback_fail = callback_fail
        self._stopped = threading.Event()

    def stop(self):
        self._stopped.set()

    def run(self):
        poll_url = "https://passport.bilibili.com/x/passport-login/web/qrcode/poll"
        deadline = time.time() + 180
        while not self._stopped.is_set() and time.time() < deadline:
            try:
                resp = self.session.get(
                    poll_url,
                    params={"qrcode_key": self.qrcode_key},
                    headers={"User-Agent": UA},
                    timeout=10,
                )
                data = resp.json()
                code = data.get("data", {}).get("code", -1)
                if code == 0:
                    cookies = [f"{c.name}={c.value}" for c in self.session.cookies]
                    self.callback_success("; ".join(cookies))
                    return
                elif code == 86038:
                    self.callback_fail("二维码已过期，请重新获取。")
                    return
                elif code in (86090, 86101):
                    pass
            except Exception:
                pass
            time.sleep(2)
        if not self._stopped.is_set():
            self.callback_fail("登录超时，请重试。")


# ===================================================================
# 主 GUI 类
# ===================================================================
class LiveRobotGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Bilibili 直播 AI 聊天机器人")
        self.root.geometry("1040x800")
        self.root.minsize(940, 700)
        self.root.configure(bg=C["bg"])
        self.root.option_add("*Font", FONT_BODY)

        self.widgets: dict = {}
        self.qr_thread: Optional[BiliQRLoginThread] = None
        self.qr_photo = None
        self.session = requests.Session()
        self.session.headers["User-Agent"] = UA

        self._status_var = tk.StringVar(value="就绪")
        self._values_cache: dict = {}
        self._qr_cookie_pending: Optional[str] = None
        self._current_page = None
        self._nav_buttons: list = []
        self._pages: dict = {}
        self._content_frame: Optional[tk.Frame] = None
        self._bot_process: Optional[subprocess.Popen] = None
        self._bot_running = False

        self._build_ui()
        self._load_config()
        self._switch_page("login")

    # ==================================================================
    # 整体布局
    # ==================================================================
    def _build_ui(self):
        # ---- 左侧导航栏 ----
        sidebar = tk.Frame(self.root, bg=C["sidebar"], width=210)
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        sidebar.pack_propagate(False)

        # Logo
        logo_frame = tk.Frame(sidebar, bg=C["sidebar"])
        logo_frame.pack(fill=tk.X, pady=(24, 20))
        tk.Label(
            logo_frame,
            text="✦  直播机器人",
            font=("Microsoft YaHei UI", 13, "bold"),
            bg=C["sidebar"], fg=C["text_white"],
        ).pack(padx=18)

        tk.Label(
            logo_frame,
            text="DeepSeek V4 Pro",
            font=FONT_TINY,
            bg=C["sidebar"], fg=C["text_muted"],
        ).pack(padx=18)

        # 分隔线
        sep = tk.Frame(sidebar, bg=C["sidebar_hover"], height=1)
        sep.pack(fill=tk.X, padx=14, pady=(0, 14))

        # 导航按钮
        nav_items = [
            ("login",    "🔑  账号登录"),
            ("basic",    "⚙  基本配置"),
            ("advanced", "🔧  高级配置"),
            ("monitor",  "📡  弹幕监控"),
        ]

        nav_frame = tk.Frame(sidebar, bg=C["sidebar"])
        nav_frame.pack(fill=tk.X, padx=10)

        for key, label in nav_items:
            btn = tk.Button(
                nav_frame,
                text=f"  {label}",
                font=FONT_SIDEBAR,
                bg=C["sidebar"], fg="#B0B8C8",
                activebackground=C["sidebar_hover"],
                activeforeground=C["text_white"],
                bd=0, padx=12, pady=9,
                anchor="w", justify=tk.LEFT,
                cursor="hand2",
                command=lambda k=key: self._switch_page(k),
            )
            btn.pack(fill=tk.X, pady=1)
            self._nav_buttons.append((btn, key))

        # 侧栏角色氛围卡
        mascot = tk.Frame(sidebar, bg=C["sidebar_hover"], padx=10, pady=9)
        mascot.pack(side=tk.BOTTOM, fill=tk.X, padx=12, pady=(0, 12))
        mascot_canvas = tk.Canvas(
            mascot, width=168, height=72,
            bg=C["sidebar_hover"], highlightthickness=0,
        )
        mascot_canvas.pack(fill=tk.X)
        mascot_canvas.create_rectangle(0, 0, 168, 72, fill=C["sidebar_hover"], outline="")
        mascot_canvas.create_polygon(0, 0, 168, 0, 168, 30, 0, 54, fill="#263657", outline="")
        mascot_canvas.create_oval(99, 14, 151, 66, fill="#FFE0EC", outline="")
        mascot_canvas.create_arc(94, 1, 156, 56, start=0, extent=180, fill="#7C5CFF", outline="")
        mascot_canvas.create_oval(114, 37, 119, 42, fill="#182033", outline="")
        mascot_canvas.create_oval(134, 37, 139, 42, fill="#182033", outline="")
        mascot_canvas.create_line(119, 52, 134, 52, fill="#FF6FB5", width=2)
        mascot_canvas.create_text(14, 20, text="AI LIVE", fill="#A2F1FF",
                                  font=("Microsoft YaHei UI", 9, "bold"), anchor="w")
        mascot_canvas.create_text(14, 43, text="弹幕灵感充能中", fill=C["text_white"],
                                  font=("Microsoft YaHei UI", 9, "bold"), anchor="w")

        # 底部版本
        tk.Label(
            sidebar,
            text="v1.0",
            font=FONT_TINY,
            bg=C["sidebar"], fg=C["text_muted"],
        ).pack(side=tk.BOTTOM, pady=16)

        # ---- 右侧主区域 ----
        right = tk.Frame(self.root, bg=C["bg"])
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # 内容区
        self._content_frame = tk.Frame(right, bg=C["bg"])
        self._content_frame.pack(fill=tk.BOTH, expand=True, padx=24, pady=(20, 0))

        # 底部状态分隔线
        self._bottom_sep = tk.Frame(right, bg=C["card_shadow"], height=1)
        self._bottom_sep.pack(fill=tk.X, side=tk.BOTTOM)

        # 底部按钮栏
        self._bottom_bar = tk.Frame(right, bg=C["card_bg"], height=56)
        self._bottom_bar.pack(fill=tk.X, side=tk.BOTTOM)
        self._bottom_bar.pack_propagate(False)
        bar = self._bottom_bar

        # 状态文字
        self._bottom_status_label = tk.Label(
            bar, textvariable=self._status_var,
            bg=C["card_bg"], fg=C["text_secondary"],
            font=FONT_SMALL, anchor="w",
        )
        self._bottom_status_label.pack(side=tk.LEFT, padx=20, pady=16)

        def _make_btn(txt, bg, fg, cmd, abg=None, afg=None):
            return tk.Button(
                bar, text=txt, command=cmd,
                font=FONT_BODY, bd=0, padx=18, pady=7,
                bg=bg, fg=fg,
                activebackground=abg or bg,
                activeforeground=afg or fg,
                cursor="hand2",
            )

        _make_btn("启动机器人", C["success"], "white", self._start_bot,
                  "#059669", "white").pack(side=tk.RIGHT, padx=(10, 16), pady=10)
        _make_btn("保存配置", C["primary"], "white", self._save_config,
                  C["primary_hover"], "white").pack(side=tk.RIGHT, padx=4, pady=10)
        _make_btn("加载配置", C["card_bg"], C["text"], self._load_config,
                  C["bg"], C["text"]).pack(side=tk.RIGHT, padx=(4, 4), pady=10)

    # ==================================================================
    # 页面切换
    # ==================================================================
    def _switch_page(self, page_key: str):
        for btn, key in self._nav_buttons:
            if key == page_key:
                btn.configure(
                    bg=C["sidebar_active"], fg="white",
                    font=FONT_SIDEBAR_ACTIVE,
                )
            else:
                btn.configure(
                    bg=C["sidebar"], fg="#B0B8C8",
                    font=FONT_SIDEBAR,
                )

        if self._current_page == "login" and page_key != "login":
            if self.qr_thread and self.qr_thread.is_alive():
                self.qr_thread.stop()

        self._save_page_state()

        for w in self._content_frame.winfo_children():
            w.destroy()

        if page_key == "login":
            self._page_login(self._content_frame)
        elif page_key == "basic":
            self._page_basic(self._content_frame)
        elif page_key == "advanced":
            self._page_advanced(self._content_frame)
        elif page_key == "monitor":
            self._page_monitor(self._content_frame)

        self._restore_page_state()
        self._current_page = page_key

        if page_key == "monitor":
            self._bottom_bar.pack_forget()
            self._bottom_sep.pack_forget()
            self._content_frame.pack_configure(pady=(20, 10))
        else:
            self._bottom_sep.pack(fill=tk.X, side=tk.BOTTOM)
            self._bottom_bar.pack(fill=tk.X, side=tk.BOTTOM)
            self._bottom_bar.pack_propagate(False)
            self._content_frame.pack_configure(pady=(20, 0))

    # ==================================================================
    # 页面切换时的值暂存
    # ==================================================================
    def _save_page_state(self):
        for key in DEFAULTS:
            w = self.widgets.get(key)
            if w is None:
                continue
            if isinstance(w, tk.Text):
                try:
                    self._values_cache[key] = w.get("1.0", "end-1c").strip()
                except tk.TclError:
                    pass
            elif isinstance(w, tk.BooleanVar):
                self._values_cache[key] = bool(w.get())
            elif isinstance(w, tk.StringVar):
                self._values_cache[key] = w.get().strip()
            elif hasattr(w, "get"):
                try:
                    self._values_cache[key] = str(w.get()).strip()
                except tk.TclError:
                    pass

    def _restore_page_state(self):
        for key, val in self._values_cache.items():
            w = self.widgets.get(key)
            if w is None:
                continue
            try:
                self._set_value(key, val)
            except tk.TclError:
                pass
        if self._qr_cookie_pending is not None:
            cookie = self._qr_cookie_pending
            self._qr_cookie_pending = None
            self._apply_qr_cookie(cookie)

    # ==================================================================
    # 页面：账号登录
    # ==================================================================
    def _page_login(self, parent: tk.Frame):
        self._page_title(parent, "B站 账号登录", "登录后获取弹幕监听与发送权限")

        # 扫码登录卡片
        card = self._card(parent)
        self._card_title(card, "📱  扫码登录")
        self._card_desc(card, "使用 Bilibili App 扫描二维码，Cookie 自动填入")

        btn_row = tk.Frame(card, bg=C["card_bg"])
        btn_row.pack(fill=tk.X, pady=(6, 8))
        self._btn_blue(btn_row, "获取登录二维码", self._start_qr_login).pack(side=tk.LEFT)

        self._qr_status_var = tk.StringVar(value="")
        tk.Label(btn_row, textvariable=self._qr_status_var, fg=C["text_secondary"],
                 bg=C["card_bg"], font=FONT_SMALL).pack(side=tk.LEFT, padx=14)

        self._qr_container = tk.Frame(card, bg=C["bg"], width=280, height=200)
        self._qr_container.pack(pady=(0, 8))
        self._qr_container.pack_propagate(False)
        self._qr_label = tk.Label(
            self._qr_container, bg=C["bg"],
            text="点击上方按钮获取二维码", fg=C["text_muted"], font=FONT_BODY,
        )
        self._qr_label.place(relx=0.5, rely=0.5, anchor="center")

        # Cookie 卡片
        card2 = self._card(parent)
        self._card_title(card2, "📝  手动填写 Cookie")
        self._card_desc(card2, "从浏览器 F12 → Application → Cookies 复制整串字符串")

        self.widgets["cookie_raw"] = self._add_textarea(card2, "Cookie 字符串", 6)

        jct_row = tk.Frame(card2, bg=C["card_bg"])
        jct_row.pack(fill=tk.X, pady=(12, 4))
        tk.Label(jct_row, text="CSRF Token:", bg=C["card_bg"], fg=C["text"],
                 font=FONT_BODY, width=17, anchor="e").pack(side=tk.LEFT, padx=(0, 8))
        var_jct = tk.StringVar(value=str(DEFAULTS["bili_jct"]))
        self.widgets["bili_jct"] = var_jct
        entry_jct = tk.Entry(
            jct_row, textvariable=var_jct,
            font=FONT_BODY,
            relief=tk.SOLID, bd=1,
            bg=C["input_bg"], fg=C["text"],
            insertbackground=C["text"],
            highlightthickness=1,
            highlightcolor=C["input_focus"],
            highlightbackground=C["input_border"],
        )
        entry_jct.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4)
        self._btn_ghost(jct_row, "自动读取", self._auto_fill_jct).pack(side=tk.LEFT, padx=(8, 0))

    # ==================================================================
    # 页面：基本配置
    # ==================================================================
    def _page_basic(self, parent: tk.Frame):
        self._page_title(parent, "基本配置", "DeepSeek API 与直播间连接参数")

        card = self._card(parent)
        self._card_title(card, "🌐  DeepSeek API")
        self._card_desc(card, "连接到 DeepSeek V4 Pro 大模型")
        self.widgets["deepseek_api_key"] = self._add_labeled_input(
            card, "API Key", default=DEFAULTS["deepseek_api_key"], pw=True)
        self.widgets["deepseek_base_url"] = self._add_labeled_input(
            card, "Base URL", default=DEFAULTS["deepseek_base_url"])
        self.widgets["deepseek_model"] = self._add_labeled_input(
            card, "模型名称", default=DEFAULTS["deepseek_model"])

        eff_row = tk.Frame(card, bg=C["card_bg"])
        eff_row.pack(fill=tk.X, pady=(6, 2))
        tk.Label(eff_row, text="推理强度:", bg=C["card_bg"], fg=C["text"],
                 font=FONT_BODY, width=17, anchor="e").pack(side=tk.LEFT, padx=(0, 8))
        self.widgets["deepseek_reasoning_effort"] = self._add_segmented(
            eff_row, ["high", "max"], "high")

        think_row = tk.Frame(card, bg=C["card_bg"])
        think_row.pack(fill=tk.X, pady=(10, 2))
        tk.Label(think_row, text="思考模式:", bg=C["card_bg"], fg=C["text"],
                 font=FONT_BODY, width=17, anchor="e").pack(side=tk.LEFT, padx=(0, 8))
        self.widgets["deepseek_thinking_enabled"] = self._add_toggle(
            think_row, DEFAULTS["deepseek_thinking_enabled"])

        self.widgets["deepseek_timeout_sec"] = self._add_labeled_input(
            card, "API 超时 (秒)", default=DEFAULTS["deepseek_timeout_sec"])
        self.widgets["deepseek_max_tokens"] = self._add_labeled_input(
            card, "最大 Token 数", default=DEFAULTS["deepseek_max_tokens"])

        card2 = self._card(parent)
        self._card_title(card2, "📺  直播间配置")
        self._card_desc(card2, "需要连接的 B站 直播间")
        self.widgets["room_id"] = self._add_labeled_input(
            card2, "直播间号", default=DEFAULTS["room_id"])
        self.widgets["bot_name"] = self._add_labeled_input(
            card2, "机器人昵称", default=DEFAULTS["bot_name"])

    # ==================================================================
    # 页面：高级配置
    # ==================================================================
    def _page_advanced(self, parent: tk.Frame):
        self._page_title(parent, "高级配置", "回复规则、发送控制、记忆与过滤")

        card = self._card(parent)
        self._card_title(card, "💬  回复规则")
        self._card_desc(card, "控制机器人何时触发回复")
        self.widgets["trigger_new_danmaku_count"] = self._add_labeled_input(
            card, "触发回复所需弹幕数", default=DEFAULTS["trigger_new_danmaku_count"])
        self.widgets["use_latest_n_danmaku"] = self._add_labeled_input(
            card, "每次取最新 N 条弹幕", default=DEFAULTS["use_latest_n_danmaku"])
        self.widgets["min_reply_chars"] = self._add_labeled_input(
            card, "回复最少字符数（含标点）", default=DEFAULTS["min_reply_chars"])
        self.widgets["max_reply_chars"] = self._add_labeled_input(
            card, "回复最多字符数（含标点）", default=DEFAULTS["max_reply_chars"])

        card2 = self._card(parent)
        self._card_title(card2, "⏱  发送控制")
        self._card_desc(card2, "控制发送频率以避免风控")
        self.widgets["send_min_gap_sec"] = self._add_labeled_input(
            card2, "发送最小间隔 (秒)", default=DEFAULTS["send_min_gap_sec"])
        self.widgets["send_jitter_sec"] = self._add_labeled_input(
            card2, "发送随机抖动 (秒)", default=DEFAULTS["send_jitter_sec"])
        self.widgets["max_backoff_sec"] = self._add_labeled_input(
            card2, "最大退避时间 (秒)", default=DEFAULTS["max_backoff_sec"])

        card3 = self._card(parent)
        self._card_title(card3, "🧠  记忆系统")
        self._card_desc(card3, "持久化聊天记录，不同直播间独立存储")
        self.widgets["memory_limit"] = self._add_labeled_input(
            card3, "短期记忆条数", default=DEFAULTS["memory_limit"])

        mem_row = tk.Frame(card3, bg=C["card_bg"])
        mem_row.pack(fill=tk.X, pady=(6, 2))
        tk.Label(mem_row, text="持久化记忆:", bg=C["card_bg"], fg=C["text"],
                 font=FONT_BODY, width=17, anchor="e").pack(side=tk.LEFT, padx=(0, 8))
        self.widgets["enable_persistent_chat_memory"] = self._add_toggle(
            mem_row, DEFAULTS["enable_persistent_chat_memory"])

        self.widgets["chat_memory_dir"] = self._add_labeled_input(
            card3, "记忆存储目录", default=DEFAULTS["chat_memory_dir"])
        self.widgets["max_chat_memory_lines_for_prompt"] = self._add_labeled_input(
            card3, "注入 Prompt 最大行数", default=DEFAULTS["max_chat_memory_lines_for_prompt"])
        self.widgets["max_chat_memory_chars_for_prompt"] = self._add_labeled_input(
            card3, "注入 Prompt 最大字符数", default=DEFAULTS["max_chat_memory_chars_for_prompt"])

        card4 = self._card(parent)
        self._card_title(card4, "🎯  触发与过滤")
        self._card_desc(card4, "设置昵称触发词和关键词过滤")
        self.widgets["bot_mention_names"] = self._add_labeled_input(
            card4, "触发昵称 (逗号分隔)", default=DEFAULTS["bot_mention_names"])
        self.widgets["ignored_keywords"] = self._add_labeled_input(
            card4, "忽略关键词 (逗号分隔)", default=DEFAULTS["ignored_keywords"])

        ig_row = tk.Frame(card4, bg=C["card_bg"])
        ig_row.pack(fill=tk.X, pady=(6, 2))
        tk.Label(ig_row, text="忽略自己:", bg=C["card_bg"], fg=C["text"],
                 font=FONT_BODY, width=17, anchor="e").pack(side=tk.LEFT, padx=(0, 8))
        self.widgets["ignore_self_danmaku"] = self._add_toggle(
            ig_row, DEFAULTS["ignore_self_danmaku"])

    # ==================================================================
    # 页面：弹幕监控
    # ==================================================================
    def _page_monitor(self, parent: tk.Frame):
        self._page_title(parent, "弹幕监控", "实时查看直播间弹幕与机器人回复")

        # 控制栏
        ctrl_card = self._card(parent)
        ctrl_row = tk.Frame(ctrl_card, bg=C["card_bg"])
        ctrl_row.pack(fill=tk.X)

        self._monitor_status_var = tk.StringVar(
            value="● 运行中" if self._bot_running else "○ 未启动")
        tk.Label(ctrl_row, textvariable=self._monitor_status_var,
                 font=FONT_HEADER, bg=C["card_bg"],
                 fg=C["success"] if self._bot_running else C["text_muted"],
                 ).pack(side=tk.LEFT)

        if self._bot_running:
            tk.Button(
                ctrl_row, text="停止机器人", command=self._stop_bot_process,
                font=FONT_BODY, bd=0, padx=16, pady=6,
                bg=C["danger"], fg="white", cursor="hand2",
                activebackground=C["danger_hover"], activeforeground="white",
            ).pack(side=tk.RIGHT)
        else:
            tk.Button(
                ctrl_row, text="未启动机器人", state=tk.DISABLED,
                font=FONT_BODY, bd=0, padx=16, pady=6,
                bg=C["disabled_bg"], fg=C["text_muted"], cursor="arrow",
            ).pack(side=tk.RIGHT)

        # 日志输出区
        log_card = self._card(parent)
        log_card.pack_configure(fill=tk.BOTH, expand=True)
        log_frame = tk.Frame(log_card, bg=C["card_bg"])
        log_frame.pack(fill=tk.BOTH, expand=True)

        self._monitor_text = tk.Text(
            log_frame,
            font=("Consolas", 11),
            bg=C["log_bg"], fg=C["log_fg"],
            insertbackground=C["log_fg"],
            relief=tk.FLAT, bd=0,
            wrap=tk.WORD,
            state=tk.DISABLED,
            height=30,
        )
        scrollbar = ttk.Scrollbar(log_frame, orient=tk.VERTICAL,
                                  command=self._monitor_text.yview)
        self._monitor_text.configure(yscrollcommand=scrollbar.set)
        self._monitor_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # 日志颜色
        self._monitor_text.tag_configure("danmaku",  foreground="#73C6FF")
        self._monitor_text.tag_configure("mention",  foreground="#FF7875")
        self._monitor_text.tag_configure("reply",    foreground="#52C41A")
        self._monitor_text.tag_configure("system",   foreground="#8C8C8C")
        self._monitor_text.tag_configure("warn",     foreground="#FAAD14")
        self._monitor_text.tag_configure("error",    foreground="#FF4D4F")
        self._monitor_text.tag_configure("ai",       foreground="#B37FEB")
        self._monitor_text.tag_configure("ws",       foreground="#13C2C2")

    _ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')

    def _append_log(self, line: str, tag: str = ""):
        def _append():
            if not hasattr(self, "_monitor_text") or self._monitor_text is None:
                return
            try:
                if not self._monitor_text.winfo_exists():
                    return
            except tk.TclError:
                return
            clean = self._ANSI_RE.sub("", line).rstrip("\n")
            if not clean.strip():
                return
            self._monitor_text.configure(state=tk.NORMAL)
            self._monitor_text.insert(tk.END, clean + "\n", tag)
            self._monitor_text.see(tk.END)
            self._monitor_text.configure(state=tk.DISABLED)
        self.root.after(0, _append)

    def _classify_line(self, line: str) -> str:
        s = line.strip()
        if not s:
            return ""
        if ">> 发送成功" in s:
            return "reply"
        if ">> 发送失败" in s or ">> 发送异常" in s:
            return "error"
        if "[入队点名]" in s:
            return "mention"
        if "[忽略]" in s or "[忽略自己]" in s:
            return "system"
        if "[跳过]" in s:
            return "warn"
        if "[DeepSeek" in s and ("调用出错" in s or "错误" in s):
            return "error"
        if "[DeepSeek" in s or "[AI]" in s:
            return "ai"
        if "[WS]" in s and ("断开" in s or "错误" in s):
            return "error"
        if "[WS]" in s:
            return "ws"
        if "[配置]" in s or "[提示]" in s or "[记忆]" in s:
            return "system"
        if "启动成功" in s:
            return "ws"
        if "[尝试连接]" in s:
            return "ws"
        if "停止" in s:
            return "system"
        if re.match(r'^\s*\[.*?\]:', s):
            return "danmaku"
        return ""

    def _read_bot_output(self):
        try:
            for raw in self._bot_process.stdout:
                line = raw.decode("utf-8", errors="replace")
                tag = self._classify_line(line)
                self._append_log(line, tag)
        except (ValueError, OSError):
            pass
        finally:
            self.root.after(0, self._on_bot_exited)

    def _on_bot_exited(self):
        self._bot_running = False
        self._bot_process = None
        self._status_var.set("机器人已停止")
        self._append_log("── 机器人已停止 ──", "system")
        if self._current_page == "monitor":
            self.root.after(0, lambda: self._switch_page("monitor"))

    def _stop_bot_process(self):
        if self._bot_process and self._bot_process.poll() is None:
            try:
                self._bot_process.terminate()
                self._bot_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._bot_process.kill()
            except Exception:
                pass
        self._bot_running = False
        self._bot_process = None
        self._append_log("── 用户手动停止机器人 ──", "system")
        self._status_var.set("机器人已停止")
        if self._current_page == "monitor":
            self.root.after(100, lambda: self._switch_page("monitor"))

    # ==================================================================
    # 启动机器人
    # ==================================================================
    def _start_bot(self):
        self._save_config()

        api_key = self._get_value("deepseek_api_key")
        cookie = self._get_value("cookie_raw")
        jct = self._get_value("bili_jct")

        if not api_key:
            messagebox.showwarning("配置不完整", "请填写 DeepSeek API Key。")
            return
        if not cookie:
            messagebox.showwarning("配置不完整", "请填写 B站 Cookie 或扫码登录。")
            return
        if not jct:
            messagebox.showwarning("配置不完整", "请填写 bili_jct 或从 Cookie 中自动读取。")
            return

        script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "Live_robot_deepseek_v4_pro_room_memory_py38.py")
        if not os.path.exists(script):
            messagebox.showerror("启动失败", f"未找到主脚本：\n{script}")
            return

        if self._bot_process and self._bot_process.poll() is None:
            self._stop_bot_process()

        self._status_var.set("正在启动机器人...")
        try:
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            self._bot_process = subprocess.Popen(
                ["python", "-u", script],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=env,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
        except Exception as e:
            messagebox.showerror("启动失败", f"无法启动机器人脚本：\n{e}")
            self._status_var.set("启动失败")
            return

        self._bot_running = True
        self._status_var.set("机器人运行中")

        if hasattr(self, "_monitor_text") and self._monitor_text and self._monitor_text.winfo_exists():
            try:
                self._monitor_text.configure(state=tk.NORMAL)
                self._monitor_text.delete("1.0", tk.END)
                self._monitor_text.configure(state=tk.DISABLED)
            except tk.TclError:
                pass

        self._append_log("── 机器人启动中... ──", "system")

        t = threading.Thread(target=self._read_bot_output, daemon=True)
        t.start()

        if self._current_page != "monitor":
            self._switch_page("monitor")
        else:
            self._switch_page("monitor")

    # ==================================================================
    # UI 组件
    # ==================================================================
    def _page_title(self, parent: tk.Frame, title: str, subtitle: str = ""):
        tk.Label(
            parent, text=title,
            font=FONT_TITLE, bg=C["bg"], fg=C["text"],
        ).pack(anchor="w")
        if subtitle:
            tk.Label(
                parent, text=subtitle,
                font=FONT_SUBTITLE, bg=C["bg"], fg=C["text_secondary"],
            ).pack(anchor="w", pady=(2, 14))
        else:
            tk.Frame(parent, bg=C["bg"], height=14).pack()

    def _card(self, parent: tk.Frame) -> tk.Frame:
        """双层边框模拟阴影卡片。"""
        outer = tk.Frame(parent, bg=C["card_shadow"])
        outer.pack(fill=tk.X, pady=(0, 16))
        inner = tk.Frame(outer, bg=C["card_bg"], padx=22, pady=14)
        inner.pack(fill=tk.X, padx=1, pady=1)
        return inner

    def _card_title(self, card: tk.Frame, title: str):
        tk.Label(card, text=title, font=FONT_HEADER,
                 bg=C["card_bg"], fg=C["text"]).pack(anchor="w")

    def _card_desc(self, card: tk.Frame, text: str):
        tk.Label(card, text=text, font=FONT_SMALL,
                 bg=C["card_bg"], fg=C["text_secondary"]).pack(anchor="w", pady=(1, 10))

    def _add_labeled_input(self, parent: tk.Frame, label: str, default: str = "",
                           pw: bool = False) -> tk.StringVar:
        row = tk.Frame(parent, bg=C["card_bg"])
        row.pack(fill=tk.X, pady=3)
        tk.Label(row, text=label + ":", bg=C["card_bg"], fg=C["text"],
                 font=FONT_BODY, width=17, anchor="e").pack(side=tk.LEFT, padx=(0, 8))

        var = tk.StringVar(value=str(default))
        entry = tk.Entry(
            row, textvariable=var,
            font=FONT_BODY,
            relief=tk.SOLID, bd=1,
            bg=C["input_bg"], fg=C["text"],
            insertbackground=C["text"],
            highlightthickness=1,
            highlightcolor=C["input_focus"],
            highlightbackground=C["input_border"],
            show="●" if pw else "",
        )
        entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4)
        return var

    def _add_textarea(self, parent: tk.Frame, label: str, height: int,
                      default: str = "") -> tk.Text:
        row = tk.Frame(parent, bg=C["card_bg"])
        row.pack(fill=tk.X, pady=3)
        tk.Label(row, text=label + ":", bg=C["card_bg"], fg=C["text"],
                 font=FONT_BODY, width=17, anchor="ne").pack(side=tk.LEFT, padx=(0, 8))

        text = tk.Text(
            row, height=height,
            font=FONT_MONO,
            relief=tk.SOLID, bd=1,
            bg=C["input_bg"], fg=C["text"],
            insertbackground=C["text"],
            highlightthickness=1,
            highlightcolor=C["input_focus"],
            highlightbackground=C["input_border"],
            wrap=tk.WORD,
        )
        if default:
            text.insert("1.0", str(default))
        text.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=2)
        return text

    def _add_toggle(self, parent: tk.Frame, default: bool) -> tk.BooleanVar:
        var = tk.BooleanVar(value=bool(default))

        def _toggle():
            var.set(not var.get())
            _update_style()

        def _update_style():
            if var.get():
                btn_toggle.configure(
                    bg=C["success"], fg="white",
                    text=" 已开启 ✓",
                )
            else:
                btn_toggle.configure(
                    bg=C["toggle_off"], fg="white",
                    text=" 已关闭 ○",
                )

        btn_toggle = tk.Button(
            parent, text="",
            font=FONT_SMALL,
            bd=0, padx=10, pady=4,
            activebackground=C["success"],
            activeforeground="white",
            cursor="hand2",
            command=_toggle,
        )
        btn_toggle.pack(side=tk.LEFT)
        _update_style()
        return var

    def _add_segmented(self, parent: tk.Frame, options: list, default: str) -> tk.StringVar:
        var = tk.StringVar(value=default)
        frame = tk.Frame(parent, bg=C["card_bg"])
        frame.pack(side=tk.LEFT)

        buttons: list = []
        for i, opt in enumerate(options):
            btn = tk.Button(
                frame, text=opt.upper(),
                font=FONT_SMALL,
                bd=0, padx=14, pady=4,
                cursor="hand2",
                command=lambda o=opt: _select(o),
            )
            btn.pack(side=tk.LEFT, padx=(0, 0))
            buttons.append((btn, opt))

        def _select(opt: str):
            var.set(opt)
            for btn, o in buttons:
                if o == opt:
                    btn.configure(bg=C["primary"], fg="white")
                else:
                    btn.configure(bg=C["toggle_off"], fg=C["text"])

        _select(default)
        return var

    def _btn_blue(self, parent: tk.Frame, text: str, command) -> tk.Button:
        return tk.Button(
            parent, text=text, command=command,
            font=FONT_BODY, bd=0, padx=18, pady=7,
            bg=C["primary"], fg="white",
            activebackground=C["primary_hover"], activeforeground="white",
            cursor="hand2",
        )

    def _btn_ghost(self, parent: tk.Frame, text: str, command) -> tk.Button:
        return tk.Button(
            parent, text=text, command=command,
            font=FONT_BODY, bd=0, padx=16, pady=6,
            bg=C["accent"], fg=C["accent_text"],
            activebackground=C["primary"], activeforeground="white",
            cursor="hand2",
        )

    # ==================================================================
    # 控件值读写
    # ==================================================================
    def _get_value(self, key: str):
        w = self.widgets.get(key)
        if w is None:
            return DEFAULTS.get(key)
        if isinstance(w, tk.BooleanVar):
            return bool(w.get())
        if isinstance(w, tk.StringVar):
            return w.get().strip()
        if isinstance(w, tk.Text):
            return w.get("1.0", "end-1c").strip()
        return str(w.get()).strip() if hasattr(w, "get") else DEFAULTS.get(key)

    def _set_value(self, key: str, value):
        w = self.widgets.get(key)
        if w is None:
            return
        if isinstance(w, tk.BooleanVar):
            w.set(bool(value))
        elif isinstance(w, tk.StringVar):
            w.set(str(value))
        elif isinstance(w, tk.Text):
            w.delete("1.0", tk.END)
            w.insert("1.0", str(value))

    # ==================================================================
    # 配置存取
    # ==================================================================
    def _load_config(self):
        if not os.path.exists(CONFIG_FILE):
            self._status_var.set("未找到配置文件，使用默认值")
            return
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception as e:
            messagebox.showerror("加载失败", f"读取配置文件失败：\n{e}")
            return
        for key in DEFAULTS:
            if key in cfg:
                self._set_value(key, cfg[key])
        self._auto_fill_jct()
        self._status_var.set(f"已加载：{os.path.basename(CONFIG_FILE)}")

    def _save_config(self):
        cfg = {}
        int_keys = {
            "room_id", "deepseek_timeout_sec", "deepseek_max_tokens",
            "trigger_new_danmaku_count", "use_latest_n_danmaku",
            "send_min_gap_sec", "send_jitter_sec", "max_backoff_sec",
            "memory_limit", "max_chat_memory_lines_for_prompt",
            "max_chat_memory_chars_for_prompt", "min_reply_chars", "max_reply_chars",
        }
        bool_keys = {
            "deepseek_thinking_enabled", "enable_persistent_chat_memory",
            "ignore_self_danmaku",
        }

        for key in DEFAULTS:
            val = self._get_value(key)
            if key in int_keys:
                try:
                    val = int(val)
                except (ValueError, TypeError):
                    val = DEFAULTS[key]
            elif key in bool_keys:
                val = bool(val) if not isinstance(val, str) else val.lower() in ("true", "1", "yes", "on")
            cfg[key] = val

        try:
            with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)
        except Exception as e:
            messagebox.showerror("保存失败", f"写入配置文件失败：\n{e}")
            return
        self._status_var.set(f"已保存：{os.path.basename(CONFIG_FILE)}")

    # ==================================================================
    # bili_jct auto-extract
    # ==================================================================
    def _auto_fill_jct(self):
        cookie = self._get_value("cookie_raw")
        jct = extract_bili_jct(cookie)
        if jct:
            self._set_value("bili_jct", jct)
            self._status_var.set("已从 Cookie 中自动提取 bili_jct")
        else:
            self._status_var.set("未能从 Cookie 中提取 bili_jct，请手动填写")

    # ==================================================================
    # QR 扫码登录
    # ==================================================================
    def _start_qr_login(self):
        if self.qr_thread and self.qr_thread.is_alive():
            self.qr_thread.stop()

        try:
            resp = self.session.get(
                "https://passport.bilibili.com/x/passport-login/web/qrcode/generate",
                headers={"User-Agent": UA},
                timeout=15,
            )
            data = resp.json()
            qrcode_key = data.get("data", {}).get("qrcode_key", "")
            qrcode_url = data.get("data", {}).get("url", "")
            if not qrcode_key or not qrcode_url:
                messagebox.showerror("登录失败", "获取二维码失败，请检查网络。")
                return
        except Exception as e:
            messagebox.showerror("登录失败", f"网络错误：{e}")
            return

        try:
            import qrcode
            from PIL import ImageTk

            img = qrcode.make(qrcode_url, border=2)
            img = img.resize((200, 200))
            self.qr_photo = ImageTk.PhotoImage(img)
            self._qr_label.configure(image=self.qr_photo, text="")
        except ImportError:
            self._qr_label.configure(
                image="", bg=C["warning_bg"], fg=C["warning_text"],
                text=f"缺少 qrcode/pillow 库\n请手动访问：\n{qrcode_url}",
                font=FONT_SMALL, justify=tk.LEFT,
            )

        self._qr_status_var.set("等待扫码...")
        self._status_var.set("请在手机上使用 Bilibili App 扫码登录")

        self.qr_thread = BiliQRLoginThread(
            self.session, qrcode_key,
            callback_success=self._on_qr_login_success,
            callback_fail=self._on_qr_login_fail,
        )
        self.qr_thread.start()

    def _on_qr_login_success(self, cookie_str: str):
        self.root.after(0, lambda: self._safe_qr_done(cookie_str))

    def _safe_qr_done(self, cookie_str: str):
        if self._current_page == "login":
            self._apply_qr_cookie(cookie_str)
        else:
            self._qr_cookie_pending = cookie_str
            self._status_var.set("扫码登录成功，Cookie 已自动填入")

    def _apply_qr_cookie(self, cookie_str: str):
        self._set_value("cookie_raw", cookie_str)
        self._auto_fill_jct()
        if hasattr(self, "_qr_label") and self._qr_label and self._qr_label.winfo_exists():
            self._qr_label.configure(
                image="", text="✅  登录成功", bg=C["success_bg"],
                fg=C["success_text"], font=("Microsoft YaHei UI", 11, "bold"),
            )
        if hasattr(self, "_qr_status_var") and self._qr_status_var:
            try:
                self._qr_status_var.set("登录成功！")
            except tk.TclError:
                pass
        self._status_var.set("扫码登录成功，Cookie 已自动填入")

    def _on_qr_login_fail(self, reason: str):
        self.root.after(0, lambda: self._safe_qr_fail(reason))

    def _safe_qr_fail(self, reason: str):
        if hasattr(self, "_qr_status_var") and self._qr_status_var:
            try:
                self._qr_status_var.set(reason)
            except tk.TclError:
                pass
        self._status_var.set(reason)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def main():
    root = tk.Tk()
    app = LiveRobotGUI(root)

    def on_close():
        if app.qr_thread and app.qr_thread.is_alive():
            app.qr_thread.stop()
        if app._bot_process and app._bot_process.poll() is None:
            try:
                app._bot_process.terminate()
            except Exception:
                pass
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    main()

"""
Gemini Floating Assistant (Windows)
===================================
Select text and press Ctrl+C: Gemini answers in a small floating overlay at the
bottom-right of your screen. The answer is streamed live, so the first words
appear in about a second.

Setup (once):
    pip install requests pynput
    create a file named .env next to this script containing:  GEMINI_API_KEY=your_key
Run:
    python gemini_assistant.py            (pythonw gemini_assistant.py = no console window)
Check your key / model without the overlay:
    python gemini_assistant.py --test "What is the capital of Morocco?"

Hotkeys (change them in .env, see .env.example):
    Ctrl+C              copy as usual AND send the copied text to Gemini
    Ctrl+Alt+A          send what is currently in the clipboard
    Ctrl+Alt+C          copy the complete current AI answer
    Ctrl+Alt+F          keep the current answer visible until you hide it
    Ctrl+Alt+H          hide the answer, or toggle visibility when frozen
    Ctrl+Alt+P          pause / resume the automatic "Ctrl+C sends" behaviour
    Ctrl+Alt+D          switch short answers <-> detailed answers
    Ctrl+Alt+Q          quit
"""
from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import queue
import re
import sys
import threading
import time
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path

import requests

APP_DIR = Path(__file__).resolve().parent
log = logging.getLogger("assistant")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, "").strip() or default


def _env_num(name: str, default, cast=float):
    raw = _env(name)
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError:
        log.warning("Ignoring invalid value for %s", name)
        return default


@dataclass
class Config:
    api_key: str
    models: list
    api_base: str
    max_tokens: int
    temperature: float | None
    thinking: str
    retries: int
    max_input_chars: int
    auto_on_copy: bool
    hide_seconds: float  # 0 = automatic (depends on the answer length)
    font_size: int
    color: str
    width: int
    hotkeys: dict

    @classmethod
    def from_env(cls) -> "Config":
        primary = _env("GEMINI_MODEL", "gemini-3.5-flash-lite")
        fallbacks = _env("GEMINI_FALLBACKS", "gemini-flash-latest").split(",")
        models = []
        for m in [primary, *fallbacks]:
            m = m.strip().removeprefix("models/")
            if m and m not in models:
                models.append(m)
        return cls(
            api_key=_env("GEMINI_API_KEY") or _env("GOOGLE_API_KEY"),
            models=models,
            api_base=_env("GEMINI_API_BASE", "https://generativelanguage.googleapis.com/v1beta").rstrip("/"),
            max_tokens=_env_num("GEMINI_MAX_TOKENS", 2048, int),
            temperature=_env_num("GEMINI_TEMPERATURE", None, float),
            thinking=_env("GEMINI_THINKING_LEVEL"),
            retries=_env_num("GEMINI_RETRIES", 2, int),
            max_input_chars=_env_num("MAX_INPUT_CHARS", 12000, int),
            auto_on_copy=_env("AUTO_ON_COPY", "true").lower() not in ("0", "false", "no", "off"),
            hide_seconds=_env_num("OVERLAY_SECONDS", 0.0, float),
            font_size=_env_num("OVERLAY_FONT_SIZE", 15, int),
            color=_env("OVERLAY_COLOR", "#1677ff"),
            width=_env_num("OVERLAY_WIDTH", 460, int),
            hotkeys={
                "ask": _env("HOTKEY_ASK", "<ctrl>+<alt>+a"),
                "copy": _env("HOTKEY_COPY", "<ctrl>+<alt>+c"),
                "freeze": _env("HOTKEY_FREEZE", "<ctrl>+<alt>+f"),
                "hide": _env("HOTKEY_HIDE", "<ctrl>+<alt>+h"),
                "pause": _env("HOTKEY_PAUSE", "<ctrl>+<alt>+p"),
                "detail": _env("HOTKEY_DETAIL", "<ctrl>+<alt>+d"),
                "quit": _env("HOTKEY_QUIT", "<ctrl>+<alt>+q"),
            },
        )


# --------------------------------------------------------------------------- #
# Gemini client (streaming, retries, model fallback)
# --------------------------------------------------------------------------- #
CONCISE_PROMPT = (
    "You are a fast assistant whose answers appear in a small on-screen overlay. "
    "Reply in the same language as the user's text. Be accurate and direct: give the answer first, "
    "then at most two short sentences of explanation, only if useful. "
    "For multiple-choice questions (QCM), reply with only the correct option letter and/or value "
    "(for example: 'B' or 'B. Paris'), followed by at most one very short reason. "
    "Plain text only: no markdown, no headings, no tables. "
    "If code is requested, give only the essential lines. "
    "If you are not sure, say so briefly instead of guessing."
)
DETAILED_PROMPT = (
    "You are a precise assistant whose answers appear in a small on-screen overlay. "
    "Reply in the same language as the user's text. Give the answer first, then a clear explanation "
    "in at most 10 short lines or steps. Plain text only: no markdown, no headings, no tables. "
    "For multiple-choice questions (QCM), always prioritize brevity: give only the correct option "
    "letter and/or value, plus at most one short reason. "
    "If you are not sure, say so instead of guessing."
)


class GeminiError(Exception):
    def __init__(self, message: str, status: int | None = None, retryable: bool = False, skip_model: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.skip_model = skip_model


def _http_error(status: int, body: str, model: str) -> GeminiError:
    msg = body.strip()[:300]
    try:
        msg = json.loads(body)["error"]["message"]
    except Exception:
        pass
    low = msg.lower()
    if status == 400 and ("api key" in low or "api_key" in low):
        return GeminiError("Invalid API key. Check GEMINI_API_KEY in your .env file.", status)
    if status in (401, 403):
        return GeminiError(f"Gemini refused the key or request ({status}): {msg}", status)
    if status == 404:
        return GeminiError(f"Model '{model}' is not available: {msg}", status, skip_model=True)
    if status == 429:
        return GeminiError(f"Rate limit or quota reached for '{model}'. Wait a minute.", status, retryable=True)
    if status >= 500:
        return GeminiError(f"Gemini is busy ({status}).", status, retryable=True)
    return GeminiError(f"Gemini error {status}: {msg}", status)


class GeminiClient:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.session = requests.Session()  # keeps the connection open = faster next requests
        self._thinking_ok = True

    def _payload(self, question: str, detailed: bool) -> dict:
        gen = {"maxOutputTokens": self.cfg.max_tokens}
        if self.cfg.temperature is not None:
            gen["temperature"] = self.cfg.temperature
        if self.cfg.thinking and self._thinking_ok:
            gen["thinkingConfig"] = {"thinkingLevel": self.cfg.thinking}
        return {
            "systemInstruction": {"parts": [{"text": DETAILED_PROMPT if detailed else CONCISE_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": question}]}],
            "generationConfig": gen,
        }

    def _stream_once(self, model: str, question: str, detailed: bool):
        url = f"{self.cfg.api_base}/models/{model}:streamGenerateContent?alt=sse"
        try:
            resp = self.session.post(
                url,
                headers={"x-goog-api-key": self.cfg.api_key, "Content-Type": "application/json"},
                json=self._payload(question, detailed),
                stream=True,
                timeout=(6, 40),
            )
        except requests.RequestException as exc:
            raise GeminiError(f"Connection problem: {exc.__class__.__name__}", retryable=True) from exc

        with resp:
            if resp.status_code != 200:
                raise _http_error(resp.status_code, resp.text, model)
            got_text, finish = False, ""
            try:
                for raw in resp.iter_lines(chunk_size=None):
                    if not raw.startswith(b"data:"):
                        continue
                    data = json.loads(raw[5:].decode("utf-8").strip())  # decode as UTF-8 ourselves (accents, Arabic)
                    if "error" in data:
                        raise _http_error(int(data["error"].get("code", 500)), json.dumps(data), model)
                    reason = (data.get("promptFeedback") or {}).get("blockReason")
                    if reason:
                        raise GeminiError(f"Gemini blocked this request ({reason}).")
                    for cand in data.get("candidates", []):
                        for part in (cand.get("content") or {}).get("parts", []):
                            if part.get("thought"):
                                continue
                            text = part.get("text")
                            if text:
                                got_text = True
                                yield text
                        finish = cand.get("finishReason") or finish
            except requests.RequestException as exc:
                raise GeminiError(f"Connection lost: {exc.__class__.__name__}", retryable=True) from exc
            if not got_text:
                hint = " (raise GEMINI_MAX_TOKENS)" if finish == "MAX_TOKENS" else ""
                raise GeminiError(f"Gemini returned no text, finish reason: {finish or 'unknown'}{hint}.")

    def stream(self, question: str, cancel: threading.Event, detailed: bool = False):
        """Yield text chunks. Retries busy errors, then tries the next model."""
        last: GeminiError | None = None
        for model in self.cfg.models:
            for attempt in range(self.cfg.retries + 1):
                if cancel.is_set():
                    return
                started = False
                try:
                    for chunk in self._stream_once(model, question, detailed):
                        started = True
                        yield chunk
                        if cancel.is_set():
                            return
                    return
                except GeminiError as err:
                    last = err
                    log.info("model=%s attempt=%d status=%s %s", model, attempt + 1, err.status, err)
                    if started:
                        raise
                    if err.status == 400 and "thinking" in str(err).lower() and self._thinking_ok:
                        self._thinking_ok = False  # this model does not accept the option: retry without it
                        continue
                    if err.skip_model:
                        break
                    if err.retryable:
                        if attempt < self.cfg.retries and not cancel.wait(0.7 * (2 ** attempt)):
                            continue
                        break
                    raise
        raise last or GeminiError("No Gemini model available.")


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def clean_text(text: str) -> str:
    """The overlay cannot render markdown: remove the symbols."""
    text = text.replace("**", "").replace("`", "")
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)
    text = re.sub(r"(?m)^\s*[*\-]\s+", "• ", text)
    return text.strip()


def reading_seconds(text: str, fixed: float) -> float:
    return fixed if fixed > 0 else min(30.0, 4.0 + len(text) / 18.0)


# --------------------------------------------------------------------------- #
# Windows clipboard
# --------------------------------------------------------------------------- #
class Clipboard:
    CF_UNICODETEXT = 13

    def __init__(self):
        self.user32 = ctypes.windll.user32
        self.kernel32 = ctypes.windll.kernel32
        u, k = self.user32, self.kernel32
        u.OpenClipboard.argtypes, u.OpenClipboard.restype = [ctypes.c_void_p], ctypes.c_bool
        u.GetClipboardData.argtypes, u.GetClipboardData.restype = [ctypes.c_uint], ctypes.c_void_p
        u.CloseClipboard.argtypes, u.CloseClipboard.restype = [], ctypes.c_bool
        u.GetClipboardSequenceNumber.argtypes, u.GetClipboardSequenceNumber.restype = [], ctypes.c_uint
        k.GlobalLock.argtypes, k.GlobalLock.restype = [ctypes.c_void_p], ctypes.c_void_p
        k.GlobalUnlock.argtypes, k.GlobalUnlock.restype = [ctypes.c_void_p], ctypes.c_bool

    def sequence(self) -> int:
        try:
            return int(self.user32.GetClipboardSequenceNumber())
        except Exception:
            return 0

    def read(self) -> str:
        for _ in range(10):
            if not self.user32.OpenClipboard(None):
                time.sleep(0.03)
                continue
            try:
                handle = self.user32.GetClipboardData(self.CF_UNICODETEXT)
                if not handle:
                    return ""
                pointer = self.kernel32.GlobalLock(handle)
                if not pointer:
                    return ""
                try:
                    return ctypes.c_wchar_p(pointer).value or ""
                finally:
                    self.kernel32.GlobalUnlock(handle)
            finally:
                self.user32.CloseClipboard()
        return ""

    def wait_for_new_copy(self, before: int, timeout: float = 1.0) -> bool:
        """After Ctrl+C: wait until the clipboard really changed (faster than a fixed sleep)."""
        if before == 0:
            time.sleep(0.3)
            return True
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.sequence() != before:
                return True
            time.sleep(0.015)
        return False


# --------------------------------------------------------------------------- #
# Overlay window
# --------------------------------------------------------------------------- #
class Overlay:
    def __init__(self, root, cfg: Config):
        import tkinter as tk
        from tkinter import font as tkfont

        self.root, self.cfg = root, cfg
        self.visible = False
        self._hide_job = None

        root.overrideredirect(True)
        root.configure(bg="white")
        for attr, value in (("-topmost", True), ("-transparentcolor", "white")):
            try:
                root.attributes(attr, value)
            except tk.TclError:
                pass  # not supported on this platform
        self.label = tk.Label(
            root, text="", justify="left", anchor="nw", bg="white", fg=cfg.color,
            wraplength=cfg.width - 24, padx=12, pady=10,
            font=tkfont.Font(family="Segoe UI", size=cfg.font_size, weight="bold"),
        )
        self.label.pack(fill="both", expand=True)
        root.update_idletasks()
        self._click_through()
        root.withdraw()

    def _click_through(self) -> None:
        """Never take focus and let clicks pass through, so typing in your other app is not disturbed."""
        try:
            user32 = ctypes.windll.user32
            hwnd = user32.GetParent(self.root.winfo_id()) or self.root.winfo_id()
            style = user32.GetWindowLongW(hwnd, -20)
            # LAYERED | TRANSPARENT | TOOLWINDOW | NOACTIVATE
            user32.SetWindowLongW(hwnd, -20, style | 0x80000 | 0x20 | 0x80 | 0x08000000)
        except Exception:
            log.debug("click-through not applied", exc_info=True)

    def show(self, text: str, hide_after: float | None = None) -> None:
        self.label.configure(text=text)
        self.root.update_idletasks()
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        height = min(self.label.winfo_reqheight(), int(sh * 0.6))
        self.root.geometry(f"{self.cfg.width}x{height}+{sw - self.cfg.width - 20}+{sh - height - 70}")
        if not self.visible:
            self.root.deiconify()
            self._click_through()
            self.visible = True
        self._cancel_hide()
        if hide_after:
            self._hide_job = self.root.after(int(hide_after * 1000), self.hide)

    def hide(self) -> None:
        self._cancel_hide()
        self.root.withdraw()
        self.visible = False

    def _cancel_hide(self) -> None:
        if self._hide_job is not None:
            self.root.after_cancel(self._hide_job)
            self._hide_job = None


# --------------------------------------------------------------------------- #
# The assistant (hotkeys -> Gemini -> overlay)
# --------------------------------------------------------------------------- #
class Assistant:
    def __init__(self, root, cfg: Config, client: GeminiClient, clipboard: Clipboard):
        self.root, self.cfg, self.client, self.clip = root, cfg, client, clipboard
        self.overlay = Overlay(root, cfg)
        self.ui: queue.Queue = queue.Queue()  # worker threads never touch Tk directly
        self.auto = cfg.auto_on_copy
        self.detailed = False
        self.answer = ""
        self.frozen = False
        self._gen = 0
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._last = ("", 0.0)
        root.after(40, self._pump)

    # ---- UI thread -------------------------------------------------------
    def _pump(self) -> None:
        msgs = []
        while True:
            try:
                msgs.append(self.ui.get_nowait())
            except queue.Empty:
                break
        last_text = done = None
        for msg in msgs:
            kind = msg[0]
            if kind == "text" and msg[1] == self._gen:
                last_text = msg
            elif kind == "done" and msg[1] == self._gen:
                done = msg
            elif kind == "toast":
                self.overlay.show(msg[1], hide_after=msg[2])
            elif kind == "hide":
                if self.frozen and self.answer:
                    if self.overlay.visible:
                        self.overlay.hide()
                    else:
                        self.overlay.show(self.answer)
                else:
                    self._cancel.set()
                    self.overlay.hide()
            elif kind == "freeze":
                if self.answer:
                    self.frozen = True
                    self.overlay.show(self.answer)
                else:
                    self.toast("There is no AI answer to freeze.", 2)
            elif kind == "new_prompt":
                self.answer = ""
                self.frozen = False
                self.overlay.hide()
            elif kind == "copy":
                if self.answer:
                    self.root.clipboard_clear()
                    self.root.clipboard_append(self.answer)
                    self.toast("AI answer copied.", 2)
                else:
                    self.toast("There is no AI answer to copy.", 2)
            elif kind == "quit":
                self.root.quit()
                return
        if done:
            self.answer = done[2]
            hide_after = None if self.frozen else reading_seconds(done[2], self.cfg.hide_seconds)
            self.overlay.show(done[2], hide_after=hide_after)
        elif last_text:
            self.answer = last_text[2]
            self.overlay.show(last_text[2])
        self.root.after(40, self._pump)

    # ---- called from hotkey threads ---------------------------------------
    def toast(self, text: str, seconds: float = 2.0) -> None:
        self.ui.put(("toast", text, seconds))

    def on_copy_key(self) -> None:
        if not self.auto:
            return
        before = self.clip.sequence()
        threading.Thread(target=self._after_copy, args=(before,), daemon=True).start()

    def _after_copy(self, before: int) -> None:
        if self.clip.wait_for_new_copy(before):
            self.ask(self.clip.read())

    def ask_clipboard(self) -> None:
        threading.Thread(target=lambda: self.ask(self.clip.read()), daemon=True).start()

    def copy_answer(self) -> None:
        self.ui.put(("copy",))

    def freeze_answer(self) -> None:
        self.ui.put(("freeze",))

    def hide(self) -> None:
        self.ui.put(("hide",))

    def toggle_pause(self) -> None:
        self.auto = not self.auto
        self.toast("Auto-send on Ctrl+C: " + ("ON" if self.auto else "PAUSED"))

    def toggle_detail(self) -> None:
        self.detailed = not self.detailed
        self.toast("Answers: " + ("DETAILED" if self.detailed else "SHORT"))

    def quit(self) -> None:
        self._cancel.set()
        self.ui.put(("quit",))

    # ---- asking Gemini ---------------------------------------------------
    def ask(self, question: str) -> None:
        question = (question or "").strip()
        if not question:
            self.toast("Nothing to send: the clipboard has no text.")
            return
        question = question[: self.cfg.max_input_chars]
        now = time.monotonic()
        if question == self._last[0] and now - self._last[1] < 1.5:
            return  # double trigger of the same copy
        self._last = (question, now)
        with self._lock:
            self._cancel.set()  # stop the previous answer
            self._cancel = threading.Event()
            self._gen += 1
            gen, cancel = self._gen, self._cancel
        self.ui.put(("new_prompt",))
        log.info("question sent (%d chars)", len(question))
        threading.Thread(target=self._run, args=(gen, cancel, question, self.detailed), daemon=True).start()

    def _run(self, gen: int, cancel: threading.Event, question: str, detailed: bool) -> None:
        self.ui.put(("text", gen, "…"))  # instant feedback
        buf, last_push = "", 0.0
        try:
            for chunk in self.client.stream(question, cancel, detailed):
                buf += chunk
                if time.monotonic() - last_push > 0.06:
                    self.ui.put(("text", gen, clean_text(buf)))
                    last_push = time.monotonic()
            if cancel.is_set():
                return
            self.ui.put(("done", gen, clean_text(buf)))
        except GeminiError as err:
            self.ui.put(("done", gen, "⚠ " + str(err)))
        except Exception as exc:  # never let a bug kill the assistant
            log.exception("unexpected error")
            self.ui.put(("done", gen, f"⚠ Unexpected error: {exc}"))


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #
def setup_logging() -> None:
    handler = RotatingFileHandler(APP_DIR / "assistant.log", maxBytes=300_000, backupCount=1, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler])  # never logs your keystrokes or your texts


def run_test(cfg: Config, question: str) -> int:
    if not cfg.api_key:
        print("GEMINI_API_KEY is missing. Put it in the .env file next to this script.")
        return 2
    print("Models:", " -> ".join(cfg.models))
    client, start, first = GeminiClient(cfg), time.monotonic(), None
    try:
        for chunk in client.stream(question, threading.Event()):
            first = first or time.monotonic() - start
            sys.stdout.buffer.write(chunk.encode("utf-8", "replace"))
            sys.stdout.flush()
    except GeminiError as err:
        print(f"\nERROR: {err}")
        return 1
    print(f"\n\nOK - first words after {first:.1f}s, total {time.monotonic() - start:.1f}s")
    return 0


def run_gui(cfg: Config) -> None:
    import tkinter as tk
    from pynput import keyboard

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on high-DPI screens
    except Exception:
        pass

    root = tk.Tk()
    assistant = Assistant(root, cfg, GeminiClient(cfg), Clipboard())

    held: set = set()
    ctrl = {keyboard.Key.ctrl, keyboard.Key.ctrl_l, keyboard.Key.ctrl_r}
    alt = {keyboard.Key.alt, keyboard.Key.alt_l, keyboard.Key.alt_r, keyboard.Key.alt_gr}

    def is_c(key) -> bool:
        return getattr(key, "vk", None) == 0x43 or getattr(key, "char", None) in ("c", "C", "\x03")

    def on_press(key):
        if key in ctrl:
            held.add("ctrl")
        elif key in alt:
            held.add("alt")
        elif is_c(key):
            if "ctrl" in held and "alt" not in held and "c" not in held:
                assistant.on_copy_key()
            held.add("c")

    def on_release(key):
        if key in ctrl:
            held.discard("ctrl")
        elif key in alt:
            held.discard("alt")
        elif is_c(key):
            held.discard("c")

    keyboard.Listener(on_press=on_press, on_release=on_release, daemon=True).start()
    hk = cfg.hotkeys
    keyboard.GlobalHotKeys({
        hk["ask"]: assistant.ask_clipboard,
        hk["copy"]: assistant.copy_answer,
        hk["freeze"]: assistant.freeze_answer,
        hk["hide"]: assistant.hide,
        hk["pause"]: assistant.toggle_pause,
        hk["detail"]: assistant.toggle_detail,
        hk["quit"]: assistant.quit,
    }).start()

    if cfg.api_key:
        assistant.toast("Gemini assistant ready. Copy text with Ctrl+C.", 3)
    else:
        assistant.toast("GEMINI_API_KEY is missing: add it to the .env file, then restart.", 8)
    print("Gemini assistant running. Ctrl+C sends copied text. Quit: " + hk["quit"])
    root.mainloop()


def main() -> int:
    parser = argparse.ArgumentParser(description="Gemini floating assistant")
    parser.add_argument("--test", nargs="?", const="Say hello in one short sentence.", metavar="QUESTION",
                        help="ask one question in the terminal to check your key and model")
    args = parser.parse_args()

    load_dotenv(APP_DIR / ".env")
    setup_logging()
    cfg = Config.from_env()
    if args.test is not None:
        return run_test(cfg, args.test)
    if os.name != "nt":
        print("The overlay uses Windows features. Use --test to check the Gemini connection on this system.")
        return 1
    run_gui(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())

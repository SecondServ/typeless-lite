"""
Lite Typeless — 按住热键说话，松开后自动转写、润色，并粘贴到当前光标处。

用法：
    python dictate.py               # 常驻运行，按住热键（默认右 Ctrl）说话
    python dictate.py --file a.wav  # 不用麦克风，直接拿一个 wav 文件测试转写+润色和延迟

低延迟设计：
  1. 麦克风常开，只在按住热键时保存音频，省掉每次开麦的 100–300ms，并保留按键前 0.3 秒的“预录”，第一个字不会被吃掉
  2. 默认用 Groq（Whisper turbo + 高速 LLM），一个 API key 搞定两步
  3. HTTP 连接预热并定时保活，省掉每次的 TLS 握手
  4. 很短的句子直接跳过 LLM；LLM 出错或输出异常时自动退回原始转写，不会卡住
"""
import argparse
import collections
import concurrent.futures
import contextlib
import difflib
import io
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import httpx
import numpy as np
from openai import OpenAI

WIN, MAC = sys.platform == "win32", sys.platform == "darwin"

# 放 config.json、.env、词表、历史记录的文件夹。
# Windows 打包后 = exe 所在的文件夹；Mac 打包后 = ~/Library/Application Support/LiteTypeless（.app 里面不能写文件）
FROZEN = getattr(sys, "frozen", False)
if FROZEN and MAC:
    BASE = Path.home() / "Library" / "Application Support" / "LiteTypeless"
    BASE.mkdir(parents=True, exist_ok=True)
else:
    BASE = Path(sys.executable).parent if FROZEN else Path(__file__).resolve().parent
BUNDLE = Path(getattr(sys, "_MEIPASS", BASE))  # 打包时附带的默认文件
EDITABLE = ["prompt.txt", "prompt_smooth.txt", "prompt_translate.txt", "prompt_edit.txt", "dictionary.txt", "README.md"]
BLOCK = 512  # 每块音频的采样数（16kHz 下约 32ms）

# Whisper 在静音或噪音上常见的“幻觉”输出，直接丢弃
HALLUCINATIONS = [
    "谢谢观看", "感谢观看", "请不吝点赞", "字幕由", "字幕提供",
    "Amara.org", "明镜与点点", "Thank you for watching", "Thanks for watching",
]


# ---------------------------------------------------------------- 配置
def load_env(path: Path):
    """读取 .env（KEY=VALUE 格式），不覆盖已有的环境变量。"""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


DEFAULTS = {
    "hotkey": "cmd_r" if sys.platform == "darwin" else "ctrl_r",  # Mac 默认右 Command，Windows 默认右 Ctrl
    "base_url": "https://api.groq.com/openai/v1",
    "api_key_env": "GROQ_API_KEY",
    "stt_model": "whisper-large-v3",
    # 同时用第二个模型再转写一遍（并行，不增加等待），润色时两份对照着取更合理的说法。
    # large-v3 中文准，turbo 句子里夹的英文常常更准。改成 null 就只用一个模型
    "stt_second_model": "whisper-large-v3-turbo",
    # 润色模型的免费额度用完时临时换用的模型（额度是分开算的）
    "llm_fallback_model": "openai/gpt-oss-20b",
    "llm_fallback_extra": {"reasoning_effort": "low"},
    "stt_language": None,
    "llm_enabled": True,
    "polish_style": "smooth",  # smooth = 捋顺表达（理解意思后重新组织）；verbatim = 保留原话（只纠错、去口头禅）
    "llm_model": "qwen/qwen3.8-27b",
    "llm_extra": {"reasoning_effort": "none"},  # 传给 LLM 的额外参数；关掉“思考”才快
    "input_device": None,  # 麦克风：None=自动；或写设备名的一部分，如 "USB PnP"；或编号（python dictate.py --mics 查看）
    "skip_llm_under_chars": 4,
    "keep_mic_open": True,
    "sample_rate": 16000,
    "preroll_ms": 300,
    "tail_ms": 120,
    "min_duration_sec": 0.3,
    "silence_rms": 100,
    "beep": True,
    "mute_others": True,  # 录音时把其他程序静音，录完恢复
    "restore_clipboard": True,
    "translate_to": "English",  # “热键 + Shift”翻译成什么语言
    "learn": True,  # 从你粘贴后的手动修改里自动学习
}


def load_config() -> dict:
    cfg = dict(DEFAULTS)
    p = BASE / "config.json"
    if p.exists():
        cfg.update(json.loads(p.read_text(encoding="utf-8")))
    return cfg


def load_dictionary() -> list[str]:
    p = BASE / "dictionary.txt"
    if not p.exists():
        return []
    words = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            words.append(line)
    return words


def load_prompt(dictionary: list[str], name: str = "prompt.txt") -> str:
    text = (BASE / name).read_text(encoding="utf-8")
    return text.replace("{dictionary}", "、".join(dictionary) if dictionary else "（无）")


# ---------------------------------------------------------------- 音频
def to_wav(pcm: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.astype(np.int16).tobytes())
    return buf.getvalue()


def read_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1).astype(np.int16)
    return data, sr


def rms(pcm: np.ndarray) -> float:
    if pcm.size == 0:
        return 0.0
    return float(math.sqrt(np.mean(pcm.astype(np.float64) ** 2)))


def list_inputs(sd):
    """所有输入设备。Windows 上只列 MME 的（MME 会自动转换采样率，兼容性最好）。"""
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and (not WIN or d["hostapi"] == 0) and "Mapper" not in d["name"]:
            out.append((i, d["name"]))
    return out


def probe(sd, device, sr, seconds=0.4):
    """试开一个麦克风，返回 (是否真的有数据, 音量 RMS)。有些设备能打开但永远不给数据（比如没开的摄像头麦克风）。"""
    got = []
    try:
        with sd.InputStream(device=device, samplerate=sr, channels=1, dtype="int16",
                            blocksize=BLOCK, callback=lambda d, *a: got.append(d[:, 0].copy())):
            time.sleep(seconds)
    except Exception:
        return False, 0.0
    if not got:
        return False, 0.0
    return True, rms(np.concatenate(got))


MISSING = False  # pick_device 的返回值：你选的麦克风现在没插着


def pick_device(sd, want, sr):
    """按 config 的 input_device 选麦克风；没配置（自动）就用系统默认，默认的没声音就自动换一个能用的。
    你选了某个麦克风、但它现在没插着：不换别的，返回 MISSING，等它插回来自动连上。"""
    inputs = list_inputs(sd)
    if want is not None:
        for i, name in inputs:
            if want == i or (isinstance(want, str) and want.lower() in name.lower()):
                return i, name
        return MISSING, f"{want}（没连接，插回来会自动连上）"
    try:
        default = sd.query_devices(kind="input")
    except Exception:  # 一个麦克风都没有（比如刚拔掉），等插上再说
        print("[警告] 现在没有可用的麦克风")
        return None, "（没有麦克风）"
    ok, level = probe(sd, None, sr)
    if ok and level > 1:
        return None, default["name"]
    print(f"[警告] 系统默认麦克风「{default['name']}」没有声音，自动换一个…")
    # 蓝牙耳机的麦克风会把耳机切到通话模式（音质变差），放到最后再试
    for i, name in sorted(inputs, key=lambda x: ("Headset" in x[1], x[0])):
        ok, level = probe(sd, i, sr)
        if ok and level > 1:
            return i, name
    print("[警告] 找不到有声音的麦克风，先用系统默认。请在设置窗口里换一个。")
    return None, default["name"]


def input_count() -> int:
    """现在有几个音频设备（实时的，插拔后马上变）。用来发现麦克风插拔。
    Mac 上不能只靠“麦克风没数据了”：USB 麦克风拔掉后，系统会继续送全是 0 的静音数据，看起来一切正常，
    结果拔掉再插回来也不会重新连接。所以直接问系统（CoreAudio）现在有几个音频设备。"""
    import ctypes

    if WIN:
        return ctypes.windll.winmm.waveInGetNumDevs()
    if MAC:
        try:
            ca = ctypes.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
            # kAudioHardwarePropertyDevices ('dev#')，全局范围（'glob'），主元素（0）
            addr = (ctypes.c_uint32 * 3)(0x64657623, 0x676C6F62, 0)
            size = ctypes.c_uint32(0)
            if ca.AudioObjectGetPropertyDataSize(1, addr, 0, None, ctypes.byref(size)) == 0:  # 1 = 系统对象
                return size.value // 4  # 每个设备 ID 4 字节
        except Exception:
            pass
    return 0


class Recorder:
    """麦克风常开 + 预录环形缓冲。麦克风被拔掉/插回时会自动重新连接。"""

    def __init__(self, sr: int, preroll_ms: int, keep_open: bool, device=None):
        import sounddevice as sd

        self.sd = sd
        self.sr = sr
        self.keep_open = keep_open
        self.want = device  # 你选的麦克风（None = 自动）
        self.on_change = None  # 换了麦克风时通知界面
        self.level = 0.0  # 最近一块音频的音量，给界面画音量条/波形用
        self.device, self.device_name = pick_device(sd, device, sr)
        print(f"麦克风：{self.device_name}")
        n = max(1, int(sr * preroll_ms / 1000 / BLOCK) + 1)
        self.preroll = collections.deque(maxlen=n)
        self.frames: list[np.ndarray] = []
        self.recording = False
        self.pending: Path | None = None  # 这段录音正在写入的硬盘文件
        self.last_pending: Path | None = None  # 刚录完的那段的文件（处理完才删）
        self.written = 0  # 已经写进文件的块数
        self.lock = threading.Lock()
        self.dev_lock = threading.Lock()  # 换设备时别同时干别的
        self.stream = None
        self.last_cb = time.time()  # 上一次收到声音数据的时间
        if keep_open:
            try:
                self._open()
            except Exception as e:  # 启动时没有能用的麦克风：先不开，等插上后自动连
                print(f"[麦克风打不开，插上后会自动连接] {e}")
        threading.Thread(target=self._watch, daemon=True).start()
        threading.Thread(target=self._spool, daemon=True).start()

    def _flush(self):
        """把还没写进硬盘的录音追加到 pending 文件。"""
        with self.lock:
            path, new = self.pending, self.frames[self.written:]
            self.written = len(self.frames)
        if path and new:
            try:
                with open(path, "ab") as f:
                    f.write(np.concatenate(new).astype(np.int16).tobytes())
            except Exception as e:
                print(f"[录音写入硬盘失败，不影响这次使用] {e}")

    def _spool(self):
        while True:
            time.sleep(0.5)
            if self.recording:
                self._flush()

    def _open(self):
        if self.device is MISSING:
            return
        self.stream = self.sd.InputStream(
            device=self.device, samplerate=self.sr, channels=1, dtype="int16",
            blocksize=BLOCK, latency="low", callback=self._cb,
        )
        self.stream.start()
        self.last_cb = time.time()

    def _reopen(self, want, why: str = ""):
        """关掉麦克风，让音频库重新扫描一遍设备（插拔过的设备编号会变，不重新扫描就认不到），
        再按你的设置挑一个打开。"""
        with self.dev_lock:
            if self.stream is not None:
                try:
                    self.stream.stop()
                    self.stream.close()
                except Exception:
                    pass
                self.stream = None
            try:
                self.sd._terminate()
                self.sd._initialize()
            except Exception as e:
                print(f"[重新扫描麦克风失败] {e}")
            self.device, self.device_name = pick_device(self.sd, want, self.sr)
            with self.lock:
                self.preroll.clear()
            if self.keep_open:
                try:
                    self._open()
                except Exception as e:
                    print(f"[麦克风打不开] {e}")
        print(f"麦克风：{self.device_name}" + (f"（{why}）" if why else ""))
        if self.on_change:
            self.on_change()

    def set_device(self, want):
        """运行中换麦克风（want=None 表示自动选择）。"""
        self.want = want
        self._reopen(want)

    def is_wanted(self) -> bool:
        return self.want is None or (isinstance(self.want, str) and self.want.lower() in self.device_name.lower())

    def _watch(self):
        """每 2 秒看一眼：设备插拔了、麦克风没声音数据了（被拔走了），就重新连接。只在没录音时做。"""
        count, last_try, plugged_at = input_count(), time.time(), 0.0
        while True:
            time.sleep(2)
            try:  # 出任何错都不能让这个线程停掉，不然就再也发现不了插拔
                if self.recording or not self.keep_open:
                    continue
                now = input_count()
                if now != count:
                    count, last_try, plugged_at = now, time.time(), time.time()
                    self._reopen(self.want, "设备插拔了，重新连接")
                elif time.time() - last_try < 10 or self.device is MISSING:  # 刚重连过 / 在等你插回麦克风
                    continue
                elif self.stream is None or time.time() - self.last_cb > 2:
                    last_try = time.time()
                    self._reopen(self.want, "麦克风没有数据了，重新连接")
                elif not self.is_wanted() and (not WIN or time.time() - plugged_at < 60):
                    # 你选的麦克风现在不在，暂时用着别的，每 10 秒看看它回来没有。
                    # Windows：只在插拔后的 1 分钟内这样做（刚插上时设备可能还没准备好）；Mac：一直这样做
                    last_try = time.time()
                    self._reopen(self.want, "看看你选的麦克风回来没有")
            except Exception as e:
                print(f"[麦克风检查出错，2 秒后再试] {e}")

    def _cb(self, indata, frames, t, status):
        self.last_cb = time.time()
        chunk = indata[:, 0].copy()
        self.level = rms(chunk)
        with self.lock:
            if self.recording:
                self.frames.append(chunk)
            else:
                self.preroll.append(chunk)

    def start(self):
        if not self.keep_open:
            self._open()
        PENDING.mkdir(exist_ok=True)
        with self.lock:
            self.frames = list(self.preroll)
            self.preroll.clear()
            self.recording = True
            self.pending, self.written = PENDING / f"{time.strftime('%Y%m%d-%H%M%S')}-{self.sr}.pcm", 0

    def stop(self) -> np.ndarray:
        self._flush()
        with self.lock:
            self.recording = False
            frames, self.frames = self.frames, []
            self.last_pending, self.pending = self.pending, None
        if not self.keep_open and self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        if not frames:
            return np.zeros(0, dtype=np.int16)
        return np.concatenate(frames)


def show_mics():
    import sounddevice as sd

    print("默认：", sd.query_devices(kind="input")["name"])
    for i, name in list_inputs(sd):
        ok, level = probe(sd, i, 16000, 0.6)
        state = f"音量 {level:7.1f}" if ok else "没有数据（不可用）"
        print(f"  [{i:2}] {name:40}  {state}")
    print('在 config.json 里设置 "input_device": "设备名的一部分" 或编号来固定使用某个麦克风。')


# ---------------------------------------------------------------- 自动学习
class Learned:
    """从你的手动修改里学到的词：“听错的写法 → 正确写法”，存在 learned.json。

    学到的正确写法会加进 Whisper 的提示词（让它更容易听对），
    整条“错 → 对”会告诉语言模型（Whisper 再听错时，它知道该改成什么）。
    """

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        try:
            self.items: list[dict] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        except Exception:
            self.items = []

    def save(self):
        self.path.write_text(json.dumps(self.items, ensure_ascii=False, indent=2), encoding="utf-8")

    def add(self, wrong: str, right: str):
        with self.lock:
            for it in self.items:
                if it["wrong"] == wrong and it["right"] == right:
                    it["count"] += 1
                    break
            else:
                self.items.append({"wrong": wrong, "right": right, "count": 1})
            self.save()

    def undo(self, wrong: str, right: str):
        """撤回一次 add：次数减 1，减到 0 就删掉。"""
        with self.lock:
            for it in self.items:
                if it["wrong"] == wrong and it["right"] == right:
                    it["count"] -= 1
            self.items = [it for it in self.items if it["count"] > 0]
            self.save()

    def remove(self, wrong: str, right: str):
        with self.lock:
            self.items = [it for it in self.items if not (it["wrong"] == wrong and it["right"] == right)]
            self.save()

    def terms(self) -> list[str]:
        return list(dict.fromkeys(it["right"] for it in reversed(self.items)))

    def hint_text(self) -> str:
        if not self.items:
            return ""
        pairs = "；".join(f"“{it['wrong']}”→“{it['right']}”" for it in self.items[-40:])
        return ("\n\n用户以前手动纠正过下面这些识别错误。遇到发音相近、且上下文说得通的地方，照此纠正；"
                f"上下文明显是在说别的东西时不要改：{pairs}")


TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_'./+-]*|\s+|.", re.S)  # 英文按单词切，中文按字切


def is_cjk(text: str) -> bool:
    return any("一" <= ch <= "鿿" for ch in text)


def norm_text(t: str) -> str:
    """统一换行和特殊空格（有些输入框会把空格换成不换行空格）。"""
    return t.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ").replace("\u200b", "")


def squash(t: str) -> str:
    """去掉所有空白，用来判断“我们粘贴的那段还在不在输入框里”。"""
    return re.sub(r"\s+", "", norm_text(t))


def find_corrections(inserted: str, before: str, after: str) -> list[tuple[str, str]]:
    """比较输入框里“粘贴后”和“你改过之后”的文字，找出你在我们输入的那段里替换掉的词。

    只算“替换”（把 A 改成 B）；单纯删字、加字不算。一次改动超过 3 处，多半是在重写，不是纠错，忽略。
    """
    inserted, before, after = norm_text(inserted), norm_text(before), norm_text(after)
    if before == after:
        return []
    start = before.rfind(inserted)
    if start < 0 and squash(inserted) not in squash(before):  # 我们粘贴的那段根本不在输入框里
        return []
    # 只是空格/换行格式变了、精确位置找不到时，就看整个输入框（下面“最多 3 处、改动不大”的限制照样有效）
    start, end = (start, start + len(inserted)) if start >= 0 else (0, len(before))
    a, b = TOKEN.findall(before), TOKEN.findall(after)
    pos = [0]
    for tok in a:
        pos.append(pos[-1] + len(tok))
    ops = [op for op in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
           if op[0] != "equal" and pos[op[1]] >= start and pos[op[2]] <= end]
    changed = sum(max(pos[i2] - pos[i1], len("".join(b[j1:j2]))) for _, i1, i2, j1, j2 in ops)
    if len(ops) > 3 or changed > max(len(inserted) * 0.4, 12):
        return []
    out = []
    for tag, i1, i2, j1, j2 in ops:
        if tag != "replace":
            continue
        # 中文改动很短时（“条例”→“条理”、“字体”→“自启”），往前带上最多 2 个没改的字，
        # 学到的是“开机字体 → 开机自启”这样有上下文的词，而不是把所有“字体”都改掉
        for _ in range(2):
            if (is_cjk("".join(b[j1:j2])) and len("".join(a[i1:i2]).strip()) < 4
                    and i1 > 0 and j1 > 0 and is_cjk(a[i1 - 1]) and a[i1 - 1] == b[j1 - 1]):
                i1, j1 = i1 - 1, j1 - 1
        wrong, right = "".join(a[i1:i2]).strip(), "".join(b[j1:j2]).strip()
        if not wrong or not right or wrong == right or len(wrong) > 20 or len(right) > 20:
            continue
        if not re.search(r"[\w一-鿿]", right):  # 只改了标点
            continue
        if re.fullmatch(r"[A-Za-z]", wrong) or re.fullmatch(r"[A-Za-z]", right):  # 单个字母：多半是打字打到一半
            continue
        out.append((wrong, right))
    return out


def focus_session():
    """在后台线程里读输入框之前先进入它：Windows 的 UI Automation 要求每个线程单独初始化。"""
    if WIN:
        import uiautomation as auto

        return auto.UIAutomationInitializerInThread()
    return contextlib.nullcontext()


def ax_get(el, attr: str):
    """Mac：读一个界面元素的属性，读不到返回 None。"""
    from ApplicationServices import AXUIElementCopyAttributeValue

    err, v = AXUIElementCopyAttributeValue(el, attr, None)
    return v if err == 0 else None


_ax_enabled: set = set()


def focused_control():
    """当前有键盘焦点的界面元素（输入框等）。"""
    if WIN:
        import uiautomation as auto

        return auto.GetFocusedControl()
    if MAC:
        from AppKit import NSWorkspace
        from ApplicationServices import AXUIElementCreateApplication, AXUIElementCreateSystemWide, \
            AXUIElementSetAttributeValue

        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        if app and app.processIdentifier() not in _ax_enabled:
            # Chrome、Slack、Claude 这类 Electron 程序默认不对外公开输入框内容，打开一下
            _ax_enabled.add(app.processIdentifier())
            AXUIElementSetAttributeValue(AXUIElementCreateApplication(app.processIdentifier()),
                                         "AXManualAccessibility", True)
        return ax_get(AXUIElementCreateSystemWide(), "AXFocusedUIElement")
    return None


def uia_text(ctrl) -> str | None:
    """读一个输入框里的全部文字；读不到（或是密码框）返回 None。"""
    if MAC:
        try:
            if ctrl is None or ax_get(ctrl, "AXSubrole") == "AXSecureTextField":
                return None
            v = ax_get(ctrl, "AXValue")
            return str(v) if isinstance(v, str) else None
        except Exception:
            return None
    import uiautomation as auto

    try:
        if ctrl is None or ctrl.IsPassword:
            return None
        tp = ctrl.GetPattern(auto.PatternId.TextPattern)
        if tp:
            return tp.DocumentRange.GetText(-1)
        vp = ctrl.GetPattern(auto.PatternId.ValuePattern)
        if vp:
            return vp.Value
    except Exception:
        return None
    return None


def selected_text() -> str:
    """读当前选中的文字：先直接从输入框读，不行再模拟复制（Ctrl+C / Cmd+C，之后恢复剪贴板）。"""
    try:
        with focus_session():
            c = focused_control()
            if MAC and c is not None:
                text = ax_get(c, "AXSelectedText")
                if isinstance(text, str) and text.strip():
                    return str(text)
            elif WIN and c is not None:
                import uiautomation as auto

                tp = c.GetPattern(auto.PatternId.TextPattern)
                if tp:
                    text = "".join(r.GetText(-1) for r in tp.GetSelection())
                    if text.strip():
                        return text
    except Exception:
        pass
    import pyperclip
    from pynput.keyboard import Controller, Key

    old = pyperclip.paste()
    marker = f"__lite_typeless_{time.time()}__"
    pyperclip.copy(marker)
    kb = Controller()
    with kb.pressed(Key.cmd if MAC else Key.ctrl):
        kb.press("c")
        kb.release("c")
    cur = marker
    for _ in range(15):
        time.sleep(0.03)
        cur = pyperclip.paste()
        if cur != marker:
            break
    pyperclip.copy(old)
    return "" if cur == marker else cur


class Learner:
    """粘贴之后的 2 分钟里，每 1.5 秒看一眼那个输入框。你手动改了我们输入的文字、
    并且停手了，就比较前后差别，把“错 → 对”记下来。只在本机读，不会上传输入框的内容。"""

    POLL, WATCH_SEC = 0.4, 120
    SETTLE = 3  # 连续几次（约 1.2 秒）没变化，算你改完了

    def __init__(self, learned: Learned, on_learn):
        self.learned, self.on_learn = learned, on_learn
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self.run, daemon=True).start()

    def pasted(self, text: str):
        self.q.put(text)

    def run(self):
        with focus_session():
            watch = None
            while True:
                try:
                    text = self.q.get(timeout=self.POLL)
                except queue.Empty:
                    text = None
                if watch:
                    try:
                        watch = self.check(watch)
                    except Exception:
                        watch = None
                if text is not None:
                    time.sleep(0.3)  # 等粘贴生效
                    try:
                        ctrl = focused_control()
                        snap = uia_text(ctrl)
                    except Exception:
                        snap = None
                    watch = None
                    if snap is None:
                        print("[学习] 这个程序的输入框读不到，这次不学")
                    elif squash(text) not in squash(snap):
                        print("[学习] 输入框里没找到刚粘贴的文字，这次不学")
                    else:
                        watch = {"ctrl": ctrl, "inserted": text, "base": snap, "last": snap, "stable": 0,
                                 "learned_at": snap, "mine": [], "until": time.time() + self.WATCH_SEC}
                if watch and time.time() > watch["until"]:
                    watch = None

    def check(self, w: dict):
        now = uia_text(w["ctrl"])
        if now is None:
            return None
        if now != w["last"]:
            # 输入框一下子清空了（或少了一大半）：多半是你改完按了发送（微信、Claude 等聊天软件）。
            # 用发送前最后看到的文字来学——前提是那时你已经停手了一下，不是打字打到一半
            if len(now.strip()) < len(w["last"].strip()) * 0.5:
                if w["stable"] >= 1 and w["last"] != w["learned_at"]:
                    self.learn(w, w["last"])
                return None
            w["last"], w["stable"] = now, 0  # 你还在改，等停下来再看
            return w
        w["stable"] += 1
        if w["stable"] < self.SETTLE or now == w["learned_at"]:
            return w
        self.learn(w, now)
        return w

    def learn(self, w: dict, after: str):
        """总是拿“刚粘贴时”的文字和现在比。你分几次改（先打 T，停一下，再打 Tour…），
        前面中途学到的会被撤回，只记最后改成的样子。"""
        w["learned_at"] = after
        found = find_corrections(w["inserted"], w["base"], after)
        if found == w["mine"]:
            return
        for wrong, right in w["mine"]:
            self.learned.undo(wrong, right)
            print(f"[撤回] {wrong} → {right}（你又接着改了）")
        if not found:
            print("[学习] 看到了改动，但不像是纠正认错的词（改得太多或只改了标点），不学")
        for wrong, right in found:
            self.learned.add(wrong, right)
            print(f"[学会了] {wrong} → {right}")
            self.on_learn(wrong, right)
        w["mine"] = found


# ---------------------------------------------------------------- 转写 + 润色
FILLERS = re.compile(r"[\W_]|嗯|呃|啊|哦|um|uh|那个|就是|然后|其实|比如说", re.I)
TWO_TRANSCRIPTS = ("\n\n这次给你同一段录音的两份转写：<a> 是主转写（中文更准），<b> 是另一个模型的转写（夹在中文里的英文常常更准）。"
                   "以 <a> 为底稿整理；遇到 <a> 里读起来不通、而 <b> 在同一位置的说法更合理的词句（尤其是英文单词），采用 <b> 的说法。"
                   "两份说的是同一段话，不要把两份内容拼在一起或重复。")
KEEP_ALL = ("\n\n特别注意：上一次整理时你删掉了一整段内容。这次每一句都必须保留，"
            "包括你觉得重复、相似或像是改口的段落——宁可重复，也不能漏。")


KEEP_POINTS = ("\n\n特别注意：上一次整理时你漏掉了内容。这次说话者提到的每一个要点、细节、名字、英文词和数字都必须保留，"
              "只合并真正重复的话，不要压缩成摘要。")


def lost_points(raw: str, out: str) -> str:
    """“捋顺”模式的漏内容检查：返回一句说明（有问题）或空字符串（没问题）。
    1) 长度缩水到原文（去掉口头禅后）的四成以下；2) 原文里的英文词、数字有三成以上在结果里找不到。"""
    core = FILLERS.sub("", raw)
    if len(core) >= 60 and len(FILLERS.sub("", out)) < len(core) * 0.4:
        return f"原文 {len(core)} 字，整理后只剩 {len(FILLERS.sub('', out))} 字"
    terms = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9+.-]{1,}|\d+", raw)} - {"um", "uh"}
    missing = sorted(w for w in terms if w not in out.lower())
    if len(terms) >= 4 and len(missing) > len(terms) * 0.3:
        return "这些词不见了：" + "、".join(missing)
    return ""


def missing_span(raw: str, out: str, limit: int = 30) -> str:
    """原文中在结果里找不到的最长连续一段（忽略标点和口头禅）。超过 limit 个字就返回它，否则返回空。"""
    a, b = FILLERS.sub("", raw).lower(), FILLERS.sub("", out).lower()
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    worst = max((a[i1:i2] for op, i1, i2, _, _ in sm.get_opcodes() if op in ("delete", "replace")),
                key=len, default="")
    return worst if len(worst) > limit else ""


def est_tokens(text: str) -> int:
    """粗估 Whisper 的 token 数：英文大约 3.5 个字母 1 个，中文和符号大约 1 个字 1.5 个（宁可估多）。"""
    ascii_n = sum(1 for c in text if c.isascii())
    return int(ascii_n / 3.5 + (len(text) - ascii_n) * 1.5) + 1


class Pipeline:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        key = os.environ.get(cfg["api_key_env"])
        if not key:
            sys.exit(f"找不到 API key：请在 .env 里设置 {cfg['api_key_env']}=你的key")
        self.http = httpx.Client(
            timeout=httpx.Timeout(20.0, connect=5.0),
            limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=120),
        )
        self.client = OpenAI(api_key=key, base_url=cfg["base_url"],
                             http_client=self.http, max_retries=1)
        self.dictionary = load_dictionary()
        self.learned = Learned(BASE / "learned.json")
        self.pool = concurrent.futures.ThreadPoolExecutor(2)  # 两个转写模型同时跑
        self.prompts = {name: load_prompt(self.dictionary, f"{name}.txt")
                        for name in ("prompt", "prompt_smooth", "prompt_translate", "prompt_edit")}

    @property
    def stt_prompt(self) -> str:
        """Whisper 的 prompt：一句简体中文，里面带上专有名词（学到的词放前面）。
        注意要用中文句号结尾：如果末尾是一串英文词，Whisper 会以为接下来该说英文，
        在中文句子后面自己补一句英文翻译。"""
        words = list(dict.fromkeys(self.learned.terms() + self.dictionary))
        text = "以下是普通话的句子，可能夹杂English单词，常用词有"
        for i, w in enumerate(words):
            more = text + ("、" if i else "") + w
            if est_tokens(more) > 200:  # Whisper 只看最后 224 个 token，留点余量
                break
            text = more
        return text + "。"

    # 预热 + 保活：保持和 API 的连接，省掉每次的握手
    def warmup(self):
        try:
            self.client.models.list()
        except Exception as e:
            print(f"[预热失败，不影响使用] {e}")

    def keepalive_loop(self, interval=45):
        while True:
            time.sleep(interval)
            self.warmup()

    def transcribe(self, wav: bytes, model: str | None = None) -> str:
        kw = dict(
            model=model or self.cfg["stt_model"],
            file=("audio.wav", wav, "audio/wav"),
            response_format="text",
            temperature=0,
            prompt=self.stt_prompt,
        )
        if self.cfg.get("stt_language"):
            kw["language"] = self.cfg["stt_language"]
        r = self.client.audio.transcriptions.create(**kw)
        text = r if isinstance(r, str) else getattr(r, "text", "")
        return text.strip()

    def chat(self, system: str, user: str) -> str:
        """调用一次语言模型，返回它的回答。
        免费额度每分钟有 token 上限，用超了不干等（会卡好几秒），马上换备用模型（它有自己的额度）。"""
        import openai

        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        kw = dict(messages=msgs, temperature=0, max_tokens=max(1024, len(user) * 4))  # 留够空间给“精准”模式的思考过程
        try:
            r = self.client.with_options(max_retries=0).chat.completions.create(
                model=self.cfg["llm_model"], **kw, **self.cfg.get("llm_extra", {}))
        except openai.RateLimitError:
            backup = self.cfg.get("llm_fallback_model")
            if not backup:
                raise
            print(f"[{self.cfg['llm_model']} 额度暂时用完，这次用 {backup}]")
            r = self.client.chat.completions.create(model=backup, **kw, **self.cfg.get("llm_fallback_extra", {}))
        out = (r.choices[0].message.content or "").strip()
        if "</think>" in out:  # 万一模型输出了思考过程，只取最后的答案
            out = out.split("</think>")[-1].strip()
        return re.sub(r"</?(transcript|selected|instruction)>", "", out).strip()

    def cleanup(self, raw: str, alt: str = "", style: str | None = None) -> str:
        """听写：纠错、去口头禅、补标点；“捋顺”模式还会理清逻辑、改通顺。alt：第二个模型的转写，有的话两份对照着整理。"""
        if not self.cfg["llm_enabled"] or len(raw) <= self.cfg["skip_llm_under_chars"]:
            return raw
        smooth = (style or self.cfg.get("polish_style")) == "smooth"
        base = self.prompts["prompt_smooth" if smooth else "prompt"]
        system, user = base + self.learned.hint_text(), f"<transcript>\n{raw}\n</transcript>"
        if alt and alt != raw:  # 这段说明要放在最前面，放在最后模型容易忽略（实测）
            system = TWO_TRANSCRIPTS.strip() + "\n\n" + system
            user = f"<a>\n{raw}\n</a>\n<b>\n{alt}\n</b>"
        try:
            out = self.chat(system, user)
        except Exception as e:
            print(f"[润色失败，用原始转写] {e}")
            return raw
        # 输出为空，或者比原文长太多（模型可能在“回答”而不是“整理”），退回原文
        if not out or len(out) > len(raw) * 2 + 40:
            return raw
        if smooth:
            # 捋顺模式会换说法、调顺序，没法逐字对照；改成检查“是不是缩水太多、丢了英文词和数字”
            lost = lost_points(raw, out)
            if lost:
                print(f"[整理时可能漏了内容，重试] {lost}")
                try:
                    out = self.chat(system + KEEP_POINTS, user)
                except Exception:
                    out = ""
                if not out or lost_points(raw, out):
                    print("[还是漏，这次改用“保留原话”方式整理]")
                    return self.cleanup(raw, alt, "verbatim")
            return out
        # 漏段检查：原文里有一整段（>30 个字）在结果里找不到，说明模型把它当成重复/改口删了。
        # 用更严格的要求重试一次，还漏就用原始转写——宁可没润色，也不能丢内容。
        gap = missing_span(raw, out)
        if gap:
            print(f"[润色漏了一段，重试] {gap}")
            try:
                out = self.chat(system + KEEP_ALL, user)
            except Exception:
                out = ""
            if not out or missing_span(raw, out):
                print("[还是漏，改用原始转写]")
                return raw
        return out

    def translate(self, raw: str) -> str:
        """翻译：说中文，输出英文（或 config 里 translate_to 设的语言）。"""
        system = self.prompts["prompt_translate"].replace("{target}", self.cfg["translate_to"])
        return self.chat(system + self.learned.hint_text(), f"<transcript>\n{raw}\n</transcript>")

    def edit(self, selected: str, instruction: str) -> str:
        """改写：按语音指令修改选中的文字。"""
        return self.chat(self.prompts["prompt_edit"],
                         f"<selected>\n{selected}\n</selected>\n<instruction>\n{instruction}\n</instruction>")

    @staticmethod
    def is_hallucination(text: str) -> bool:
        t = text.strip().strip("。.!！ ")
        if not t:
            return True
        # 只有整句基本就是这些套话时才丢弃，正常句子里提到这些词不受影响
        return any(h.lower() in t.lower() and len(t) <= len(h) + 8 for h in HALLUCINATIONS)

    def run(self, pcm: np.ndarray, sr: int, task: str = "dictate", selected: str = "") -> tuple[str | None, dict]:
        """task：dictate 听写 / translate 翻译 / edit 改写选中文字。返回 (最终文本 或 None, 各环节耗时)。"""
        timing = {"audio": len(pcm) / sr}
        if timing["audio"] < self.cfg["min_duration_sec"]:
            return None, {**timing, "skip": "太短"}
        if rms(pcm) < self.cfg["silence_rms"]:
            return None, {**timing, "skip": "没检测到声音"}
        t0 = time.perf_counter()
        wav = to_wav(pcm, sr)
        second = self.cfg.get("stt_second_model") if task == "dictate" and self.cfg["llm_enabled"] else None
        fut = self.pool.submit(self.transcribe, wav, second) if second else None  # 两个模型同时转写
        raw = self.transcribe(wav)
        alt = ""
        if fut:
            try:  # 第二份最多再等 0.5 秒（平时它更快），出错或太慢就只用主转写
                alt = fut.result(timeout=0.5)
            except Exception:
                pass
        t1 = time.perf_counter()
        timing["stt"] = t1 - t0
        if self.is_hallucination(raw):
            return None, {**timing, "skip": f"疑似静音幻觉：{raw!r}"}
        if task == "translate":
            final = self.translate(raw)
        elif task == "edit":
            final = self.edit(selected, raw)
        else:
            final = self.cleanup(raw, alt)
        if not final:
            return None, {**timing, "skip": "语言模型没有返回内容"}
        timing["llm"] = time.perf_counter() - t1
        timing["raw"] = raw
        if alt and alt != raw:
            timing["raw_b"] = alt
        return final, timing


# ---------------------------------------------------------------- 录音时静音其他程序
class Muter:
    """录音时把其他程序（音乐、视频、会议……）静音，录完恢复。只恢复我们自己静音的那些，
    你本来就静音的程序不会被打开。用的是 Windows 音量合成器里的“每个程序单独静音”。"""

    # 静音期间把“被我们静音的程序名”写进这个文件，恢复后删掉。程序被强制关掉或崩溃、没来得及恢复时，
    # 下次启动看到这个文件，就把这些程序的声音打开。（Windows 会一直记住“某程序在某耳机上静音”，不恢复就一直没声音）
    STATE = BASE / "muted.json"

    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        self.want = False
        self.pids: set[int] = set()  # 被我们静音的进程
        self.names: set[str] = set()  # 被我们静音的程序名（chrome.exe 等）
        threading.Thread(target=self._loop, daemon=True).start()

    @staticmethod
    def _sessions():
        """所有正在用的输出设备（音箱、各个耳机）上的每个程序的声音：(进程号, 程序名, 音量接口)。
        不只看默认设备：录音中途切了耳机，也能找回并恢复之前静音的程序。"""
        import psutil
        from comtypes import CLSCTX_ALL
        from pycaw.pycaw import AudioUtilities, IAudioSessionControl2, IAudioSessionManager2, ISimpleAudioVolume

        devices = AudioUtilities.GetDeviceEnumerator().EnumAudioEndpoints(0, 1)  # 输出设备、已连接的
        for i in range(devices.GetCount()):
            try:
                # 用 QueryInterface 拿接口（会正确计数引用）；直接 ctypes.cast 会让接口被多释放一次，用久了程序崩溃
                mgr = devices.Item(i).Activate(IAudioSessionManager2._iid_, CLSCTX_ALL, None) \
                    .QueryInterface(IAudioSessionManager2)
                sessions = mgr.GetSessionEnumerator()
                for j in range(sessions.GetCount()):
                    ctl = sessions.GetSession(j)
                    pid = ctl.QueryInterface(IAudioSessionControl2).GetProcessId()
                    try:
                        name = psutil.Process(pid).name() if pid else ""
                    except Exception:
                        name = ""
                    yield pid, name, ctl.QueryInterface(ISimpleAudioVolume)
            except Exception:
                continue

    def set(self, on: bool):
        self.want = on
        self.q.put(on)

    def _loop(self):
        if WIN:
            import comtypes

            comtypes.CoInitialize()  # 音频接口是 COM，这个线程要先初始化
            self._recover()
        while True:
            on = self.q.get()
            if on:
                time.sleep(0.15)  # 按住热键马上又按了别的键（快捷键）就不静音，免得声音闪断
                if self.want:
                    self._apply(True)
            else:
                self._apply(False)

    def _apply(self, mute: bool):
        if MAC:  # Mac 没有“单个程序静音”，只能把整台电脑的声音静音，录完再打开
            osa = lambda cmd: subprocess.run(["osascript", "-e", cmd], capture_output=True, text=True).stdout.strip()
            try:
                if mute and osa("output muted of (get volume settings)") == "false":
                    osa("set volume with output muted")
                    self.pids.add(-1)
                elif not mute and self.pids:
                    osa("set volume without output muted")
                    self.pids.clear()
            except Exception as e:
                print(f"[静音/恢复声音失败] {e}")
            return
        if not WIN:
            return
        try:
            if mute:
                # 先把“要静音谁”写进文件，再去静音——万一静音到一半程序崩了，下次启动也知道该恢复谁
                todo = [(pid, name, vol) for pid, name, vol in self._sessions()
                        if pid not in (0, os.getpid()) and not vol.GetMute()]
                if not todo:
                    return
                old = json.loads(self.STATE.read_text(encoding="utf-8")) if self.STATE.exists() else []
                self.names |= {name for _, name, _ in todo if name} | set(old)
                self.STATE.write_text(json.dumps(sorted(self.names), ensure_ascii=False), encoding="utf-8")
                for pid, name, vol in todo:
                    vol.SetMute(1, None)
                    self.pids.add(pid)
                print(f"[静音] {'、'.join(sorted({n for _, n, _ in todo if n}))}")
            else:
                # 按进程号和程序名都恢复：程序在录音期间重开了（换了进程号），也能打开
                pids, names = set(self.pids), set(self.names)
                for check in range(3):  # 恢复后隔一会儿再复查两次：还静音着的再打开一次
                    left = []
                    for pid, name, vol in self._sessions():
                        if (pid in pids or (name and name in names)) and vol.GetMute():
                            vol.SetMute(0, None)
                            left.append(name)
                    if check == 0:
                        print(f"[恢复声音] {'、'.join(sorted(n for n in names if n))}")
                    elif left:
                        print(f"[恢复声音·复查] 又打开了一次：{'、'.join(left)}")
                    if check < 2:
                        time.sleep(0.3 if check == 0 else 1.2)
                        if self.want:  # 已经开始录下一段了，不再复查
                            break
                self.pids.clear()
                self.names.clear()
                self.STATE.unlink(missing_ok=True)
        except Exception as e:
            print(f"[静音/恢复声音失败] {e}")

    def _recover(self):
        """上次程序没来得及恢复声音就被关掉了：把当时静音的程序都打开。"""
        try:
            if not self.STATE.exists():
                return
            names = set(json.loads(self.STATE.read_text(encoding="utf-8")))
            for pid, name, vol in self._sessions():
                if name in names and vol.GetMute():
                    vol.SetMute(0, None)
            self.STATE.unlink(missing_ok=True)
            print(f"[上次退出时没恢复声音，已重新打开：{'、'.join(sorted(n for n in names if n))}]")
        except Exception as e:
            print(f"[恢复上次静音的程序失败] {e}")

    def restore_now(self):
        """退出程序时调用：马上恢复声音。"""
        if self.pids:
            if WIN:
                import comtypes

                comtypes.CoInitialize()
            self._apply(False)


def has_text_cursor() -> bool:
    """现在有焦点的地方能不能输入文字。看不出来时当作能（照常粘贴）。"""
    if MAC:
        try:
            el = focused_control()
            if el is None:
                return True
            # 明确不是输入框的（文件列表、表格、按钮、图片……）才算没有光标；网页之类看不准的照常粘贴
            return ax_get(el, "AXRole") not in ("AXList", "AXOutline", "AXTable", "AXButton", "AXImage",
                                                "AXScrollArea", "AXBrowser")
        except Exception:
            return True
    if not WIN:
        return True
    import ctypes

    try:
        u = ctypes.windll.user32
        cls = ctypes.create_unicode_buffer(256)
        u.GetClassNameW(u.GetForegroundWindow(), cls, 256)
        if cls.value in ("ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS"):  # 命令行窗口
            return True

        class GUITHREADINFO(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint), ("flags", ctypes.c_uint)] + [
                (n, ctypes.c_void_p) for n in ("act", "focus", "capture", "menu", "move", "caret")] + [
                ("rc", ctypes.c_long * 4)]

        gi = GUITHREADINFO(cbSize=ctypes.sizeof(GUITHREADINFO))
        if u.GetGUIThreadInfo(0, ctypes.byref(gi)) and gi.caret:  # 有闪烁的系统光标（微信等自绘界面常用）
            return True
        import uiautomation as auto

        with auto.UIAutomationInitializerInThread():
            c = auto.GetFocusedControl()
            if c is None:
                return True
            if c.ControlTypeName in ("EditControl", "DocumentControl"):
                return True
            vp = c.GetPattern(auto.PatternId.ValuePattern)  # Excel 单元格、可编辑下拉框等
            if vp and not vp.IsReadOnly:
                return True
            if c.GetPattern(auto.PatternId.TextPattern) and c.IsKeyboardFocusable:
                return True
            return False
    except Exception:
        return True


# ---------------------------------------------------------------- 记录
KEEP_RECORDINGS = 30  # recordings 文件夹里保留最近几段录音


PENDING = BASE / "pending"  # 正在录、还没处理完的录音。正常处理完就删；程序崩了，下次启动时找回


def save_recording(pcm: np.ndarray, sr: int) -> str:
    """把这段录音存进 recordings/，只留最近 KEEP_RECORDINGS 段。返回文件名。"""
    if not len(pcm):
        return ""
    folder = BASE / "recordings"
    folder.mkdir(exist_ok=True)
    name = time.strftime("%Y%m%d-%H%M%S") + ".wav"
    (folder / name).write_bytes(to_wav(pcm, sr))
    for old in sorted(folder.glob("*.wav"))[:-KEEP_RECORDINGS]:
        old.unlink(missing_ok=True)
    return name


def log_history(task: str, wav: str, t: dict, text: str | None):
    """每次听写追加一行到 history.jsonl：原始转写、最终文字、耗时、对应录音。只存在本机。"""
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "task": task, "wav": wav,
           "audio_sec": round(t.get("audio", 0), 1), "raw": t.get("raw"), "raw_b": t.get("raw_b"), "text": text,
           "skip": t.get("skip"), "stt": round(t.get("stt", 0), 2), "llm": round(t.get("llm", 0), 2),
           "total": round(t.get("total", 0), 2)}
    with open(BASE / "history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- 输出
def beep(kind: str, enabled: bool):
    if not enabled:
        return
    if MAC:
        sound = "Tink" if kind == "start" else "Pop"
        subprocess.Popen(["afplay", "-v", "0.5", f"/System/Library/Sounds/{sound}.aiff"])
        return
    if not WIN:
        return
    import winsound

    freq = 880 if kind == "start" else 660
    threading.Thread(target=winsound.Beep, args=(freq, 40), daemon=True).start()


def paste(text: str, restore: bool):
    import pyperclip
    from pynput.keyboard import Controller, Key

    old = None
    if restore:
        try:
            old = pyperclip.paste()
        except Exception:
            old = None
    pyperclip.copy(text)
    time.sleep(0.02)
    kb = Controller()
    with kb.pressed(Key.cmd if MAC else Key.ctrl):  # Mac 上是 Cmd+V
        kb.press("v")
        kb.release("v")
    if restore and old is not None:
        threading.Timer(0.6, lambda: pyperclip.copy(old)).start()


def fmt_timing(t: dict, paste_s: float | None = None) -> str:
    parts = [f"录音 {t['audio']:.1f}s"]
    if "stt" in t:
        parts.append(f"转写 {t['stt']:.2f}s")
    if "llm" in t:
        parts.append(f"润色 {t['llm']:.2f}s")
    if paste_s is not None:
        parts.append(f"粘贴 {paste_s:.2f}s")
    return " | ".join(parts)


# ---------------------------------------------------------------- 主程序
def run_file(path: str):
    cfg = load_config()
    pipe = Pipeline(cfg)
    pipe.warmup()
    pcm, sr = read_wav(path)
    t0 = time.perf_counter()
    text, t = pipe.run(pcm, sr)
    total = time.perf_counter() - t0
    print(fmt_timing(t), f"| 总延迟 {total:.2f}s")
    if text is None:
        print("跳过：", t.get("skip"))
    else:
        print("原始：", t.get("raw"))
        print("整理：", text)


# ---------------------------------------------------------------- 界面
if MAC:
    HOTKEYS = {"右 Command（推荐）": "cmd_r", "右 Option": "alt_r", "F8": "f8", "F9": "f9", "F10": "f10"}
else:
    HOTKEYS = {"右 Ctrl（推荐）": "ctrl_r", "右 Alt": "alt_r", "F8": "f8", "F9": "f9", "F10": "f10"}
ALT = "Option" if MAC else "Alt"  # “改写”要同时按的键在界面上的名字
TAP_SEC = 0.35  # 按下后不到 0.35 秒就松开 = “轻按”（进入免提）；按得更久 = “按住说话”


def key_label(name: str) -> str:
    """热键在界面上显示的名字。"""
    for label, v in HOTKEYS.items():
        if v == name:
            return label
    if WIN and name.startswith("vk") and name[2:].isdigit():  # 普通键存的是键码，比如 vk192
        import ctypes

        ch = ctypes.windll.user32.MapVirtualKeyW(int(name[2:]), 2)  # 2 = 键码 → 字符
        return f"{chr(ch).upper()} 键" if ch else name
    return name.replace("_", " ").title()  # 比如 f12 → F12，scroll_lock → Scroll Lock


def save_config(cfg: dict):
    (BASE / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def level01(level: float) -> float:
    """把音量 RMS 换算成 0~1，给音量条和波形用（对数刻度，环境噪音≈0，正常说话≈0.7）。"""
    return max(0.0, min(1.0, (math.log10(1 + level) - 0.8) / 2.9))


STYLES = {  # 界面上的“整理方式”选项 → config 里的 polish_style
    "捋顺表达：理解意思，理清逻辑、改通顺": "smooth",
    "保留原话：只纠错、去口头禅、加标点": "verbatim",
}
POLISH = {  # 界面上的“润色”选项 → (是否润色, 模型, 额外参数)
    "快速（约 0.2 秒）": (True, "qwen/qwen3.8-27b", {"reasoning_effort": "none"}),
    "精准（约 0.6 秒，纠错更强）": (True, "openai/gpt-oss-120b", {"reasoning_effort": "medium"}),
    "关闭（只转写，最快）": (False, None, None),
}
# 配色（和 sv-ttk 深色主题一致）
C_BG, C_FG, C_DIM, C_LINE = "#1c1c1c", "#f2f2f2", "#9a9a9a", "#2f2f2f"
C_GREEN, C_RED, C_BLUE, C_AMBER = "#3fd17a", "#ff5c52", "#4cc2ff", "#ffc24c"
FONT = "PingFang SC" if MAC else "Microsoft YaHei UI"


def load_font(size: float, bold: bool = False):
    """悬浮条上画字用的中文字体。"""
    from PIL import ImageFont

    if MAC:
        names = ["/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
                 "/System/Library/Fonts/Hiragino Sans GB.ttc"]
    else:
        names = ["msyhbd.ttc" if bold else "msyh.ttc", "msyh.ttc", "simhei.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, round(size), index=1 if (MAC and bold and "PingFang" in n) else 0)
        except Exception:
            continue
    return ImageFont.load_default()


def polish_label(cfg: dict) -> str:
    if not cfg["llm_enabled"]:
        return "关闭（只转写，最快）"
    for label, (_, model, _) in POLISH.items():
        if model == cfg["llm_model"]:
            return label
    return cfg["llm_model"]


def no_activate(win) -> int:
    """让悬浮条永远不抢焦点、鼠标能点穿它、总在最上层，这样文字还是粘贴到你原来的窗口里。返回窗口句柄。"""
    import ctypes

    u = ctypes.windll.user32
    hwnd = u.GetAncestor(win.winfo_id(), 2)  # 2 = GA_ROOT，拿到真正的顶层窗口
    style = u.GetWindowLongW(hwnd, -20)  # -20 = GWL_EXSTYLE
    # LAYERED（逐像素透明） | TRANSPARENT（点穿） | TOOLWINDOW（不在任务栏） | NOACTIVATE（不抢焦点）
    u.SetWindowLongW(hwnd, -20, style | 0x80000 | 0x20 | 0x80 | 0x08000000)
    bring_to_top(hwnd)
    return hwnd


def bring_to_top(hwnd: int):
    """放到所有窗口最上层（包括最大化的窗口），但不抢焦点。"""
    import ctypes

    u = ctypes.windll.user32
    u.SetWindowPos.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int] * 4 + [ctypes.c_uint]
    # -1 = HWND_TOPMOST；0x13 = 不移动 | 不改大小 | 不激活
    u.SetWindowPos(hwnd, ctypes.c_void_p(-1), 0, 0, 0, 0, 0x13)


def update_layered(hwnd: int, img, x: int, y: int, alpha: int = 255):
    """把一张带透明通道的图片（Pillow RGBA）直接画成窗口：每个像素都有自己的透明度，边缘不会有毛边。"""
    import ctypes
    from ctypes import wintypes as wt

    u, g = ctypes.windll.user32, ctypes.windll.gdi32
    vp = ctypes.c_void_p
    u.GetDC.restype = g.CreateCompatibleDC.restype = g.CreateDIBSection.restype = g.SelectObject.restype = vp
    g.CreateCompatibleDC.argtypes, g.SelectObject.argtypes = [vp], [vp, vp]
    g.DeleteObject.argtypes = g.DeleteDC.argtypes = [vp]
    u.ReleaseDC.argtypes = [vp, vp]
    g.CreateDIBSection.argtypes = [vp, vp, wt.UINT, ctypes.POINTER(vp), vp, wt.DWORD]
    u.UpdateLayeredWindow.argtypes = [vp, vp, vp, vp, vp, vp, wt.DWORD, vp, wt.DWORD]

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG), ("biPlanes", wt.WORD),
                    ("biBitCount", wt.WORD), ("biCompression", wt.DWORD), ("biSizeImage", wt.DWORD),
                    ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD),
                    ("biClrImportant", wt.DWORD)]

    class BLENDFUNCTION(ctypes.Structure):
        _fields_ = [("op", ctypes.c_ubyte), ("flags", ctypes.c_ubyte), ("alpha", ctypes.c_ubyte), ("fmt", ctypes.c_ubyte)]

    w, h = img.size
    px = np.asarray(img, dtype=np.uint16)
    px[..., :3] = px[..., :3] * px[..., 3:4] // 255  # Windows 要求“预乘透明度”
    bgra = np.ascontiguousarray(px[..., [2, 1, 0, 3]].astype(np.uint8)).tobytes()
    screen = u.GetDC(None)
    dc = g.CreateCompatibleDC(screen)
    bmi = BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
    bits = vp()
    bmp = g.CreateDIBSection(dc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
    ctypes.memmove(bits, bgra, len(bgra))
    old = g.SelectObject(dc, bmp)
    pos, size, src = wt.POINT(x, y), wt.SIZE(w, h), wt.POINT(0, 0)
    blend = BLENDFUNCTION(0, 0, alpha, 1)  # 1 = AC_SRC_ALPHA
    u.UpdateLayeredWindow(hwnd, screen, ctypes.byref(pos), ctypes.byref(size), dc, ctypes.byref(src), 0,
                          ctypes.byref(blend), 2)  # 2 = ULW_ALPHA
    g.SelectObject(dc, old)
    g.DeleteObject(bmp)
    g.DeleteDC(dc)
    u.ReleaseDC(None, screen)


def work_area() -> tuple[int, int, int, int]:
    """屏幕去掉任务栏（Mac 上是程序坞和菜单栏）之后的区域 (左, 上, 右, 下)。"""
    if MAC:
        from AppKit import NSScreen

        scr = NSScreen.mainScreen()
        f, v = scr.frame(), scr.visibleFrame()  # Mac 的坐标从左下角算起，换成从左上角算
        top = f.size.height - (v.origin.y + v.size.height)
        return int(v.origin.x), int(top), int(v.origin.x + v.size.width), int(f.size.height - v.origin.y)
    import ctypes
    from ctypes import wintypes as wt

    r = wt.RECT()
    ctypes.windll.user32.SystemParametersInfoW(0x30, 0, ctypes.byref(r), 0)  # 0x30 = SPI_GETWORKAREA
    return r.left, r.top, r.right, r.bottom


class CopyCard:
    """找不到输入光标时弹出的小窗：显示这段文字，可以一键复制。"""

    def __init__(self, root):
        import tkinter as tk

        self.root = root
        self.win = tk.Toplevel(root, bg=C_LINE)
        self.win.overrideredirect(True)
        self.win.withdraw()
        box = tk.Frame(self.win, bg="#262626", padx=14, pady=10)
        box.pack(padx=1, pady=1)  # 外面 1 像素当边框
        top = tk.Frame(box, bg="#262626")
        top.pack(fill="x")
        tk.Label(top, text="没找到输入框，已复制到剪贴板", bg="#262626", fg=C_DIM, font=(FONT, 9)).pack(side="left")
        x = tk.Label(top, text="✕", bg="#262626", fg=C_DIM, font=(FONT, 10), cursor="hand2")
        x.pack(side="right")
        x.bind("<Button-1>", lambda e: self.hide())
        self.label = tk.Label(box, bg="#262626", fg=C_FG, font=(FONT, 10), justify="left",
                              wraplength=420, anchor="w")
        self.label.pack(fill="x", pady=(6, 8))
        self.btn = tk.Label(box, text="复制", bg=C_BLUE, fg="#000000", font=(FONT, 9, "bold"),
                            padx=14, pady=3, cursor="hand2")
        self.btn.pack(anchor="e")
        self.btn.bind("<Button-1>", lambda e: self.copy())
        self.text, self.job = "", None
        self.hwnd = None

    def show(self, text: str):
        if WIN:
            import ctypes

        self.text = text
        self.label.config(text=text if len(text) <= 300 else text[:300] + "…")
        self.btn.config(text="复制", bg=C_BLUE)
        self.win.update_idletasks()
        left, _, right, bottom = work_area()
        w, h = self.win.winfo_reqwidth(), self.win.winfo_reqheight()
        self.win.geometry(f"+{(left + right - w) // 2}+{bottom - h - round(60 * self.root.winfo_fpixels('1i') / 96)}")
        self.win.deiconify()
        self.win.update_idletasks()
        if not WIN:
            self.win.attributes("-topmost", True)
        else:
            if self.hwnd is None:  # 能点，但不抢焦点、不在任务栏
                u = ctypes.windll.user32
                self.hwnd = u.GetAncestor(self.win.winfo_id(), 2)
                u.SetWindowLongW(self.hwnd, -20, u.GetWindowLongW(self.hwnd, -20) | 0x80 | 0x08000000)
            bring_to_top(self.hwnd)
        if self.job:
            self.root.after_cancel(self.job)
        self.job = self.root.after(30000, self.hide)  # 30 秒后自动收起

    def copy(self):
        import pyperclip

        pyperclip.copy(self.text)
        self.btn.config(text="已复制 ✓", bg=C_GREEN)
        self.job = self.root.after(900, self.hide)

    def hide(self):
        self.win.withdraw()


class Overlay:
    """屏幕底部的小胶囊：录音时显示波形，识别时显示动画，出错时显示一句提示。"""

    H = 30  # 高度（逻辑像素）
    BARS = 12  # 波形条数
    TASK_BADGE = {"translate": ("译", (76, 194, 255)), "edit": ("改", (255, 194, 76))}

    def __init__(self, root):
        import tkinter as tk

        self.s = root.winfo_fpixels("1i") / 96 if WIN else 1.0  # 高分屏缩放（Mac 的界面单位本来就是“点”）
        if WIN:
            self.win = tk.Toplevel(root)
            self.win.overrideredirect(True)
            self.win.geometry("1x1+0+0")
            self.win.update_idletasks()
            self.hwnd = no_activate(self.win)
        else:
            self.make_mac_panel()
        self.font = load_font(12 * self.s)
        self.badge_font = load_font(10.5 * self.s, bold=True)
        self.state, self.sub, self.task, self.text, self.hide_at = "hidden", "", "dictate", "", 0.0
        self.levels = collections.deque([0.0] * self.BARS, maxlen=self.BARS)
        self.frame = 0
        self.visible = False
        self.last = None  # 上一帧 (图片, x, y)，隐藏时用

    def recording(self, sub: str, task: str = "dictate"):  # sub: "hold" 按住中 / "handsfree" 免提中
        self.state, self.sub, self.task = "rec", sub, task
        self.levels.extend([0.0] * self.BARS)

    def busy(self):
        self.state = "busy"

    def message(self, text: str, secs: float = 1.4):
        self.state, self.text, self.hide_at = "msg", text, time.time() + secs

    def hide(self):
        self.state = "hidden"

    def draw(self, level: float):
        self.frame += 1
        if self.state == "msg" and time.time() > self.hide_at:
            self.state = "hidden"
        if self.state == "hidden":
            if self.visible and self.last:
                if WIN:
                    update_layered(self.hwnd, *self.last, alpha=0)
                else:
                    from PIL import Image

                    self.show_tk(Image.new("RGBA", (1, 1), (0, 0, 0, 0)), 0, 0)
                self.visible = False
            return
        if self.state == "rec":
            self.levels.append(level01(level))
        img = self.render()
        left, _, right, bottom = work_area()
        x = (left + right - img.width) // 2
        y = bottom - img.height - round(18 * self.s)
        if WIN:
            update_layered(self.hwnd, img, x, y)
            if not self.visible:  # 每次出现时都重新置顶，防止被别的窗口（比如刚最大化的）盖住
                bring_to_top(self.hwnd)
        else:
            self.show_tk(img, x, y)
        self.last, self.visible = (img, x, y), True

    def make_mac_panel(self):
        """Mac：胶囊用系统自己的透明浮窗（NSPanel）来画，不用 Tk。
        Tk 8.6 的透明窗口里，背景设成 systemTransparent 的控件画不出图片（整只胶囊是透明的，看不见）；
        系统浮窗没有这个问题，还能直接设成：在所有窗口和全屏程序之上、跟着切换桌面、鼠标点击穿透、不抢焦点。"""
        from AppKit import NSBackingStoreBuffered, NSColor, NSImageView, NSMakeRect, NSPanel

        panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, 1, 1), 1 << 7, NSBackingStoreBuffered, False)  # 1<<7 = 无边框 + 不激活程序
        panel.setOpaque_(False)
        panel.setBackgroundColor_(NSColor.clearColor())
        panel.setHasShadow_(False)
        panel.setLevel_(25)  # NSStatusWindowLevel：在普通窗口和全屏程序之上
        panel.setIgnoresMouseEvents_(True)
        panel.setHidesOnDeactivate_(False)
        panel.setCollectionBehavior_(1 | 16 | 256)  # 所有桌面都显示 | 不参与调度中心 | 可以盖在全屏程序上
        view = NSImageView.alloc().initWithFrame_(NSMakeRect(0, 0, 1, 1))
        view.setImageScaling_(1)  # 按窗口大小铺满
        panel.setContentView_(view)
        self.panel, self.view = panel, view

    def show_tk(self, img, x: int, y: int):
        """Mac：把图片放进浮窗。x、y 是从屏幕左上角算的；macOS 的窗口坐标从主屏幕左下角算，要翻过来。"""
        from AppKit import NSImage, NSMakeRect, NSMakeSize, NSScreen
        from Foundation import NSData

        buf = io.BytesIO()
        img.save(buf, format="PNG", compress_level=1)
        raw = buf.getvalue()
        ns_img = NSImage.alloc().initWithData_(NSData.dataWithBytes_length_(raw, len(raw)))
        ns_img.setSize_(NSMakeSize(img.width, img.height))
        screen_h = NSScreen.screens()[0].frame().size.height
        self.view.setImage_(ns_img)
        self.panel.setFrame_display_(NSMakeRect(x, screen_h - y - img.height, img.width, img.height), True)
        if not self.panel.isVisible():
            self.panel.orderFrontRegardless()

    def render(self):
        from PIL import Image, ImageDraw

        s, k = self.s, 4  # 先画 4 倍大再缩小，图形边缘才平滑
        h = round(self.H * s)
        has_badge = self.state == "rec" and self.task in self.TASK_BADGE
        if self.state == "rec":
            w = round((30 + self.BARS * 5 + 12 + (20 if has_badge else 0)) * s)
        elif self.state == "busy":
            w = round(62 * s)
        else:
            w = round(self.font.getlength(self.text) + 28 * s)
        big = Image.new("RGBA", (w * k, h * k), (0, 0, 0, 0))
        d = ImageDraw.Draw(big)
        d.rounded_rectangle((0, 0, w * k - 1, h * k - 1), radius=h * k // 2,
                            fill=(24, 24, 27, 235), outline=(255, 255, 255, 40), width=max(1, round(s * k)))
        mid = h * k / 2
        if self.state == "rec":
            x0 = 14 * s * k
            if has_badge:
                x0 += 20 * s * k
            # 红点：免提时呼吸闪烁，按住时常亮
            r = (4 + (0.9 * (1 + math.sin(self.frame / 4)) if self.sub == "handsfree" else 0.9)) * s * k
            d.ellipse((x0 - r, mid - r, x0 + r, mid + r), fill=(255, 92, 82, 255))
            n = len(self.levels)
            for i, v in enumerate(self.levels):  # 波形：越新的越亮
                x = x0 + (12 + i * 5) * s * k
                bh = max(1.2, v * 9) * s * k
                a = int(120 + 135 * (i + 1) / n)
                d.rounded_rectangle((x - 1.2 * s * k, mid - bh, x + 1.2 * s * k, mid + bh),
                                    radius=1.2 * s * k, fill=(242, 242, 247, a))
            if has_badge:
                _, color = self.TASK_BADGE[self.task]
                cx, r = 16 * s * k, 9 * s * k
                d.ellipse((cx - r, mid - r, cx + r, mid + r), fill=(*color, 255))
        elif self.state == "busy":
            for i in range(3):  # 三个依次亮起的点
                on = (self.frame // 5) % 3 == i
                x = (19 + i * 12) * s * k
                r = (3.4 if on else 2.6) * s * k
                d.ellipse((x - r, mid - r, x + r, mid + r), fill=(76, 194, 255, 255 if on else 110))
        img = big.resize((w, h), Image.LANCZOS)
        d = ImageDraw.Draw(img)
        if has_badge:
            d.text((16 * s, h / 2), self.TASK_BADGE[self.task][0], font=self.badge_font,
                   fill=(20, 20, 22, 255), anchor="mm")
        if self.state == "msg":
            d.text((w / 2, h / 2), self.text, font=self.font, fill=(235, 235, 240, 255), anchor="mm")
        return img


def mac_fix_pynput():
    """新版 macOS 只允许在主线程读键盘布局（TSMGetInputSourceProperty），
    pynput 却在后台线程（监听热键、Controller() 粘贴时）去读，一读整个程序就被系统杀掉（闪退）。
    这里在主线程先读一次，然后让 pynput 一直用这份缓存。必须在主线程、在创建 Listener/Controller 之前调用。"""
    if not MAC:
        return
    import pynput.keyboard._darwin as kd
    from pynput._util import darwin as ud

    with ud.keycode_context() as ctx:
        context = ctx
    mapping = {ud.keycode_to_string(context, k): k for k in range(128)}

    @contextlib.contextmanager
    def cached_context():
        yield context

    for mod in (ud, kd):
        mod.keycode_context = cached_context
        mod.get_unicode_to_keycode_map = lambda: dict(mapping)


class App:
    def __init__(self, cfg: dict, pipe: Pipeline):
        import tkinter as tk
        from tkinter import ttk
        from pynput import keyboard

        mac_fix_pynput()

        self.tk, self.ttk, self.keyboard = tk, ttk, keyboard
        self.cfg, self.pipe = cfg, pipe
        self.root = tk.Tk()
        self.root.title("Lite Typeless")
        try:
            import sv_ttk  # Windows 11 风格的深色主题

            sv_ttk.set_theme("dark")
            # sv-ttk 平时要等“主题切换”事件才去设置背景色，这个事件偶尔会错过（窗口一半变成浅灰），这里直接调用一次
            self.root.tk.call("configure_colors")
        except ImportError:
            print("[提示] 没装 sv-ttk，界面用默认样式。运行 install.bat 可以装上。")
        self.root.configure(bg=C_BG)
        self.rec = Recorder(cfg["sample_rate"], cfg["preroll_ms"], cfg["keep_mic_open"], cfg.get("input_device"))
        self.rec.on_change = lambda: self.ui.put(("mic",))
        self.overlay = Overlay(self.root)
        self.copy_card = CopyCard(self.root)
        self.muter = Muter()
        self.ui: queue.Queue = queue.Queue()  # 后台线程 → 界面 的消息（tkinter 只能在主线程里操作）
        self.jobs: queue.Queue = queue.Queue()
        self.mode = "idle"  # idle 空闲 / hold 按住说话中 / handsfree 免提录音中
        self.task = "dictate"  # dictate 听写 / translate 翻译（热键+Shift） / edit 改写选中文字（热键+Alt）
        self.shift_down = self.alt_down = False  # 你手上是不是正按着 Shift / Alt
        self.key_down = False
        self.t_down = 0.0
        self.other_key = False
        self.capturing = False  # 正在等你按下新热键
        self.hotkey = self.parse_hotkey(cfg["hotkey"])
        self.learner = None
        try:  # 自动学习要读输入框（Windows：UI Automation；Mac：辅助功能）
            self.learner = Learner(pipe.learned, lambda w, r: self.ui.put(("learned", w, r)))
        except Exception as e:
            print(f"[自动学习不可用] {e}")
        self.build_window()
        if MAC and not mac_trusted():
            self.set_status("wait", "请在 系统设置 → 隐私与安全性 → 辅助功能 和 输入监控 里允许 Lite Typeless，然后重新打开")
        threading.Thread(target=self.worker, daemon=True).start()
        threading.Thread(target=self.recover, daemon=True).start()
        keyboard.Listener(on_press=self.on_press, on_release=self.on_release, daemon=True).start()
        self.root.after(40, self.tick)
        self.root.deiconify()  # 有些启动方式会让窗口一开始就是最小化的
        self.root.lift()

    def parse_hotkey(self, name: str):
        name = "alt_r" if name == "alt_gr" else name
        if name.startswith("vk") and name[2:].isdigit():
            return self.keyboard.KeyCode.from_vk(int(name[2:]))
        return getattr(self.keyboard.Key, name, None) or self.keyboard.KeyCode.from_char(name)

    def key_name(self, key) -> str:
        """把 pynput 的按键转成能存进 config.json 的名字。"""
        if isinstance(key, self.keyboard.Key):
            return key.name
        if getattr(key, "vk", None):
            return f"vk{key.vk}"
        return key.char

    # ---------- 设置窗口
    def card(self, parent, title: str, subtitle: str = ""):
        """一张带标题的卡片（Windows 11 设置页的样子），返回放内容的 Frame。"""
        ttk = self.ttk
        outer = ttk.Frame(parent, style="Card.TFrame", padding=(16, 12, 16, 14))
        outer.pack(fill="x", pady=(0, 10))
        head = ttk.Frame(outer)
        head.pack(fill="x", pady=(0, 8))
        ttk.Label(head, text=title, font=(FONT, 11, "bold")).pack(side="left")
        if subtitle:
            ttk.Label(head, text=subtitle, font=(FONT, 9), foreground=C_DIM).pack(side="left", padx=(8, 0), pady=(2, 0))
        body = ttk.Frame(outer)
        body.pack(fill="x")
        return body

    def build_window(self):
        tk, ttk, cfg = self.tk, self.ttk, self.cfg
        s = self.root.winfo_fpixels("1i") / 96
        self.root.geometry(f"{int(900 * s)}x{int(660 * s)}")
        self.root.minsize(int(760 * s), int(560 * s))
        page = ttk.Frame(self.root, padding=(20, 16, 20, 16))
        page.pack(fill="both", expand=True)

        # 顶部：名字 + 状态
        top = ttk.Frame(page)
        top.pack(fill="x", pady=(0, 14))
        ttk.Label(top, text="Lite Typeless", font=(FONT, 18, "bold")).pack(side="left")
        chip = ttk.Frame(top)
        chip.pack(side="right", pady=(6, 0))
        self.dot = tk.Canvas(chip, width=int(12 * s), height=int(12 * s), bg=C_BG, highlightthickness=0)
        self.dot.pack(side="left", padx=(0, 6))
        self.status = ttk.Label(chip, text="就绪", font=(FONT, 10))
        self.status.pack(side="left")
        self.set_status("ready")

        # 两栏：左边是怎么用和设备，右边是文字相关
        cols = ttk.Frame(page)
        cols.pack(fill="both", expand=True)
        left, right = ttk.Frame(cols), ttk.Frame(cols)
        left.pack(side="left", fill="both", expand=True, padx=(0, 6))
        right.pack(side="left", fill="both", expand=True, padx=(6, 0))

        # 用法
        body = self.card(left, "怎么用")
        self.howto = ttk.Frame(body)
        self.howto.pack(fill="x")

        # 麦克风
        body = self.card(left, "麦克风", "对着麦克风说话，下面的条会跳")
        self.mic_names = [name for _, name in list_inputs(self.rec.sd)]
        self.mic = ttk.Combobox(body, values=["自动"] + self.mic_names, state="readonly", font=(FONT, 10))
        want = cfg.get("input_device")
        self.mic.set(next((n for n in self.mic_names if want and str(want).lower() in n.lower()), "自动"))
        self.mic.pack(fill="x")
        self.mic.bind("<<ComboboxSelected>>", self.on_mic)
        self.meter = tk.Canvas(body, height=int(8 * s), bg=C_BG, highlightthickness=0)
        self.meter.pack(fill="x", pady=(10, 4))
        self.mic_now = ttk.Label(body, text="", font=(FONT, 9), foreground=C_DIM)
        self.mic_now.pack(anchor="w")

        # 热键
        body = self.card(left, "热键")
        row = ttk.Frame(body)
        row.pack(fill="x")
        self.hk = ttk.Combobox(row, values=list(HOTKEYS), state="readonly", font=(FONT, 10))
        self.hk.set(key_label(cfg["hotkey"]))
        self.hk.pack(side="left", fill="x", expand=True)
        self.hk.bind("<<ComboboxSelected>>", self.on_hotkey)
        self.capture_btn = ttk.Button(row, text="按键设置…", style="Accent.TButton", command=self.start_capture)
        self.capture_btn.pack(side="left", padx=(8, 0))
        self.beep_var = tk.BooleanVar(value=cfg["beep"])
        ttk.Checkbutton(body, text="开始/结束时提示音", variable=self.beep_var, style="Switch.TCheckbutton",
                        command=self.on_options).pack(anchor="w", pady=(10, 0))
        self.mute_var = tk.BooleanVar(value=cfg["mute_others"])
        ttk.Checkbutton(body, text="录音时静音其他声音（音乐、视频）", variable=self.mute_var,
                        style="Switch.TCheckbutton", command=self.on_options).pack(anchor="w", pady=(6, 0))
        self.auto_var = tk.BooleanVar(value=get_autostart())
        ttk.Checkbutton(body, text="开机自动启动（在后台待命）", variable=self.auto_var,
                        style="Switch.TCheckbutton", command=self.on_autostart).pack(anchor="w", pady=(6, 0))

        # 润色 + 翻译
        body = self.card(right, "润色", "纠正识别错误、去口头禅、补标点、列举时排成列表")
        self.polish = ttk.Combobox(body, values=list(POLISH), state="readonly", font=(FONT, 10))
        self.polish.set(polish_label(cfg))
        self.polish.pack(fill="x")
        self.polish.bind("<<ComboboxSelected>>", self.on_options)
        self.style = ttk.Combobox(body, values=list(STYLES), state="readonly", font=(FONT, 10))
        self.style.set(next((k for k, v in STYLES.items() if v == cfg.get("polish_style")), list(STYLES)[0]))
        self.style.pack(fill="x", pady=(8, 0))
        self.style.bind("<<ComboboxSelected>>", self.on_options)
        row = ttk.Frame(body)
        row.pack(fill="x", pady=(10, 0))
        ttk.Label(row, text="翻译成", font=(FONT, 10)).pack(side="left")
        self.target = ttk.Combobox(row, values=["English", "日本語", "简体中文"], font=(FONT, 10), width=14)
        self.target.set(cfg["translate_to"])
        self.target.pack(side="left", padx=(10, 0))
        self.target.bind("<<ComboboxSelected>>", self.on_options)

        # 学到的词
        body = self.card(right, "自动学习", "粘贴后你手动改的词，会被记住")
        self.learn_var = tk.BooleanVar(value=cfg["learn"])
        ttk.Checkbutton(body, text="从我的修改里学习", variable=self.learn_var, style="Switch.TCheckbutton",
                        command=self.on_options).pack(anchor="w")
        self.learned_box = ttk.Frame(body)
        self.learned_box.pack(fill="x", pady=(8, 0))
        self.refresh_learned()

        # 最近
        body = self.card(right, "最近", "粘贴失败时可以从这里复制")
        body.master.pack_configure(fill="both", expand=True)
        body.pack_configure(fill="both", expand=True)
        self.history = tk.Text(body, height=4, wrap="word", font=(FONT, 10), relief="flat", bd=0,
                               bg=C_BG, fg=C_FG, insertbackground=C_FG, selectbackground="#2f60d8",
                               highlightthickness=0, padx=2, pady=2)
        self.history.pack(fill="both", expand=True)
        self.history.tag_configure("meta", foreground=C_DIM, font=(FONT, 8))
        self.history.tag_configure("gap", font=(FONT, 4))
        self.update_howto()

    def refresh_learned(self):
        """“自动学习”卡片里列出最近学到的词，每个都可以删掉。"""
        ttk, tk = self.ttk, self.tk
        for w in self.learned_box.winfo_children():
            w.destroy()
        items = self.pipe.learned.items
        if not items:
            ttk.Label(self.learned_box, text="还没有。粘贴后把认错的词改对，停手 2 秒左右就会学到。",
                      font=(FONT, 9), foreground=C_DIM, wraplength=380, justify="left").pack(anchor="w")
            return
        for it in list(reversed(items))[:6]:
            row = ttk.Frame(self.learned_box)
            row.pack(fill="x", pady=1)
            ttk.Label(row, text=it["wrong"], font=(FONT, 10), foreground=C_DIM).pack(side="left")
            ttk.Label(row, text="  →  ", font=(FONT, 10), foreground=C_DIM).pack(side="left")
            ttk.Label(row, text=it["right"], font=(FONT, 10, "bold")).pack(side="left")
            if it["count"] > 1:
                ttk.Label(row, text=f"  ×{it['count']}", font=(FONT, 9), foreground=C_DIM).pack(side="left")
            tk.Label(row, text="删除", font=(FONT, 9), fg=C_DIM, bg=C_BG, cursor="hand2").pack(side="right")
            row.winfo_children()[-1].bind("<Button-1>", lambda e, w=it["wrong"], r=it["right"]: self.forget(w, r))
        if len(items) > 6:
            ttk.Label(self.learned_box, text=f"共 {len(items)} 个，全部在 learned.json 里",
                      font=(FONT, 9), foreground=C_DIM).pack(anchor="w", pady=(4, 0))

    def forget(self, wrong: str, right: str):
        self.pipe.learned.remove(wrong, right)
        self.refresh_learned()

    def set_status(self, kind: str, text: str = ""):
        color, default = {"ready": (C_GREEN, "就绪"), "rec": (C_RED, "录音中"),
                          "busy": (C_BLUE, "识别中…"), "wait": (C_AMBER, "")}[kind]
        self.status.config(text=text or default)
        self.dot.delete("all")
        d = int(self.dot["width"])
        self.dot.create_oval(2, 2, d - 2, d - 2, fill=color, outline="")

    def update_howto(self):
        ttk, tk = self.ttk, self.tk
        for w in self.howto.winfo_children():
            w.destroy()
        k = key_label(self.cfg["hotkey"]).replace("（推荐）", "")
        rows = [(f"按住 {k}", "说话，松开就输入"),
                (f"轻按 {k}", "免提录音，说完再按一下"),
                (f"{k} + Shift", f"翻译：说中文，输出 {self.cfg['translate_to']}"),
                (f"{k} + {ALT}", "改写：先选中文字，再说怎么改"),
                ("Esc", "录音时取消")]
        for i, (key, desc) in enumerate(rows):
            tk.Label(self.howto, text=key, font=(FONT, 9, "bold"), bg="#333336", fg=C_FG,
                     padx=8, pady=2).grid(row=i, column=0, sticky="w", pady=3)
            ttk.Label(self.howto, text=desc, font=(FONT, 10)).grid(row=i, column=1, sticky="w", padx=(10, 0))
        self.mic_now.config(text=f"正在用：{self.rec.device_name}")

    def draw_meter(self):
        c = self.meter
        w, h = c.winfo_width(), c.winfo_height()
        if w < 10:
            return
        c.delete("all")
        r = h / 2
        c.create_line(r, r, w - r, r, width=h, capstyle="round", fill="#333336")
        v = level01(self.rec.level)
        if v > 0.02:
            color = C_GREEN if v < 0.85 else C_AMBER
            c.create_line(r, r, r + (w - 2 * r) * v, r, width=h, capstyle="round", fill=color)

    def add_history(self, text: str, info: str):
        self.history.insert("1.0", "\n", "gap")
        self.history.insert("1.0", text + "\n")
        self.history.insert("1.0", f"{time.strftime('%H:%M:%S')}   {info}\n", "meta")

    def on_mic(self, _=None):
        choice = self.mic.get()
        want = None if choice == "自动" else choice
        self.cfg["input_device"] = want
        save_config(self.cfg)
        self.mic_now.config(text="切换中…")

        def switch():
            self.rec.set_device(want)  # 换好后 Recorder 会通知界面刷新

        threading.Thread(target=switch, daemon=True).start()

    def on_hotkey(self, _=None):
        self.set_hotkey(HOTKEYS[self.hk.get()])

    def set_hotkey(self, name: str):
        self.cfg["hotkey"] = name
        self.hotkey = self.parse_hotkey(name)
        save_config(self.cfg)
        self.hk.set(key_label(name))
        self.update_howto()

    def start_capture(self):
        """点“按键设置…”后，下一个按下的键就成为新热键。"""
        self.capturing = True
        self.capture_btn.config(text="请按一个键…")
        self.set_status("wait", "请按下新热键（Esc 取消）")

    def finish_capture(self, name):
        from tkinter import messagebox

        self.capture_btn.config(text="按键设置…")
        self.set_status("ready")
        if name is None:
            return
        # 字母、数字、空格这类打字要用的键当热键会影响正常打字，先确认一下
        if name.startswith("vk") and key_label(name).endswith(" 键") or name == "space":
            if not messagebox.askyesno("Lite Typeless", f"「{key_label(name)}」是打字常用的键，\n"
                                       "设成热键后它就不能正常打字了。确定要用它吗？"):
                return
        self.set_hotkey(name)

    def on_autostart(self):
        try:
            set_autostart(self.auto_var.get())
        except Exception as e:
            print(f"[设置开机自启失败] {e}")
            self.auto_var.set(get_autostart())

    def on_options(self, _=None):
        on, model, extra = POLISH.get(self.polish.get(), (True, None, None))
        self.cfg["llm_enabled"] = on
        self.cfg["polish_style"] = STYLES.get(self.style.get(), "smooth")
        if model:
            self.cfg["llm_model"], self.cfg["llm_extra"] = model, extra
        self.cfg["beep"] = self.beep_var.get()
        self.cfg["mute_others"] = self.mute_var.get()
        self.cfg["translate_to"] = self.target.get().strip() or "English"
        self.cfg["learn"] = self.learn_var.get()
        save_config(self.cfg)
        self.update_howto()

    # ---------- 热键：按住说话 / 轻按免提；同时按 Shift = 翻译，同时按 Alt = 改写
    def is_shift(self, key) -> bool:
        K = self.keyboard.Key
        return key in (K.shift, K.shift_l, K.shift_r) and key != self.hotkey

    def is_alt(self, key) -> bool:
        K = self.keyboard.Key
        return key in (K.alt, K.alt_l, K.alt_r, K.alt_gr) and key != self.hotkey

    def set_task(self, task: str):
        """录音途中按下 Shift / Alt，切换成翻译 / 改写。"""
        if self.task != task:
            self.task = task
            self.ui.put(("rec", self.mode, task))

    def same_key(self, key):
        """有的键盘把右 Alt 报成 AltGr，统一当成右 Alt。"""
        K = self.keyboard.Key
        return K.alt_r if key == K.alt_gr else key

    def mask_menu(self):
        """热键是 Alt 时：单独按一下 Alt 会让当前程序的菜单栏抢走焦点（Claude、记事本等都会），
        文字就粘贴不进去了。按下时顺手发一个没有用的按键（VK 0xE8），Windows 就不会激活菜单。"""
        K = self.keyboard.Key
        if sys.platform == "win32" and self.hotkey in (K.alt, K.alt_l, K.alt_r):
            kb = self.keyboard.Controller()
            kb.press(self.keyboard.KeyCode.from_vk(0xE8))
            kb.release(self.keyboard.KeyCode.from_vk(0xE8))

    def on_press(self, key, injected=False):
        if injected:  # 程序自己模拟的按键（粘贴时的 Ctrl+V 等），不理会
            return
        key = self.same_key(key)
        if self.capturing and self.mode == "idle":
            self.capturing = False
            self.ui.put(("hotkey", None if key == self.keyboard.Key.esc else self.key_name(key)))
            return
        if self.is_shift(key):
            self.shift_down = True
            if self.mode != "idle":
                self.set_task("translate")
            return
        if self.is_alt(key):
            self.alt_down = True
            if self.mode != "idle":
                self.set_task("edit")
            return
        if key == self.keyboard.Key.esc and self.mode != "idle":
            self.cancel("已取消")
            return
        if key != self.hotkey:
            if self.mode == "hold":
                self.other_key = True  # 按住热键时又按了别的键，说明是在用快捷键（比如 Ctrl+C），这次不录
            return
        if self.key_down:  # 按住不放时系统会不停重复发“按下”，忽略
            return
        self.key_down = True
        self.mask_menu()
        if self.mode == "idle" and self.rec.device is MISSING:
            self.ui.put(("msg", "麦克风没连接"))
            return
        if self.mode == "idle":
            self.mode, self.t_down, self.other_key = "hold", time.perf_counter(), False
            self.task = "translate" if self.shift_down else "edit" if self.alt_down else "dictate"
            self.rec.start()
            beep("start", self.cfg["beep"])
            if self.cfg["mute_others"]:
                self.muter.set(True)
            self.ui.put(("rec", "hold", self.task))
        elif self.mode == "handsfree":
            self.finish()

    def on_release(self, key, injected=False):
        if injected:
            return
        key = self.same_key(key)
        if self.is_shift(key):
            self.shift_down = False
            return
        if self.is_alt(key):
            self.alt_down = False
            return
        if key != self.hotkey:
            return
        self.key_down = False
        if self.mode != "hold":
            return
        if self.other_key:
            self.cancel("")
        elif time.perf_counter() - self.t_down < TAP_SEC:
            self.mode = "handsfree"
            self.ui.put(("rec", "handsfree", self.task))
        else:
            self.finish()

    def cancel(self, msg: str):
        self.mode = "idle"
        self.rec.stop()
        if self.rec.last_pending:
            self.rec.last_pending.unlink(missing_ok=True)
        self.muter.set(False)
        self.ui.put(("msg", msg) if msg else ("hide",))

    def finish(self):
        self.mode = "idle"
        task = self.task
        self.ui.put(("busy",))

        def run():
            time.sleep(self.cfg["tail_ms"] / 1000)  # 多录一点尾音，避免最后一个字被截掉
            pcm = self.rec.stop()
            pending = self.rec.last_pending
            self.muter.set(False)
            beep("stop", self.cfg["beep"])
            self.jobs.put((pcm, time.perf_counter() - self.cfg["tail_ms"] / 1000, task, pending))

        threading.Thread(target=run, daemon=True).start()

    def wait_modifiers_up(self, timeout: float = 1.5):
        """你手上还按着 Shift/Alt 时先别粘贴，不然 Ctrl+V 会变成 Ctrl+Shift+V 之类的别的快捷键。"""
        t_end = time.time() + timeout
        while (self.shift_down or self.alt_down) and time.time() < t_end:
            time.sleep(0.02)

    # ---------- 后台：转写 → 润色 → 粘贴
    def worker(self):
        while True:
            pcm, t_release, task, pending = self.jobs.get()
            try:
                self.process(pcm, t_release, task)
            except Exception as e:
                print(f"[出错] {e}")
            finally:  # 这段处理完了（成功或者正常地失败），硬盘上的临时录音就不需要了
                if pending:
                    pending.unlink(missing_ok=True)

    def recover(self):
        """上次程序意外退出时，还有没处理完的录音：转写出来，放进剪贴板并弹窗，不让你白说。"""
        sr0 = self.cfg["sample_rate"]
        for f in sorted(PENDING.glob("*.try")):  # 上次恢复时又崩了：不再试，只留下 wav
            pcm = np.fromfile(f, dtype=np.int16)
            save_recording(pcm, int(f.stem.split("-")[-1].split(".")[0] or sr0))
            f.unlink(missing_ok=True)
        for f in sorted(PENDING.glob("*.pcm")):
            sr = int(f.stem.split("-")[-1]) if f.stem.split("-")[-1].isdigit() else sr0
            pcm = np.fromfile(f, dtype=np.int16)
            if len(pcm) < sr * 0.5:
                f.unlink(missing_ok=True)
                continue
            trying = f.with_suffix(".pcm.try")
            f.rename(trying)
            try:
                wav = save_recording(pcm, sr)
                text, t = self.pipe.run(pcm, sr, "dictate")
                if text:
                    import pyperclip

                    pyperclip.copy(text)
                    print(f"[找回了上次没来得及输入的 {len(pcm) / sr:.0f} 秒录音，已放进剪贴板]\n  → {text}")
                    log_history("dictate", wav, t, text)
                    self.ui.put(("copy", text))
            except Exception as e:
                print(f"[找回上次的录音失败，录音保存在 recordings/ 里] {e}")
            trying.unlink(missing_ok=True)

    def process(self, pcm, t_release, task):
        """一段录音：转写 → 润色 → 粘贴。"""
        wav = save_recording(pcm, self.cfg["sample_rate"])  # 出问题时可以用 --file 复现
        selected = ""
        if task == "edit":
            self.wait_modifiers_up()
            selected = selected_text()
            if not selected.strip():
                self.ui.put(("msg", "先选中要改的文字"))
                return
        try:
            text, t = self.pipe.run(pcm, self.cfg["sample_rate"], task, selected)
        except Exception as e:
            print(f"[出错] {e}")
            self.ui.put(("msg", "出错了，详情看控制台"))
            return
        if text is None:
            print(f"（跳过：{t.get('skip')}）")
            log_history(task, wav, t, None)
            self.ui.put(("msg", "没听到声音" if len(pcm) == 0 or "声音" in t["skip"] else "没识别到内容"))
            return
        self.wait_modifiers_up()
        t2 = time.perf_counter()
        if task == "edit" or has_text_cursor():
            paste(text, self.cfg["restore_clipboard"])
        else:  # 光标不在输入框里：不粘贴，放进剪贴板并弹出小窗
            import pyperclip

            pyperclip.copy(text)
            self.ui.put(("copy", text))
        t3 = time.perf_counter()
        if task == "dictate" and self.learner and self.cfg["learn"]:
            self.learner.pasted(text)  # 接下来 2 分钟留意你有没有手动改它
        total = t3 - t_release
        info = f"{fmt_timing(t, t3 - t2)} | 松手到出字 {total:.2f}s"
        print(info)
        print(f"  {'指令' if task == 'edit' else '原始'}：{t.get('raw')}")
        print(f"  → {text}")
        log_history(task, wav, {**t, "total": total}, text)
        self.ui.put(("done", text, total, info))

    # ---------- 界面刷新（每 40ms 一次，在主线程里）
    def tick(self):
        try:
            while True:
                ev = self.ui.get_nowait()
                kind = ev[0]
                if kind in ("done", "msg", "hide", "learned") and self.mode != "idle":
                    # 已经在录下一句了：结果只记进“最近”，不打断悬浮条
                    if kind == "done":
                        self.add_history(ev[1], ev[3])
                    if kind == "learned":
                        self.refresh_learned()
                    continue
                if kind == "rec":
                    _, sub, task = ev
                    self.overlay.recording(sub, task)
                    what = {"dictate": "录音中", "translate": "翻译模式", "edit": "改写模式"}[task]
                    self.set_status("rec", f"{what}（按住）" if sub == "hold" else f"{what}，再按一下结束")
                elif kind == "busy":
                    self.overlay.busy()
                    self.set_status("busy")
                elif kind == "done":
                    _, text, total, info = ev
                    self.overlay.hide()
                    self.set_status("ready")
                    self.add_history(text, f"松手到出字 {total:.2f}s")
                elif kind == "copy":
                    self.copy_card.show(ev[1])
                elif kind == "msg":
                    self.overlay.message(ev[1])
                    self.set_status("ready")
                elif kind == "hide":
                    self.overlay.hide()
                    self.set_status("ready")
                elif kind == "learned":
                    self.overlay.message(f"学会了：{ev[2]}", 1.6)
                    self.refresh_learned()
                elif kind == "mic":  # 换了麦克风（你选的，或者插拔后自动重连的）：刷新列表和“正在用”
                    self.mic_names = [name for _, name in list_inputs(self.rec.sd)]
                    self.mic.config(values=["自动"] + self.mic_names)
                    self.update_howto()
                elif kind == "hotkey":
                    self.finish_capture(ev[1])
        except queue.Empty:
            pass
        except Exception as e:  # 处理某条消息出错（比如刷新麦克风列表失败）：记下来，tick 照常继续
            print(f"[界面更新出错] {type(e).__name__}: {e}")
        try:  # 画界面出错也不能让 tick 停掉，否则胶囊、状态、历史从此都不再更新
            self.draw_meter()
            self.overlay.draw(self.rec.level)
        except Exception as e:
            if not getattr(self, "_draw_err", False):
                self._draw_err = True
                print(f"[界面绘制出错] {type(e).__name__}: {e}")
        self.root.after(40, self.tick)

    def run(self):
        try:
            self.root.mainloop()
        finally:
            self.muter.restore_now()  # 万一正在录音时关窗口，把别的程序的声音还回去


# ---------------------------------------------------------------- 开机自启
APP_ID = "LiteTypeless"
MAC_AGENT = Path.home() / "Library" / "LaunchAgents" / "com.litetypeless.plist"


def autostart_command() -> list[str]:
    """开机时要执行的命令。带 --background：启动后窗口最小化，不会每次开机都弹出来。"""
    if FROZEN and MAC:  # .../LiteTypeless.app/Contents/MacOS/LiteTypeless → 打开整个 .app
        return ["/usr/bin/open", "-a", str(Path(sys.executable).parents[2]), "--args", "--background"]
    if FROZEN:
        return [sys.executable, "--background"]
    py = Path(sys.executable)
    if WIN and py.with_name("pythonw.exe").exists():  # pythonw：不带黑色控制台窗口
        py = py.with_name("pythonw.exe")
    return [str(py), str(Path(__file__).resolve()), "--background"]


def get_autostart() -> bool:
    try:
        if WIN:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run") as k:
                winreg.QueryValueEx(k, APP_ID)
                return True
        if MAC:
            return MAC_AGENT.exists()
    except OSError:
        pass
    return False


def set_autostart(on: bool):
    """Windows：写进“当前用户登录时运行”的注册表项；Mac：放一个登录项（LaunchAgent）。只影响你这个账户。"""
    if WIN:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run", 0,
                            winreg.KEY_SET_VALUE) as k:
            if on:
                winreg.SetValueEx(k, APP_ID, 0, winreg.REG_SZ, subprocess.list2cmdline(autostart_command()))
            else:
                try:
                    winreg.DeleteValue(k, APP_ID)
                except FileNotFoundError:
                    pass
    elif MAC:
        import plistlib

        if on:
            MAC_AGENT.parent.mkdir(parents=True, exist_ok=True)
            MAC_AGENT.write_bytes(plistlib.dumps({"Label": "com.litetypeless", "ProgramArguments": autostart_command(),
                                                  "RunAtLoad": True}))
        else:
            MAC_AGENT.unlink(missing_ok=True)


def already_running() -> bool:
    """已经开着一个了吗？开着两个的话，按一次热键会粘贴两遍、静音也会互相打架。"""
    global _instance_lock
    try:
        if WIN:
            import ctypes

            _instance_lock = ctypes.windll.kernel32.CreateMutexW(None, False, "LiteTypelessSingleInstance")
            return ctypes.windll.kernel32.GetLastError() == 183  # ERROR_ALREADY_EXISTS
        import fcntl

        _instance_lock = open(BASE / ".lock", "w")
        fcntl.flock(_instance_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except OSError:
        return True
    except Exception:
        return False  # 判断不了时照常启动


def run_app(background: bool = False):
    if already_running():
        print("已经有一个 Lite Typeless 在运行了，这个不再启动。")
        if not background:
            import tkinter as tk
            from tkinter import messagebox

            r = tk.Tk()
            r.withdraw()
            messagebox.showinfo("Lite Typeless", "Lite Typeless 已经在运行了（看看任务栏或右下角）。")
            r.destroy()
        return
    if sys.platform == "win32":
        import ctypes

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # 高分屏上界面不模糊
        except Exception:
            pass
    cfg = load_config()
    pipe = Pipeline(cfg)
    print("连接 API 中…")
    pipe.warmup()
    threading.Thread(target=pipe.keepalive_loop, daemon=True).start()
    app = App(cfg, pipe)
    if background:  # 开机自启：窗口最小化，在后台待命
        app.root.iconify()
    print(f"就绪 ✅  按住 [{cfg['hotkey']}] 说话，松开即输入；轻按一下 = 免提。关闭窗口即退出。")
    app.run()


def mac_trusted() -> bool:
    """Mac：监听热键、模拟 Cmd+V、读输入框都要“辅助功能”权限。没有的话弹出系统的授权提示。"""
    try:
        from ApplicationServices import AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt

        return bool(AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True}))
    except Exception:
        return True


def ask_api_key(env_name: str) -> bool:
    """第一次打开、还没有 API key 时，弹一个小窗让你粘贴，存进 .env（只存在本机）。"""
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("Lite Typeless：设置 API key")
    root.resizable(False, False)
    got = {"ok": False}
    f = ttk.Frame(root, padding=18)
    f.pack()
    ttk.Label(f, text="第一次使用：请粘贴你的 Groq API key").pack(anchor="w")
    ttk.Label(f, text="在 https://console.groq.com/keys 免费创建，只保存在本机的 .env 文件里",
              foreground="#777").pack(anchor="w", pady=(2, 10))
    e = ttk.Entry(f, width=56, show="•")
    e.pack(fill="x")
    e.focus_set()

    def save(_=None):
        key = e.get().strip()
        if key:
            with open(BASE / ".env", "a", encoding="utf-8") as fh:
                fh.write(f"\n{env_name}={key}\n")
            os.environ[env_name] = key
            got["ok"] = True
            root.destroy()

    ttk.Button(f, text="保存并启动", command=save).pack(anchor="e", pady=(12, 0))
    root.bind("<Return>", save)
    root.mainloop()
    return got["ok"]


def main():
    if sys.stdout is None:  # 打包成没有黑窗口的程序时，把打印的内容写进日志文件
        sys.stdout = sys.stderr = open(BASE / "lite-typeless.log", "a", encoding="utf-8", buffering=1)
    for name in EDITABLE:  # 打包版第一次运行：把默认的规则、词表放到 exe 旁边，方便你改
        if not (BASE / name).exists() and (BUNDLE / name).exists():
            (BASE / name).write_bytes((BUNDLE / name).read_bytes())
    if hasattr(sys.stdout, "reconfigure"):  # 防止 Windows 控制台编码问题导致中文/emoji 打印报错
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    load_env(BASE / ".env")
    ap = argparse.ArgumentParser(description="Lite Typeless")
    ap.add_argument("--file", help="用一个 wav 文件测试，不启动热键")
    ap.add_argument("--mics", action="store_true", help="列出麦克风并测试哪个有声音")
    ap.add_argument("--background", action="store_true", help="启动后窗口最小化（开机自启用）")
    args = ap.parse_args()
    try:
        if args.mics:
            show_mics()
        elif args.file:
            run_file(args.file)
        else:
            env = load_config()["api_key_env"]
            if not os.environ.get(env) and not ask_api_key(env):
                return
            run_app(args.background)
    except KeyboardInterrupt:
        print("\n已退出")


if __name__ == "__main__":
    main()

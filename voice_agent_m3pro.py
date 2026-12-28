#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROSMASTER M3 PRO 语音 Agent 控机（单文件版，含拼音唤醒词匹配）

功能：
  1. 语音唤醒 / 连续对话（Vosk 离线中文识别；唤醒词按拼音匹配）
  2. 大模型任务规划 + 工具调用（OpenAI 兼容接口；支持 DeepSeek / 通义千问）
  3. ROS2 工具：底盘移动、Nav2 导航、相机拍照 + 视觉理解、电量读取
  4. 语音播报（edge-tts 优先，pyttsx3 回退）

新增：
  - 唤醒词按拼音匹配，例如“小亚 / 小呀 / 小鸭”都能唤醒；
  - DeepSeek 配置支持（DEEPSEEK_API_KEY）；
  - 视觉模型可单独配置提供商（VISION_API_KEY / VISION_BASE_URL / VISION_MODEL）。

机器人上运行前提：
  - 在 Orin NX 上，已 source ROS2 环境（/opt/ros/humble/setup.bash）
  - 已启动官方底盘节点；若要导航，已启动雷达/建图或地图+定位+Nav2
  - 已启动相机驱动（默认话题 /camera/color/image_raw）
  - 安装依赖（见下）
  - 已设置大模型 API Key

依赖安装（机器人上）：
  sudo apt install -y ffmpeg libportaudio2 python3-sounddevice python3-opencv
  python3 -m pip install -U openai vosk edge-tts pyttsx3 pypinyin

Vosk 中文模型（下载一次）：
  wget https://alphacephei.com/vosk/models/vosk-model-small-cn-0.22.zip
  unzip vosk-model-small-cn-0.22.zip -d ~/

环境变量（以通义千问为例）：
  export DASHSCOPE_API_KEY=sk-xxxx
  export OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
  export LLM_MODEL=qwen-plus
  export VISION_MODEL=qwen-vl-plus

环境变量（以 DeepSeek 为例；DeepSeek 官方 API 主要是文本，视觉需另配）：
  export DEEPSEEK_API_KEY=sk-xxxx
  export OPENAI_BASE_URL=https://api.deepseek.com
  export LLM_MODEL=deepseek-chat
  # 视觉可单独使用通义千问：
  export VISION_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
  export VISION_API_KEY=sk-xxxx
  export VISION_MODEL=qwen-vl-plus

可选：
  export PLACES='{"桌子":[1.0, 2.0, 0], "门口":[3.0, 0.0, 90]}'
  export WAKE_WORDS='你好小亚,小亚,你好亚博,亚博,hello yahboom'
  export MIC_DEVICE=               # 例如 1 或设备名；先看 sd.query_devices()
  export VAD_THRESHOLD=350

运行：
  python3 voice_agent_m3pro.py

无语音测试：
  python3 voice_agent_m3pro.py --text
  python3 voice_agent_m3pro.py --text --dry-run

说明：
  - 本脚本做“语音 -> 大模型 -> 导航/移动/拍照/说话”的高层控制，
    不直接写电机/舵机；底层由官方 ROS2 节点完成。
  - 机械臂抓取未内置（不同镜像接口差异大），可按官方 M3Pro_demo /
    arm_kin get_kinemarics 的接口，在 _execute_tool 里增加 grab() 工具。
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional

# 唤醒词拼音匹配（可选依赖；未安装时退化为精确字符匹配）
try:
    from pypinyin import lazy_pinyin as _lazy_pinyin
    from pypinyin import Style as _PinyinStyle

    _HAS_PYPINYIN = True
except ImportError:
    _lazy_pinyin = None
    _PinyinStyle = None
    _HAS_PYPINYIN = False


# ----------------------------- 配置 -----------------------------

_OPENAI_KEY = os.getenv("OPENAI_API_KEY")
_DASHSCOPE_KEY = os.getenv("DASHSCOPE_API_KEY")
_DEEPSEEK_KEY = os.getenv("DEEPSEEK_API_KEY")

API_KEY = (_OPENAI_KEY or _DASHSCOPE_KEY or _DEEPSEEK_KEY or "").strip()

# 没有显式设置 OPENAI_BASE_URL 时：如果只提供了 DEEPSEEK_API_KEY，就默认走 DeepSeek
_DEEPSEEK_ONLY = bool(_DEEPSEEK_KEY) and not (_OPENAI_KEY or _DASHSCOPE_KEY)
BASE_URL = (
    os.getenv("OPENAI_BASE_URL")
    or (
        "https://api.deepseek.com"
        if _DEEPSEEK_ONLY
        else "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
).strip()
LLM_MODEL = (
    os.getenv("LLM_MODEL") or ("deepseek-chat" if _DEEPSEEK_ONLY else "qwen-plus")
).strip()

# 视觉模型可以单独配置提供商；未单独配置时沿用 LLM 的 Key 与地址
VISION_API_KEY = (os.getenv("VISION_API_KEY") or API_KEY).strip()
VISION_BASE_URL = (os.getenv("VISION_BASE_URL") or BASE_URL).strip()
VISION_MODEL = os.getenv("VISION_MODEL", "qwen-vl-plus").strip()

CMD_VEL_TOPIC = os.getenv("CMD_VEL_TOPIC", "/cmd_vel")
BATTERY_TOPIC = os.getenv("BATTERY_TOPIC", "/battery")
CAMERA_TOPIC = os.getenv("CAMERA_TOPIC", "/camera/color/image_raw")
NAV_ACTION = os.getenv("NAV_ACTION", "navigate_to_pose")

VOSK_MODEL_PATH = os.path.expanduser(
    os.getenv("VOSK_MODEL_PATH", "~/vosk-model-small-cn-0.22")
)
TTS_VOICE = os.getenv("TTS_VOICE", "zh-CN-XiaoxiaoNeural")

MAX_LINEAR_SPEED = float(os.getenv("MAX_LINEAR_SPEED", "0.15"))   # m/s
MAX_ANGULAR_SPEED = float(os.getenv("MAX_ANGULAR_SPEED", "0.4"))  # rad/s
MAX_DRIVE_SECONDS = float(os.getenv("MAX_DRIVE_SECONDS", "3.0"))
MAX_TOOL_ROUNDS = int(os.getenv("MAX_TOOL_ROUNDS", "6"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
ACTIVE_SECONDS = float(os.getenv("ACTIVE_SECONDS", "25"))

WAKE_WORDS = [
    w.strip()
    for w in os.getenv(
        "WAKE_WORDS", "你好小亚,小亚,你好亚博,亚博,hello yahboom"
    ).split(",")
    if w.strip()
]


# ----------------------------- 文本 / 拼音匹配 -----------------------------

def normalize_text(text: str) -> str:
    """去掉空白并转小写。"""
    return "".join(str(text).split()).lower()


def _char_pinyin(ch: str) -> str:
    """单个字符转拼音（无音调）；英文/数字原样保留，标点忽略。"""
    if "\u4e00" <= ch <= "\u9fff":
        if _HAS_PYPINYIN:
            try:
                result = _lazy_pinyin(ch, style=_PinyinStyle.NORMAL, errors="ignore")
                if result:
                    return result[0].lower()
            except Exception:  # noqa: BLE001
                pass
        return ch.lower()
    if ch.isalnum():
        return ch.lower()
    return ""


def pinyin_flat(text: str) -> str:
    """把文本转成无空格、无音调的拼音串；英文按原文保留。"""
    return "".join(_char_pinyin(ch) for ch in str(text) if not ch.isspace())


def _pinyin_items(text: str) -> List[tuple]:
    items = []
    for ch in str(text):
        py = _char_pinyin(ch)
        if py:
            items.append((py, ch))
    return items


def strip_wake(text: str, wakes: List[str]) -> str:
    """
    去掉文本开头的唤醒词。
    按拼音匹配，因此“小鸭/小呀”都能当作“小亚”去掉。
    """
    items = _pinyin_items(text)
    flat = "".join(py for py, _ in items)
    matched = ""
    for wake in wakes:
        wp = pinyin_flat(wake)
        if wp and flat.startswith(wp) and len(wp) > len(matched):
            matched = wp

    if matched:
        acc = 0
        cut = 0
        for py, _ in items:
            acc += len(py)
            cut += 1
            if acc >= len(matched):
                break
        if acc == len(matched):
            return "".join(ch for _, ch in items[cut:])

    # 退化：精确字符去掉开头的唤醒词
    for wake in sorted(wakes, key=lambda w: -len(w)):
        nw = normalize_text(wake)
        if nw and normalize_text(text).startswith(nw):
            plain = "".join(ch for ch in str(text) if not ch.isspace())
            if plain.lower().startswith(nw):
                return plain[len(nw):]
    return text


def is_wake(text: str, wakes: List[str]) -> bool:
    """按拼音判断是否包含唤醒词。"""
    flat = pinyin_flat(text)
    for wake in wakes:
        wp = pinyin_flat(wake)
        if wp and wp in flat:
            return True
    return False


def load_places() -> Dict[str, Dict[str, float]]:
    """
    解析 PLACES，例如：
    {"桌子": [1.0, 2.0, 0], "门口": [3.0, 0.0, 90]}
    """
    raw = os.getenv("PLACES", "").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except Exception as exc:  # noqa: BLE001
        print(f"[配置] PLACES 解析失败，已忽略：{exc}")
        return {}

    places: Dict[str, Dict[str, float]] = {}
    if not isinstance(data, dict):
        print("[配置] PLACES 必须是 JSON 对象")
        return {}
    for name, value in data.items():
        try:
            if isinstance(value, dict):
                places[str(name)] = {
                    "x": float(value.get("x", 0.0)),
                    "y": float(value.get("y", 0.0)),
                    "yaw_deg": float(value.get("yaw_deg", 0.0)),
                }
            elif isinstance(value, (list, tuple)) and len(value) >= 2:
                places[str(name)] = {
                    "x": float(value[0]),
                    "y": float(value[1]),
                    "yaw_deg": float(value[2]) if len(value) >= 3 else 0.0,
                }
            else:
                raise ValueError("格式不正确")
        except Exception as exc:  # noqa: BLE001
            print(f"[配置] 地点 '{name}' 解析失败，已忽略：{exc}")
    return places


def build_system_prompt(places: Dict[str, Dict[str, float]]) -> str:
    if places:
        lines = []
        for name, p in places.items():
            lines.append(
                f"- {name}: x={p['x']:.2f}, y={p['y']:.2f}, yaw={p['yaw_deg']:.0f}°"
            )
        place_text = "\n".join(lines)
    else:
        place_text = "（未配置已知地点）"

    return f"""你是 ROSMASTER M3 PRO 机器人的语音控制助手。你通过调用工具控制真实的机器人。

可用能力：
- get_battery：读取电池电压和估算电量
- drive：让底盘短距离移动/转向（方向 + 秒数）
- stop：立即停止移动
- navigate_to：让 Nav2 导航到地图上的指定坐标
- go_to_place：导航到已命名的地点
- look：拍一张相机照片并用视觉模型理解画面

已知地点（地图坐标系）：
{place_text}

规则：
1. 最终回答会被直接语音播报，请用简洁自然的中文，1~2 句话，不要使用 Markdown。
2. 需要移动、导航、观察时先调用对应工具；绝不要声称做了没有调用工具的动作。
3. 导航只允许使用已知地点或用户明确给出的坐标；不知道坐标就先询问，或先用 look 观察。
4. 如果是“看看/看看这是什么/描述一下”之类的请求，调用 look。
5. 移动要保守、缓慢，每次 drive 不超过 3 秒；不确定安全时先询问。
6. 如果工具返回失败，如实解释原因，不要编造成功。
7. 当前版本暂不支持机械臂抓取，遇到抓取请求请说明并提供替代建议。
8. 你不是聊天机器人的角色扮演，你的职责是安全、准确地控制这台机器人。
"""


# ----------------------------- 语音输出 -----------------------------

class Speaker:
    def __init__(self) -> None:
        self.backend = os.getenv("TTS_BACKEND", "auto").strip().lower()
        self.engine = None
        self._pyttsx3_failed = False

    def speak(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        print(f"🤖 {text}")
        if self.backend in ("auto", "edge"):
            if self._edge_speak(text):
                return
        if self.backend in ("auto", "pyttsx3", "espeak"):
            self._pyttsx3_speak(text)

    def _edge_speak(self, text: str) -> bool:
        try:
            import edge_tts
        except ImportError:
            print("[TTS] 未安装 edge-tts，尝试 pyttsx3")
            return False
        path = os.path.join(tempfile.gettempdir(), f"m3pro_tts_{os.getpid()}.mp3")

        async def _save() -> None:
            communicate = edge_tts.Communicate(text, TTS_VOICE)
            await communicate.save(path)

        try:
            asyncio.run(_save())
        except Exception as exc:  # noqa: BLE001
            print(f"[TTS] edge-tts 失败：{exc}")
            return False

        players = [
            ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path],
            ["mpv", "--no-video", "--really-quiet", path],
            ["mpg123", "-q", path],
        ]
        for cmd in players:
            if shutil.which(cmd[0]):
                try:
                    subprocess.run(
                        cmd,
                        check=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return True
                except Exception as exc:  # noqa: BLE001
                    print(f"[TTS] 播放失败（{cmd[0]}）：{exc}")
        print("[TTS] 没有可用的音频播放器，请安装 ffmpeg")
        return False

    def _pyttsx3_speak(self, text: str) -> None:
        if self._pyttsx3_failed:
            return
        try:
            import pyttsx3

            if self.engine is None:
                self.engine = pyttsx3.init()
                self.engine.setProperty("rate", 180)
                try:
                    for voice in self.engine.getProperty("voices"):
                        vid = (getattr(voice, "id", "") or "").lower()
                        vname = (getattr(voice, "name", "") or "").lower()
                        if "zh" in vid or "chinese" in vname or "中文" in vname:
                            self.engine.setProperty("voice", voice.id)
                            break
                except Exception:  # noqa: BLE001
                    pass
            self.engine.say(text)
            self.engine.runAndWait()
        except Exception as exc:  # noqa: BLE001
            self._pyttsx3_failed = True
            print(f"[TTS] pyttsx3 不可用：{exc}")


# ----------------------------- 语音输入 -----------------------------

class VoskListener:
    def __init__(self) -> None:
        try:
            import sounddevice as sd  # noqa: F401
            import vosk
        except ImportError as exc:
            raise SystemExit(
                "缺少语音依赖，请安装：sudo apt install -y libportaudio2 "
                "python3-sounddevice && pip3 install vosk"
            ) from exc

        if not os.path.isdir(VOSK_MODEL_PATH):
            raise SystemExit(
                f"找不到 Vosk 中文模型：{VOSK_MODEL_PATH}\n"
                "请下载并解压：\n"
                "  wget https://alphacephei.com/vosk/models/vosk-model-small-cn-0.22.zip\n"
                "  unzip vosk-model-small-cn-0.22.zip -d ~/\n"
                "或通过 VOSK_MODEL_PATH 指定模型目录。"
            )

        vosk.SetLogLevel(-1)
        self.vosk = vosk
        self.model = vosk.Model(VOSK_MODEL_PATH)
        self.samplerate = int(os.getenv("MIC_SAMPLE_RATE", "16000"))
        self.blocksize = 800  # 50ms
        self.threshold = float(os.getenv("VAD_THRESHOLD", "350"))
        self.silence_seconds = float(os.getenv("SILENCE_SECONDS", "1.0"))
        self.max_utterance = float(os.getenv("MAX_UTTERANCE_SECONDS", "8.0"))
        self.listen_timeout = float(os.getenv("LISTEN_TIMEOUT", "25.0"))
        dev = os.getenv("MIC_DEVICE", "").strip()
        if dev == "":
            self.device = None
        else:
            try:
                self.device = int(dev)
            except ValueError:
                self.device = dev

    def listen(self) -> str:
        """等待一个语音片段，返回识别文本（无语音时返回空字符串）。"""
        import numpy as np
        import sounddevice as sd

        frames: List[bytes] = []
        speaking = False
        silence_time = 0.0
        started = time.time()
        speech_started = 0.0
        block_duration = self.blocksize / self.samplerate

        try:
            stream = sd.RawInputStream(
                samplerate=self.samplerate,
                blocksize=self.blocksize,
                dtype="int16",
                channels=1,
                device=self.device,
            )
            with stream:
                while True:
                    data, _overflowed = stream.read(self.blocksize)
                    raw = bytes(data)
                    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
                    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0

                    if not speaking:
                        if rms >= self.threshold:
                            speaking = True
                            speech_started = time.time()
                            frames = [raw]
                            silence_time = 0.0
                        elif time.time() - started >= self.listen_timeout:
                            return ""
                    else:
                        frames.append(raw)
                        if rms < self.threshold:
                            silence_time += block_duration
                        else:
                            silence_time = 0.0
                        if silence_time >= self.silence_seconds:
                            break
                        if time.time() - speech_started >= self.max_utterance:
                            break
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"麦克风录音失败：{exc}") from exc

        audio = b"".join(frames)
        if len(audio) < int(self.samplerate * 2 * 0.3):
            return ""
        rec = self.vosk.KaldiRecognizer(self.model, self.samplerate)
        rec.AcceptWaveform(audio)
        result = json.loads(rec.FinalResult())
        return normalize_text(result.get("text", ""))


# ----------------------------- ROS2 控制桥接 -----------------------------

class RobotBridge:
    """把 ROS2 的底盘、导航、相机、电量接口包装成简单方法。"""

    def __init__(self) -> None:
        try:
            import rclpy
            from geometry_msgs.msg import Twist
            from rclpy.executors import MultiThreadedExecutor
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import Image
            from std_msgs.msg import Float32
        except ImportError as exc:
            raise SystemExit(
                "无法导入 ROS2 组件。请在机器人上先执行：\n"
                "  source /opt/ros/humble/setup.bash\n"
                "并确保在正确的 Python 环境中运行。"
            ) from exc

        self.rclpy = rclpy
        self.Twist = Twist
        rclpy.init()
        self.node = rclpy.create_node("m3pro_voice_agent")

        self._battery_lock = threading.Lock()
        self._battery_voltage: Optional[float] = None
        self._battery_time = 0.0

        self._frame_lock = threading.Lock()
        self._image_msg = None
        self._image_seq = 0
        self._cv_bridge = None

        self._cmd_pub = self.node.create_publisher(Twist, CMD_VEL_TOPIC, 10)
        self.node.create_subscription(Float32, BATTERY_TOPIC, self._on_battery, 10)
        self.node.create_subscription(
            Image, CAMERA_TOPIC, self._on_image, qos_profile_sensor_data
        )

        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(self.node)
        self._spin_thread = threading.Thread(
            target=self._spin, name="ros2-spin", daemon=True
        )
        self._spin_thread.start()
        self._nav_client = None
        time.sleep(0.5)

    def _spin(self) -> None:
        try:
            self.executor.spin()
        except Exception:  # noqa: BLE001
            pass

    def _on_battery(self, msg: Any) -> None:
        with self._battery_lock:
            self._battery_voltage = float(msg.data)
            self._battery_time = time.time()

    def _on_image(self, msg: Any) -> None:
        with self._frame_lock:
            self._image_msg = msg
            self._image_seq += 1

    # ---------- 基础能力 ----------

    def get_battery(self) -> Dict[str, Any]:
        with self._battery_lock:
            voltage = self._battery_voltage
            ts = self._battery_time
        if voltage is None:
            return {
                "ok": False,
                "error": "尚未收到电池数据，请确认底盘控制节点已启动，话题为 /battery",
            }
        percent = max(0.0, min(100.0, (voltage - 10.3) / (12.6 - 10.3) * 100.0))
        result: Dict[str, Any] = {
            "ok": True,
            "voltage": round(voltage, 2),
            "percent": round(percent, 1),
            "note": "电量是按 10.3V~12.6V 线性估算，仅供参考",
        }
        if time.time() - ts > 10:
            result["stale_seconds"] = round(time.time() - ts, 1)
        return result

    def stop(self) -> Dict[str, Any]:
        msg = self.Twist()
        for _ in range(3):
            self._cmd_pub.publish(msg)
            time.sleep(0.03)
        return {"ok": True, "message": "已停止"}

    def drive(self, direction: str, seconds: float) -> Dict[str, Any]:
        aliases = {
            "forward": "forward",
            "backward": "backward",
            "strafe_left": "strafe_left",
            "strafe_right": "strafe_right",
            "turn_left": "turn_left",
            "turn_right": "turn_right",
            "前进": "forward",
            "后退": "backward",
            "左移": "strafe_left",
            "右移": "strafe_right",
            "左转": "turn_left",
            "右转": "turn_right",
        }
        key = str(direction).strip().lower()
        key = aliases.get(key) or aliases.get(str(direction).strip())
        if key is None:
            raise ValueError(
                f"未知方向 '{direction}'，可用：forward/backward/strafe_left/"
                "strafe_right/turn_left/turn_right"
            )

        seconds = float(seconds)
        if seconds <= 0:
            raise ValueError("seconds 必须大于 0")
        clamped = False
        if seconds > MAX_DRIVE_SECONDS:
            seconds = MAX_DRIVE_SECONDS
            clamped = True

        twist = self.Twist()
        if key == "forward":
            twist.linear.x = MAX_LINEAR_SPEED
        elif key == "backward":
            twist.linear.x = -MAX_LINEAR_SPEED
        elif key == "strafe_left":
            twist.linear.y = MAX_LINEAR_SPEED
        elif key == "strafe_right":
            twist.linear.y = -MAX_LINEAR_SPEED
        elif key == "turn_left":
            twist.angular.z = MAX_ANGULAR_SPEED
        elif key == "turn_right":
            twist.angular.z = -MAX_ANGULAR_SPEED

        print(f"  [底盘] {key} {seconds:.1f}s")
        try:
            end = time.time() + seconds
            while time.time() < end:
                self._cmd_pub.publish(twist)
                time.sleep(0.05)
        finally:
            self.stop()
        return {
            "ok": True,
            "direction": key,
            "seconds": round(seconds, 2),
            "clamped": clamped,
        }

    def capture_image(self, timeout: float = 5.0) -> Any:
        import cv2  # noqa: F401
        from cv_bridge import CvBridge

        with self._frame_lock:
            seq = self._image_seq
        deadline = time.time() + timeout
        msg = None
        while time.time() < deadline:
            with self._frame_lock:
                if self._image_seq != seq and self._image_msg is not None:
                    msg = self._image_msg
                    break
            time.sleep(0.02)
        if msg is None:
            raise RuntimeError(
                f"未收到相机图像，请确认相机驱动已启动，话题为 {CAMERA_TOPIC}"
            )
        if self._cv_bridge is None:
            self._cv_bridge = CvBridge()
        frame = self._cv_bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        return frame

    # ---------- Nav2 ----------

    @staticmethod
    def _wait_future(future: Any, timeout: float) -> Any:
        deadline = time.time() + timeout
        while not future.done():
            if time.time() > deadline:
                raise TimeoutError("等待结果超时")
            time.sleep(0.02)
        return future.result()

    def navigate_to(self, x: float, y: float, yaw_deg: float = 0.0) -> Dict[str, Any]:
        from action_msgs.msg import GoalStatus
        from geometry_msgs.msg import PoseStamped
        from rclpy.action import ActionClient

        try:
            from nav2_msgs.action import NavigateToPose
        except ImportError as exc:
            raise RuntimeError(
                "缺少 nav2_msgs，无法导航。请确认 Nav2 已安装并在 ROS2 环境中运行"
            ) from exc

        if self._nav_client is None:
            self._nav_client = ActionClient(self.node, NavigateToPose, NAV_ACTION)
        if not self._nav_client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError(
                f"Nav2 动作服务 {NAV_ACTION} 不可用：请先启动建图/定位和 Nav2"
            )

        yaw = math.radians(float(yaw_deg))
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.node.get_clock().now().to_msg()
        goal.pose.pose.position.x = float(x)
        goal.pose.pose.position.y = float(y)
        goal.pose.pose.position.z = 0.0
        goal.pose.pose.orientation.x = 0.0
        goal.pose.pose.orientation.y = 0.0
        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)

        print(f"  [导航] 目标 x={x:.2f}, y={y:.2f}, yaw={yaw_deg:.0f}°")
        send_future = self._nav_client.send_goal_async(goal)
        goal_handle = self._wait_future(send_future, timeout=10.0)
        if not goal_handle.accepted:
            raise RuntimeError("导航目标被拒绝")

        timeout = float(os.getenv("NAV_TIMEOUT", "120"))
        try:
            result_future = goal_handle.get_result_async()
            result = self._wait_future(result_future, timeout=timeout)
        except TimeoutError:
            try:
                goal_handle.cancel_goal_async()
            except Exception:  # noqa: BLE001
                pass
            self.stop()
            raise RuntimeError(f"导航超时（{timeout:.0f}s），已取消")

        if result.status != GoalStatus.STATUS_SUCCEEDED:
            self.stop()
            raise RuntimeError(f"导航失败，状态码 {result.status}")
        self.stop()
        return {
            "ok": True,
            "x": round(float(x), 2),
            "y": round(float(y), 2),
            "yaw_deg": round(float(yaw_deg), 1),
        }

    def shutdown(self) -> None:
        try:
            self.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.executor.shutdown()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass


class DummyBridge:
    """--dry-run 用：不需要 ROS，仅测试大模型 Agent 流程。"""

    def get_battery(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "voltage": 11.8,
            "percent": 65.2,
            "note": "dry-run 模拟数据",
        }

    def stop(self) -> Dict[str, Any]:
        return {"ok": True, "message": "已停止（模拟）"}

    def drive(self, direction: str, seconds: float) -> Dict[str, Any]:
        print(f"  [模拟底盘] {direction} {seconds:.1f}s")
        return {
            "ok": True,
            "direction": direction,
            "seconds": float(seconds),
            "dry_run": True,
        }

    def navigate_to(self, x: float, y: float, yaw_deg: float = 0.0) -> Dict[str, Any]:
        print(f"  [模拟导航] x={x}, y={y}, yaw={yaw_deg}")
        return {
            "ok": True,
            "x": float(x),
            "y": float(y),
            "yaw_deg": float(yaw_deg),
            "dry_run": True,
        }

    def shutdown(self) -> None:
        pass


# ----------------------------- 大模型 Agent -----------------------------

TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_battery",
            "description": "读取机器人电池电压和估算电量百分比",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "drive",
            "description": (
                "让机器人底盘按指定方向短距离移动或转向。"
                "适合微调位置；长距离请用导航。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {
                        "type": "string",
                        "enum": [
                            "forward",
                            "backward",
                            "strafe_left",
                            "strafe_right",
                            "turn_left",
                            "turn_right",
                        ],
                        "description": "移动方向",
                    },
                    "seconds": {
                        "type": "number",
                        "description": "持续时间（秒），建议 0.3~3",
                    },
                },
                "required": ["direction", "seconds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stop",
            "description": "立即停止底盘移动",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "navigate_to",
            "description": "使用 Nav2 导航到地图坐标系中的指定点",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "目标 x（米）"},
                    "y": {"type": "number", "description": "目标 y（米）"},
                    "yaw_deg": {
                        "type": "number",
                        "description": "到达后的朝向角（度），可选，默认 0",
                    },
                },
                "required": ["x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "go_to_place",
            "description": "导航到系统里已经配置好的命名地点，例如“桌子”“门口”",
            "parameters": {
                "type": "object",
                "properties": {
                    "place": {
                        "type": "string",
                        "description": "地点名称，必须在已知地点列表中",
                    }
                },
                "required": ["place"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "look",
            "description": "拍一张相机照片并用视觉模型理解当前画面",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "希望视觉模型重点回答的问题，可选",
                    }
                },
                "required": [],
            },
        },
    },
]


class VoiceAgent:
    def __init__(self, bridge: Any, places: Dict[str, Dict[str, float]]) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise SystemExit("缺少 openai SDK，请运行：pip3 install -U openai") from exc

        self.client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
        self.vision_client = OpenAI(
            api_key=VISION_API_KEY, base_url=VISION_BASE_URL
        )
        self.bridge = bridge
        self.places = places
        self.system_prompt = build_system_prompt(places)
        self.history: List[Dict[str, Any]] = []

    # ---------- 工具实现 ----------

    def _look(self, question: Optional[str]) -> Dict[str, Any]:
        if not hasattr(self.bridge, "capture_image"):
            return {
                "ok": True,
                "dry_run": True,
                "description": "（模拟画面）桌面上有一个红色方块和一台笔记本电脑。",
            }
        try:
            import cv2
        except ImportError as exc:
            return {"ok": False, "error": f"缺少 OpenCV：{exc}"}

        try:
            frame = self.bridge.capture_image()
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)}

        path = os.path.join(tempfile.gettempdir(), f"m3pro_look_{int(time.time())}.jpg")
        try:
            cv2.imwrite(path, frame)
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                return {"ok": False, "error": "图像编码失败"}
            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"保存/编码图像失败：{exc}"}

        prompt = question or (
            "请用简洁中文描述画面，并指出对机器人有用的物体、位置和方向。"
        )
        try:
            resp = self.vision_client.chat.completions.create(
                model=VISION_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                            },
                        ],
                    }
                ],
                temperature=0.2,
                max_tokens=500,
            )
            description = (resp.choices[0].message.content or "").strip()
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"视觉模型调用失败：{exc}"}

        return {
            "ok": True,
            "description": description or "（视觉模型返回空内容）",
            "saved_image": path,
        }

    def _execute_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            if name == "get_battery":
                return self.bridge.get_battery()
            if name == "drive":
                return self.bridge.drive(
                    str(args.get("direction", "")), float(args.get("seconds", 1.0))
                )
            if name == "stop":
                return self.bridge.stop()
            if name == "navigate_to":
                return self.bridge.navigate_to(
                    float(args["x"]),
                    float(args["y"]),
                    float(args.get("yaw_deg", 0.0)),
                )
            if name == "go_to_place":
                place = str(args.get("place", "")).strip()
                point = self.places.get(place)
                if point is None:
                    for known, value in self.places.items():
                        if place and (place in known or known in place):
                            point = value
                            place = known
                            break
                if point is None:
                    return {
                        "ok": False,
                        "error": f"未知地点：{place}",
                        "places": list(self.places.keys()),
                    }
                return self.bridge.navigate_to(
                    point["x"], point["y"], point.get("yaw_deg", 0.0)
                )
            if name == "look":
                question = args.get("question")
                return self._look(str(question) if question else None)
            return {"ok": False, "error": f"未知工具：{name}"}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # ---------- 任务规划 ----------

    def ask(self, user_text: str) -> str:
        user_text = (user_text or "").strip()
        if not user_text:
            return ""

        messages: List[Dict[str, Any]] = (
            [{"role": "system", "content": self.system_prompt}]
            + self.history
            + [{"role": "user", "content": user_text}]
        )
        final: Optional[str] = None

        for _step in range(MAX_TOOL_ROUNDS):
            resp = self.client.chat.completions.create(
                model=LLM_MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=LLM_TEMPERATURE,
                max_tokens=800,
            )
            msg = resp.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None)

            if not tool_calls:
                final = (msg.content or "").strip()
                break

            assistant_msg: Dict[str, Any] = {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in tool_calls
                ],
            }
            messages.append(assistant_msg)

            for call in tool_calls:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                print(f"  [Agent] 调用 {name}({json.dumps(args, ensure_ascii=False)})")
                result = self._execute_tool(name, args)
                content = json.dumps(result, ensure_ascii=False)
                if len(content) > 4000:
                    content = content[:4000] + "...(已截断)"
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": content}
                )

        if not final:
            final = "这个任务有点复杂，我先停下来了，请换个更具体的说法。"

        self.history.extend(
            [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": final},
            ]
        )
        if len(self.history) > 12:
            self.history = self.history[-12:]
        return final


# ----------------------------- 主程序 -----------------------------

def check_config() -> None:
    if not API_KEY:
        print(
            "未设置 API Key。请先执行：\n"
            "  export DASHSCOPE_API_KEY=sk-xxxx\n"
            "或 export OPENAI_API_KEY=sk-xxxx\n"
            "或 export DEEPSEEK_API_KEY=sk-xxxx"
        )
        raise SystemExit(2)
    print(f"[配置] 模型={LLM_MODEL}  base_url={BASE_URL}")
    print(f"[配置] 视觉模型={VISION_MODEL}  vision_base_url={VISION_BASE_URL}")
    if "api.deepseek.com" in VISION_BASE_URL.lower():
        print(
            "[提示] DeepSeek 官方 API 不支持图片输入，look 工具会失败。"
            "请另外设置 VISION_BASE_URL / VISION_API_KEY / VISION_MODEL（如通义千问 qwen-vl-plus）。"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="ROSMASTER M3 PRO 语音 Agent 控机")
    parser.add_argument(
        "--text", action="store_true", help="用键盘打字输入，不走语音识别"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="不连接 ROS，仅模拟机器人动作（用于测试 Agent 逻辑）",
    )
    args = parser.parse_args()

    check_config()
    if not _HAS_PYPINYIN:
        print(
            "[提示] 未安装 pypinyin，唤醒词只做精确匹配；"
            "安装后可按拼音匹配：python3 -m pip install -U pypinyin"
        )
    places = load_places()

    bridge: Any = None
    try:
        if args.dry_run:
            bridge = DummyBridge()
        else:
            bridge = RobotBridge()

        agent = VoiceAgent(bridge, places)
        speaker = Speaker()

        print("=" * 62)
        print("ROSMASTER M3 PRO 语音 Agent 已启动")
        if args.text:
            print("输入指令，输入 退出 / exit 结束。")
        else:
            print("唤醒词：" + " / ".join(WAKE_WORDS))
            print(f"唤醒后 {ACTIVE_SECONDS:.0f} 秒内可连续对话；Ctrl+C 退出。")
        if places:
            print("已知地点：" + "、".join(places.keys()))
        print("=" * 62)

        if args.text:
            while True:
                try:
                    line = input("你> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not line:
                    continue
                if normalize_text(line) in ("退出", "exit", "quit"):
                    break
                try:
                    reply = agent.ask(line)
                except KeyboardInterrupt:
                    raise
                except Exception as exc:  # noqa: BLE001
                    reply = f"出错了：{exc}"
                speaker.speak(reply)
            return 0

        listener = VoskListener()
        active_until = 0.0
        while True:
            try:
                text = listener.listen()
            except KeyboardInterrupt:
                raise
            except Exception as exc:  # noqa: BLE001
                print(f"[语音] {exc}")
                time.sleep(1.0)
                continue
            if not text:
                continue
            print(f"识别: {text}")

            flat = normalize_text(text)
            if flat in ("退出", "结束", "结束对话", "再见", "exit", "quit"):
                speaker.speak("好的，再见。")
                break

            woke = is_wake(text, WAKE_WORDS)
            now = time.time()
            if woke:
                active_until = now + ACTIVE_SECONDS
                rest = strip_wake(text, WAKE_WORDS)
                # 反复去掉重复唤醒词，如“小鸭小鸭”
                while rest:
                    stripped = strip_wake(rest, WAKE_WORDS)
                    if stripped == rest:
                        break
                    rest = stripped
                if not rest:
                    speaker.speak("我在，请说。")
                    continue
                text = rest
            elif now > active_until:
                print("  （未检测到唤醒词，忽略）")
                continue

            try:
                reply = agent.ask(text)
            except KeyboardInterrupt:
                raise
            except Exception as exc:  # noqa: BLE001
                reply = f"我暂时处理不了：{exc}"
            speaker.speak(reply)
            active_until = time.time() + ACTIVE_SECONDS
        return 0
    finally:
        if bridge is not None:
            try:
                bridge.shutdown()
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n已退出。")
        sys.exit(0)

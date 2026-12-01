#!/usr/bin/env python3
"""Extracts anime frames through motion-aware filtering and staged processing.
Applies censorship checks, timestamp tracking, and optional subtitle burning."""
from __future__ import annotations

import os
import csv
import re
import tempfile
import sys
import gc
import json
import time
import queue
import shutil
import platform
import threading
import ctypes
import traceback
import concurrent.futures
from contextlib import contextmanager
import subprocess
import urllib.request
from collections import deque
from itertools import chain
from fractions import Fraction

# Dependency setup checks required modules and installs missing packages.
# Imports that depend on those packages are loaded after this check.
class ProcessPriorityController:
    """Changes this process priority on Windows.
    Uses normal, above-normal, and high scheduling classes."""
    PRIORITIES = {
        "normal": 0x00000020,
        "above_normal": 0x00008000,
        "high": 0x00000080,
    }

    def __init__(self) -> None:
        self.current_mode = None
        self.enabled = os.name == "nt"
        self._kernel32 = None
        self._warned = False
        if self.enabled:
            try:
                self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                self._kernel32.GetCurrentProcess.restype = ctypes.c_void_p
                self._kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
                self._kernel32.SetPriorityClass.restype = ctypes.c_int
            except Exception:
                self._kernel32 = None

    def set(self, mode: str) -> bool:
        """Applies a process scheduling class.
        Leaves the program running if Windows rejects the change."""
        if mode not in self.PRIORITIES:
            raise ValueError(f"Unknown process priority mode: {mode}")
        if not self.enabled:
            self.current_mode = mode
            return True
        if self._kernel32 is None:
            self._warn_once("Windows priority APIs could not be initialized.")
            return False
        if self.current_mode == mode:
            return True

        handle = self._kernel32.GetCurrentProcess()
        success = self._kernel32.SetPriorityClass(handle, self.PRIORITIES[mode])
        if success:
            self.current_mode = mode
            return True

        error_code = ctypes.get_last_error()
        self._warn_once(f"SetPriorityClass failed (Windows error {error_code}).")
        return False

    def _warn_once(self, message: str) -> None:
        if not self._warned:
            print(f"[WARN] Dynamic process priority unavailable: {message}")
            self._warned = True


PROCESS_PRIORITY = ProcessPriorityController()

OPENCL_GPU_ACTIVE = False
_OPENCL_GPU_WARNED = False


def preprocess_stage1_frame(bgr: np.ndarray, output_width: int, output_height: int) -> tuple[np.ndarray, np.ndarray]:
    """Resizes and downsamples frames using OpenCL when a suitable GPU is active.
    Returns the saved BGR image and the small grayscale analysis image."""
    height, width = bgr.shape[:2]
    analysis_w = int(CONFIG.get("STILL_ANALYSIS_WIDTH") or 480)
    small_size = (analysis_w, int(output_height * analysis_w / output_width))

    if OPENCL_GPU_ACTIVE:
        try:
            with temporary_process_priority("above_normal"):
                gpu_frame = cv2.UMat(bgr)
                if width != output_width:
                    gpu_frame = cv2.resize(gpu_frame, (output_width, output_height), interpolation=cv2.INTER_AREA)
                    saved_bgr = gpu_frame.get()
                else:
                    saved_bgr = bgr
                gray_gpu = cv2.cvtColor(gpu_frame, cv2.COLOR_BGR2GRAY)
                small_gpu = cv2.resize(gray_gpu, small_size, interpolation=cv2.INTER_AREA)
                small = small_gpu.get()
            return saved_bgr, small
        except Exception as exc:
            _disable_opencl(str(exc))

    if width != output_width:
        bgr = cv2.resize(bgr, (output_width, output_height), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, small_size, interpolation=cv2.INTER_AREA)
    return bgr, small


def set_process_priority(mode: str) -> bool:
    """Sets the current Windows process priority.
    Non-Windows systems keep running without priority changes."""
    return PROCESS_PRIORITY.set(mode)


@contextmanager
def temporary_process_priority(mode: str):
    """Temporarily changes priority for one operation.
    Restores the previous class when the operation finishes."""
    previous_mode = PROCESS_PRIORITY.current_mode or "normal"
    set_process_priority(mode)
    try:
        yield
    finally:
        set_process_priority(previous_mode)


def current_subprocess_priority_flags() -> int:
    """Returns matching creation flags for heavy child processes.
    FFmpeg can then use the selected Windows priority class too."""
    if os.name != "nt":
        return 0
    return PROCESS_PRIORITY.PRIORITIES.get(PROCESS_PRIORITY.current_mode, PROCESS_PRIORITY.PRIORITIES["normal"])


def run_with_process_priority(mode: str, function, *args, **kwargs):
    """Runs a selected operation at the requested priority.
    Always restores normal priority before returning to the menu."""
    set_process_priority(mode)
    try:
        return function(*args, **kwargs)
    finally:
        set_process_priority("normal")


class ProgressLine:
    """Refreshes one terminal line at a fixed interval.
    Keeps progress output compact while long processing steps are running."""

    def __init__(self, label: str, interval: float = 0.5, indent: str = "    ") -> None:
        self.label = label
        self.interval = max(0.1, float(interval))
        self.indent = indent
        self.last_update = 0.0
        self.last_length = 0
        self.rendered = False

    def update(
        self,
        completed: int | None = None,
        total: int | None = None,
        detail: str = "",
        force: bool = False,
    ) -> None:
        now = time.perf_counter()
        if not force and now - self.last_update < self.interval:
            return

        status_parts = []
        if completed is not None and total is not None and total > 0:
            pct = min(100.0, max(0.0, completed / total * 100.0))
            status_parts.append(f"{completed:,}/{total:,} ({pct:5.1f}%)")
        elif completed is not None:
            status_parts.append(f"{completed:,}")
        if detail:
            status_parts.append(detail)
        prefix = f"{self.indent}{self.label}: " + (status_parts[0] if status_parts else "")
        rest = " | ".join(status_parts[1:])
        # Keep the whole line inside the terminal width. A \r line that wraps
        # cannot be refreshed in place and would spam the console instead.
        # The detected width can overshoot the real one (resized windows,
        # unusual console hosts), so never assume more than 100 columns.
        try:
            columns = shutil.get_terminal_size((120, 24)).columns
        except Exception:
            columns = 120
        columns = min(columns, 100)
        if columns > len(prefix) + 4 and len(prefix) + len(rest) + 3 >= columns:
            rest = rest[: columns - len(prefix) - 6] + "..."
        line = prefix + (" | " + rest if rest else "")
        padding = " " * max(0, self.last_length - len(line))
        sys.stdout.write(f"\r{line}{padding}")
        sys.stdout.flush()
        self.last_length = max(self.last_length, len(line))
        self.last_update = now
        self.rendered = True

    def finish(self, detail: str | None = None) -> None:
        if detail is not None:
            self.update(detail=detail, force=True)
        if self.rendered:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self.rendered = False
            self.last_length = 0


def _ffmpeg_time_seconds(value: str) -> float | None:
    """Converts an FFmpeg timestamp into seconds.
    Returns None when the progress value is unavailable or malformed."""
    try:
        hours, minutes, seconds = value.strip().split(":")
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    except (AttributeError, TypeError, ValueError):
        return None


def run_ffmpeg_with_progress(
    command: list[str],
    total_duration: float | None,
    label: str,
    cwd: str | None = None,
) -> subprocess.CompletedProcess:
    """Runs FFmpeg while displaying its encoded-time progress.
    Drains stderr separately so process output cannot deadlock."""
    progress_command = [command[0], "-progress", "pipe:1", "-nostats", *command[1:]]
    stderr_lines: deque[str] = deque(maxlen=80)

    process = subprocess.Popen(
        progress_command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        cwd=cwd,
        creationflags=current_subprocess_priority_flags(),
    )

    def drain_stderr() -> None:
        if process.stderr is None:
            return
        for line in process.stderr:
            stderr_lines.append(line)

    stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
    stderr_thread.start()

    reporter = ProgressLine(label, indent="    ")
    current_time = 0.0
    current_speed = ""
    stdout_lines: list[str] = []

    try:
        if process.stdout is not None:
            for raw_line in process.stdout:
                raw_line = raw_line.strip()
                if not raw_line or "=" not in raw_line:
                    continue
                stdout_lines.append(raw_line)
                key, value = raw_line.split("=", 1)
                if key in ("out_time_us", "out_time_ms"):
                    try:
                        current_time = max(0.0, float(value) / 1_000_000.0)
                    except ValueError:
                        pass
                elif key == "out_time":
                    parsed = _ffmpeg_time_seconds(value)
                    if parsed is not None:
                        current_time = max(current_time, parsed)
                elif key == "speed":
                    current_speed = value
                elif key == "progress":
                    if total_duration and total_duration > 0:
                        pct = min(100.0, current_time / total_duration * 100.0)
                        detail = f"{current_time:.1f}/{total_duration:.1f}s ({pct:.1f}%)"
                    else:
                        detail = f"{current_time:.1f}s elapsed"
                    if current_speed and current_speed != "N/A":
                        detail += f" | {current_speed}"
                    if value == "end":
                        detail = "100.0% | finishing"
                    reporter.update(detail=detail, force=(value == "end"))
    finally:
        return_code = process.wait()
        stderr_thread.join(timeout=2.0)
        reporter.finish("complete" if return_code == 0 else "failed")

    return subprocess.CompletedProcess(
        progress_command,
        return_code,
        stdout="\n".join(stdout_lines),
        stderr="".join(stderr_lines),
    )


def print_ffmpeg_error_tail(result: "subprocess.CompletedProcess | None", label: str) -> None:
    """Shows the last meaningful FFmpeg stderr lines after a failed attempt.
    A failed render without its error text is undiagnosable from the console."""
    if result is None:
        return
    lines = [line.strip() for line in (result.stderr or "").splitlines() if line.strip()]
    skip_prefixes = ("configuration:", "built with", "libav", "ffmpeg version", "--enable")
    lines = [line for line in lines if not line.startswith(skip_prefixes)]
    tail = lines[-5:]
    if tail:
        print(f"  [ERROR] {label} — FFmpeg said:")
        for line in tail:
            print(f"      {line}")


def _concat_supports_option_directive(ffmpeg: str, work_dir: str) -> bool:
    """Checks whether this FFmpeg build understands the concat script 'option'
    directive. Older builds reject the whole script on unknown directives, so
    the preview manifest must then omit those lines entirely."""
    probe_image = os.path.join(work_dir, "efioex7_probe.jpg")
    probe_manifest = os.path.join(work_dir, "efioex7_probe.ffconcat")
    try:
        if not os.path.isfile(probe_image):
            if not cv2.imwrite(probe_image, np.zeros((16, 16, 3), np.uint8)):
                return False
        with open(probe_manifest, "w", encoding="utf-8", newline="\n") as file:
            file.write(
                "ffconcat version 1.0\n"
                "file 'efioex7_probe.jpg'\n"
                "option framerate 1000000\n"
                "duration 0.041667\n"
            )
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "concat",
             "-safe", "0", "-i", probe_manifest, "-frames:v", "1", "-f", "null", "-"],
            capture_output=True, text=True, cwd=work_dir,
        )
        return result.returncode == 0
    except Exception:
        return False
    finally:
        for path in (probe_image, probe_manifest):
            try:
                os.remove(path)
            except OSError:
                pass


REQUIRED_PACKAGES = {
    "PIL": "Pillow",
    "imagehash": "imagehash",
    "cv2": "opencv-python",
    "numpy": "numpy",
    "av": "av",
}

def ensure_packages() -> None:
    """Checks required imports and installs any missing packages.
    Stops startup when a required dependency cannot be installed."""
    import importlib
    missing = []
    for module_name, pip_name in REQUIRED_PACKAGES.items():
        try:
            importlib.import_module(module_name)
        except ImportError:
            missing.append(pip_name)

    if not missing:
        return

    print(f"[INFO] Missing packages: {', '.join(missing)}")
    print("[INFO] Installing packages automatically...")
    result = subprocess.run([sys.executable, "-m", "pip", "install"] + missing)
    if result.returncode != 0:
        print("[ERROR] Automatic install failed. Please install manually:")
        print(f"pip install {' '.join(missing)}")
        sys.exit(1)
    print("[INFO] Packages installed successfully.\n")

# OpenCV reads OPENCV_OPENCL_DEVICE once when it first starts OpenCL, so it is set before cv2 is used.
# It makes OpenCL pick the NVIDIA GPU and not the Intel one. A value you set in Windows is kept.
STARTUP_SETTINGS = {"OPENCL_DEVICE": "NVIDIA:GPU:"}
os.environ.setdefault("OPENCV_OPENCL_DEVICE", STARTUP_SETTINGS["OPENCL_DEVICE"])

ensure_packages()

import av
import cv2
import numpy as np
from PIL import Image
import imagehash

# Configuration defaults define the extractor settings.
# CONFIG holds the active values loaded from the settings file.
CONFIG_FILE = "config.txt"

CONFIG_DEFAULTS = {
    "ACCELERATION": "auto",
    "OPENCL_PREPROCESSING": True,
    "WD_TAGGER_DEVICE": "auto",
    "PREVIEW_ENCODER": "auto",
    "MAX_RAM_BUFFER_MB": 1024,
    "VIDEO_FILE": "video.mkv",
    # 0 = auto: keep the source video's own resolution. Any other value rescales to that width.
    "OUTPUT_WIDTH": 0,
    # QUALITY_CLEAN and QUALITY_SUBS use the ffmpeg scale: 1 = best, higher = smaller files (1-31).
    "QUALITY_CLEAN": 2,
    "QUALITY_SUBS": 6,
    # Chunk workers split Stage 1 decoding across parallel processes (1 = single streaming pass).
    "CHUNK_WORKERS": 3,
    "SUBTITLE_STREAM": -1,
    # 1.0 keeps almost everything: only frames that are near-pixel-identical to
    # the previous one are dropped. Do not go much lower, compression noise on
    # the analysis image makes small flickers survive otherwise.
    "STILL_DIFF_THRESHOLD": 1.0,
    # Movement detector tuning (Stage 1 "same frame as the previous one" logic).
    # Frames are compared on a gray analysis image of STILL_ANALYSIS_WIDTH wide,
    # split into a STILL_GRID_SIZE x STILL_GRID_SIZE grid; max_cell is the most
    # changed cell's average difference. A frame is dropped while max_cell stays
    # below STILL_DIFF_THRESHOLD. The micro-animation exception keeps frames
    # where one cell moves a lot but the picture as a whole barely changes.
    "STILL_ANALYSIS_WIDTH": 480,
    "STILL_GRID_SIZE": 16,
    "MICRO_ANIM_CELL_DIFF": 12.0,
    "MICRO_ANIM_OVERALL_DIFF": 4.0,
    "PAN_MIN_SECONDS": 2.0,
    "BLACK_PIXEL_PERCENT": 98.0,
    "BLACK_PIXEL_MAX_LUMA": 8,
    "FADE_MAX_FRAMES": 5,
    "ENABLE_LOOP_FILTER": True,
    # Talking-loop dedup is a pHash + SSIM fusion ("scout + confirm"):
    # 1. Every frame gets a 64-bit DCT perceptual hash (pHash). The distance
    #    between two hashes is the number of differing bits (0 = same picture,
    #    64 = totally different). LOOP_PHASH_MAX_DISTANCE: a distance at or
    #    below this makes a frame a duplicate CANDIDATE of an already-kept
    #    frame (2 = tolerate faint noise, but real changes usually flip more).
    # 2. Each candidate is confirmed with SSIM (Wang et al. 2004) on a 480px
    #    gray copy, judged by the WORST local window instead of the mean:
    #    compression noise keeps the worst window high (~0.85+), while any
    #    real local change (mouth, hand, small detail) crashes it to ~0.
    #    LOOP_SSIM_MIN: worst window above this -> confirmed duplicate, drop;
    #    below it -> the frame really changed somewhere, keep it.
    "LOOP_PHASH_MAX_DISTANCE": 2,
    "LOOP_SSIM_MIN": 0.5,
    # LOOP_PHASH_SCENE_RESET: consecutive-frame pHash distance above this many
    # bits means pan / scene change and resets the comparison group. Lower =
    # more resets = keeps more frames.
    "LOOP_PHASH_SCENE_RESET": 16,
    "LOOP_WINDOW_SIZE": 24,
    "ENABLE_BLOOD_CENSOR": True,
    "BLOOD_THRESHOLD_PERCENT": 0.4,
    "BLOOD_CONTINUITY": True,

    "BLOOD_HIGH_PERCENT": 40.0,
    "BLOOD_BLOB_MIN_PERCENT": 0.02,
    "BLOOD_TAGGER_VARIANTS": False,

    "BLOOD_WD_TAGGER": True,
    "BLOOD_TAG_CONFIDENCE": 0.35,
    "BLOOD_TAGGER_MODEL": "SmilingWolf/wd-v1-4-moat-tagger-v2",
    # Lewd blur is off by default: the skin-color heuristic kept flagging innocent
    # frames on live-action-style content. Re-enable here or in config.txt if needed.
    "ENABLE_LEWD_CENSOR": False,
    "LEWD_THRESHOLD_PERCENT": 25.0,
    "SAVE_CENSORED_REVIEW": True,
}

CONFIG = dict(CONFIG_DEFAULTS)

GPU_INFO_CACHE = {}
DEVICE_REPORT = {}


def detect_gpu_capabilities() -> dict:
    """Detects available NVIDIA hardware and OpenCL support.
    Returns the acceleration details used to configure extraction."""
    # The check runs nvidia-smi and OpenCL, so it is done once and the answer is reused
    if GPU_INFO_CACHE:
        return GPU_INFO_CACHE
    info = {
        "has_nvidia": False,
        "gpu_name": "",
        "opencl_ready": False,
        "opencl_device": "",
        "opencl_vendor": "",
        "opencl_is_gpu": False,
        "opencl_is_nvidia": False,
    }

    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True
        )
        if res.returncode == 0 and res.stdout.strip():
            info["has_nvidia"] = True
            info["gpu_name"] = res.stdout.strip().splitlines()[0]
    except Exception:
        pass

    try:
        if cv2.ocl.haveOpenCL():
            cv2.ocl.setUseOpenCL(True)
            info["opencl_ready"] = bool(cv2.ocl.useOpenCL())
            if info["opencl_ready"]:
                device = cv2.ocl.Device_getDefault()
                info["opencl_device"] = device.name() or "OpenCL device"
                info["opencl_vendor"] = device.vendorName() or "Unknown vendor"
                device_type = int(device.type())
                gpu_type = int(getattr(cv2.ocl, "Device_TYPE_GPU", 2))
                info["opencl_is_gpu"] = bool(device_type & gpu_type)
                info["opencl_is_nvidia"] = info["opencl_is_gpu"] and "nvidia" in info["opencl_vendor"].lower()
    except Exception:
        pass

    GPU_INFO_CACHE.update(info)
    return info


# Remembers which device each stage really used, and why, for one summary at the end
OPENCL_LABEL = "OpenCL image ops (Stage 1 resize, Stage 3 color masks)"


def note_device(stage: str, device: str, reason: str = "") -> None:
    # Saves what a stage ran on. A reason is only needed when it is not the GPU
    DEVICE_REPORT[stage] = (device, reason)


def print_device_report() -> None:
    # Prints one line per stage so you can see what ran on GPU or CPU, and why
    print("  Device summary:")
    for stage, (device, reason) in DEVICE_REPORT.items():
        extra = f" - {reason}" if reason else ""
        print(f"    {device:<4} {stage}{extra}")


def gpu_off_reason(use_gpu: bool) -> str:
    # Says why the GPU is not used at all, or gives an empty text when it is allowed
    if CONFIG.get("ACCELERATION", "auto").lower() not in ("auto", "cuda", "gpu"):
        return "ACCELERATION is set to cpu in settings"
    if not use_gpu:
        return "no NVIDIA GPU was found (nvidia-smi gave no result)"
    return ""


def opencl_fallback_reason(gpu_info: dict, use_gpu: bool) -> str:
    # Says in plain words why the OpenCL image work stays on the CPU
    off_reason = gpu_off_reason(use_gpu)
    if off_reason:
        return off_reason
    if not CONFIG.get("OPENCL_PREPROCESSING", True):
        return "OpenCL image operations are turned off in settings"
    if not gpu_info.get("opencl_ready", False):
        return "OpenCL is not available in this OpenCV build or NVIDIA driver"
    device = gpu_info.get("opencl_device") or "unknown device"
    vendor = gpu_info.get("opencl_vendor") or "unknown vendor"
    return f"OpenCL picked {device} ({vendor}), not the NVIDIA GPU"


def nvdec_unsupported_reason(stream) -> str:
    # Says why NVDEC cannot decode this video, or gives an empty text when it should work
    codec = getattr(stream.codec_context, "name", "") or ""
    pix_fmt = getattr(stream.codec_context, "pix_fmt", "") or ""
    if codec == "h264" and "10" in pix_fmt:
        return "10-bit H.264 cannot be decoded by NVDEC"
    if codec == "av1":
        return "AV1 needs an RTX 30-series or newer GPU for NVDEC"
    return ""


class AsyncFrameWriter:
    """Writes selected frames to JPEG files on a background thread.
    A bounded queue separates frame processing from disk I/O."""
    def __init__(self, max_buffer_frames: int = 250, quality: int = 15):
        """Creates the bounded frame queue and starts its writer thread.
        Stores the JPEG quality used for saved frames."""
        self.queue = queue.Queue(maxsize=max(20, max_buffer_frames))
        self.quality = quality
        self.stop_signal = object()
        self.worker = threading.Thread(target=self._writer_loop, daemon=True)
        self.worker.start()

    def submit(self, path: str, bgr: np.ndarray) -> None:
        """Adds a frame to the bounded output queue.
        Waits when the queue reaches its configured capacity."""
        self.queue.put((path, bgr), block=True)

    def _writer_loop(self) -> None:
        """Consumes queued frames and writes them as JPEG files.
        Marks each queue item complete after its write attempt."""
        while True:
            item = self.queue.get()
            if item is self.stop_signal:
                self.queue.task_done()
                break
            path, bgr = item
            try:
                ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.quality)])
                if ok:
                    buf.tofile(path)
            except Exception as e:
                print(f"  [WARN] Failed writing {path}: {e}")
            finally:
                del bgr
                self.queue.task_done()

    def wait_completion(self, progress: ProgressLine | None = None) -> None:
        """Waits until all queued frames have finished saving.
        Optionally displays the background writer's completion progress."""
        total_tasks = self.queue.unfinished_tasks
        while self.queue.unfinished_tasks:
            unfinished = self.queue.unfinished_tasks
            completed = max(0, total_tasks - unfinished)
            if progress is not None:
                progress.update(completed, total_tasks, detail=f"{self.queue.qsize()} queued")
            time.sleep(0.1)
        if progress is not None:
            progress.finish(f"{total_tasks:,} frames written")
        self.queue.put(self.stop_signal)
        self.worker.join()

def get_script_dir() -> str:
    """Returns the folder containing the script or executable.
    This folder is used as the base path for inputs and outputs."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))

def sanitize_path(text: str) -> str:
    """Masks the current user folder in displayed file paths.
    Actual filesystem paths remain unchanged."""
    username = os.environ.get("USER", os.environ.get("USERNAME", ""))
    if username:
        text = text.replace(f"\\Users\\{username}", "\\Users\\User")
        text = text.replace(f"/Users/{username}", "/Users/User")
        text = text.replace(f"/home/{username}", "/home/User")
    return text

def write_jpeg(path: str, bgr: np.ndarray, quality: int) -> bool:
    """Encodes a frame and writes it as a JPEG file.
    Uses OpenCV buffer output to support Unicode paths."""
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if ok:
        buf.tofile(path)
    return bool(ok)

def format_timestamp(seconds: float) -> str:
    """Converts a time value into HH:MM:SS format.
    Used when creating the frame timestamp map."""
    s = max(0.0, float(seconds))
    hrs = int(s // 3600)
    mins = int((s % 3600) // 60)
    secs = int(s % 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def ffmpeg_quality_to_jpeg(q) -> int:
    """Converts the ffmpeg-style quality setting (1 = best, 31 = smallest)
    into the 0-100 JPEG scale that OpenCV expects (100 = best).
    Subtitle burning passes its value straight to ffmpeg, which already
    understands this scale natively."""
    q = max(1, min(31, int(q)))
    return max(30, min(98, 98 - (q - 1) * 2))

def load_config(base_dir: str) -> dict:
    """Loads recognized settings from config.txt.
    Invalid values leave their corresponding defaults unchanged."""
    cfg = dict(CONFIG_DEFAULTS)
    path = os.path.join(base_dir, CONFIG_FILE)
    if not os.path.exists(path):
        return cfg

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip()
            if key in CONFIG_DEFAULTS:
                default_val = CONFIG_DEFAULTS[key]
                if key == "OUTPUT_WIDTH" and val.lower() in ("auto", "0", "source"):
                    cfg[key] = 0
                elif isinstance(default_val, bool):
                    cfg[key] = val.lower() in ("true", "1", "yes")
                elif isinstance(default_val, int):
                    try:
                        cfg[key] = int(val)
                    except ValueError:
                        pass
                elif isinstance(default_val, float):
                    try:
                        cfg[key] = float(val)
                    except ValueError:
                        pass
                else:
                    cfg[key] = val
    return cfg

def save_config(base_dir: str, cfg: dict) -> None:
    """Writes the active settings to config.txt.
    Supported options are saved in a consistent order."""
    path = os.path.join(base_dir, CONFIG_FILE)
    lines = [
        "# efioex7 configuration file",
        f"ACCELERATION = {cfg['ACCELERATION']}",
        f"OPENCL_PREPROCESSING = {'true' if cfg['OPENCL_PREPROCESSING'] else 'false'}",
        f"WD_TAGGER_DEVICE = {cfg['WD_TAGGER_DEVICE']}",
        f"PREVIEW_ENCODER = {cfg['PREVIEW_ENCODER']}",
        f"MAX_RAM_BUFFER_MB = {cfg['MAX_RAM_BUFFER_MB']}",
        f"VIDEO_FILE = {cfg['VIDEO_FILE']}",
        f"OUTPUT_WIDTH = {cfg['OUTPUT_WIDTH']}",
        f"QUALITY_CLEAN = {cfg['QUALITY_CLEAN']}",
        f"QUALITY_SUBS = {cfg['QUALITY_SUBS']}",
        f"CHUNK_WORKERS = {cfg['CHUNK_WORKERS']}",
        f"SUBTITLE_STREAM = {cfg['SUBTITLE_STREAM']}",
        f"STILL_DIFF_THRESHOLD = {cfg['STILL_DIFF_THRESHOLD']}",
        f"STILL_ANALYSIS_WIDTH = {cfg['STILL_ANALYSIS_WIDTH']}",
        f"STILL_GRID_SIZE = {cfg['STILL_GRID_SIZE']}",
        f"MICRO_ANIM_CELL_DIFF = {cfg['MICRO_ANIM_CELL_DIFF']}",
        f"MICRO_ANIM_OVERALL_DIFF = {cfg['MICRO_ANIM_OVERALL_DIFF']}",
        f"PAN_MIN_SECONDS = {cfg['PAN_MIN_SECONDS']}",
        f"BLACK_PIXEL_PERCENT = {cfg['BLACK_PIXEL_PERCENT']}",
        f"BLACK_PIXEL_MAX_LUMA = {cfg['BLACK_PIXEL_MAX_LUMA']}",
        f"FADE_MAX_FRAMES = {cfg['FADE_MAX_FRAMES']}",
        f"ENABLE_LOOP_FILTER = {'true' if cfg['ENABLE_LOOP_FILTER'] else 'false'}",
        f"LOOP_WINDOW_SIZE = {cfg['LOOP_WINDOW_SIZE']}",
        f"LOOP_PHASH_MAX_DISTANCE = {cfg['LOOP_PHASH_MAX_DISTANCE']}",
        f"LOOP_SSIM_MIN = {cfg['LOOP_SSIM_MIN']}",
        f"LOOP_PHASH_SCENE_RESET = {cfg['LOOP_PHASH_SCENE_RESET']}",
        f"ENABLE_BLOOD_CENSOR = {'true' if cfg['ENABLE_BLOOD_CENSOR'] else 'false'}",
        f"BLOOD_THRESHOLD_PERCENT = {cfg['BLOOD_THRESHOLD_PERCENT']}",
        f"BLOOD_HIGH_PERCENT = {cfg['BLOOD_HIGH_PERCENT']}",
        f"BLOOD_BLOB_MIN_PERCENT = {cfg['BLOOD_BLOB_MIN_PERCENT']}",
        f"BLOOD_CONTINUITY = {'true' if cfg['BLOOD_CONTINUITY'] else 'false'}",
        f"BLOOD_TAGGER_VARIANTS = {'true' if cfg['BLOOD_TAGGER_VARIANTS'] else 'false'}",
        f"BLOOD_WD_TAGGER = {'true' if cfg['BLOOD_WD_TAGGER'] else 'false'}",
        f"BLOOD_TAG_CONFIDENCE = {cfg['BLOOD_TAG_CONFIDENCE']}",
        f"BLOOD_TAGGER_MODEL = {cfg['BLOOD_TAGGER_MODEL']}",
        f"ENABLE_LEWD_CENSOR = {'true' if cfg['ENABLE_LEWD_CENSOR'] else 'false'}",
        f"LEWD_THRESHOLD_PERCENT = {cfg['LEWD_THRESHOLD_PERCENT']}",
        f"SAVE_CENSORED_REVIEW = {'true' if cfg['SAVE_CENSORED_REVIEW'] else 'false'}",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

def is_colorful(bgr: np.ndarray) -> bool:
    """Checks whether a frame contains meaningful color.
    Greyscale frames bypass the blood-detection pipeline."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mean_saturation = float(hsv[:, :, 1].mean())
    return mean_saturation >= 15.0

# These counters summarize the decisions made by the blood filter.
# The tagger state tracks whether its model is ready or unavailable.
BLOOD_STATS = {
    "gate_clear": 0,
    "instant": 0,
    "lighting_clear": 0,
    "tagger_flag": 0,
    "tagger_clear": 0,
    "degraded_flag": 0,
    "continuity": 0,
}

_LAST_BLOOD_FLAGGED = False

_TAGGER_STATE = {
    "ready": False,
    "failed": False,
    "session": None,
    "input_name": None,
    "blood_idx": -1,
    "provider": "CPUExecutionProvider",
    "model_path": None,
}

def _crimson_mask(hsv: np.ndarray) -> np.ndarray:
    """Builds a mask of pixels within the configured crimson range.
    The mask is used by the first blood-detection filter."""
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    crimson1 = (h <= 8) & (s >= 100) & (v >= 25) & (v <= 220)
    crimson2 = (h >= 172) & (s >= 100) & (v >= 25) & (v <= 220)
    return crimson1 | crimson2


def _disable_opencl(reason: str) -> None:
    """Disables the OpenCL path after a runtime error.
    The remaining frames continue through the CPU implementation."""
    global OPENCL_GPU_ACTIVE, _OPENCL_GPU_WARNED
    OPENCL_GPU_ACTIVE = False
    note_device(OPENCL_LABEL, "CPU", f"OpenCL failed during the run: {reason}")
    if not _OPENCL_GPU_WARNED:
        print(f"\n[WARN] OpenCL image processing failed; continuing on CPU ({reason}).")
        _OPENCL_GPU_WARNED = True


def _blood_color_features(bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Builds the crimson mask and measures saturation for one frame.
    Uses OpenCL for color conversion and range filtering when available."""
    if OPENCL_GPU_ACTIVE:
        try:
            with temporary_process_priority("above_normal"):
                hsv_gpu = cv2.cvtColor(cv2.UMat(bgr), cv2.COLOR_BGR2HSV)
                mean_saturation = float(cv2.mean(hsv_gpu)[1])
                red_low = cv2.inRange(hsv_gpu, (0, 100, 25), (8, 255, 220))
                red_high = cv2.inRange(hsv_gpu, (172, 100, 25), (179, 255, 220))
                mask_gpu = cv2.bitwise_or(red_low, red_high)
                mask = mask_gpu.get()
            return mask, mean_saturation
        except Exception as exc:
            _disable_opencl(str(exc))

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return _crimson_mask(hsv), float(hsv[:, :, 1].mean())

def _blob_filtered_ratio(crimson: np.ndarray, total_pixels: int, min_blob_px: int) -> float:
    """Measures the frame area covered by qualifying crimson regions.
    Small speckles are removed before the percentage is calculated."""
    if not crimson.any():
        return 0.0
    opened = cv2.morphologyEx(
        (crimson.astype(np.uint8)) * 255, cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8)
    )
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    kept = 0
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_blob_px:
            kept += int(stats[i, cv2.CC_STAT_AREA])
    return (kept / total_pixels) * 100.0

def _augmented_variants(bgr: np.ndarray) -> list:
    """Creates contrast-adjusted and brightened frame variants.
    These copies support the optional lighting-normalization check."""

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_ch = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
    contrast = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    bright = cv2.convertScaleAbs(bgr, alpha=1.2, beta=60)
    return [contrast, bright]

def _to_grey(bgr: np.ndarray) -> np.ndarray:
    """Converts a color frame to greyscale while retaining three channels.
    Returns the result in OpenCV BGR layout."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

def _gpu_tagging_requested() -> bool:
    """Checks whether CUDA inference is allowed by the active settings.
    Returns False when CPU-only processing was explicitly selected."""
    gpu_info = detect_gpu_capabilities()
    nvidia_available = bool(
        gpu_info.get("has_nvidia", False) or gpu_info.get("opencl_is_nvidia", False)
    )
    return (
        CONFIG.get("ACCELERATION", "auto").lower() != "cpu"
        and CONFIG.get("WD_TAGGER_DEVICE", "auto").lower() != "cpu"
        and nvidia_available
    )


def _ensure_onnxruntime() -> bool:
    """Loads ONNX Runtime, installing the matching GPU package when it is missing.
    NVIDIA machines get the CUDA package; other Windows GPUs get DirectML."""
    gpu_requested = _gpu_tagging_requested()
    dml_requested = (
        not gpu_requested
        and sys.platform == "win32"
        and CONFIG.get("ACCELERATION", "auto").lower() != "cpu"
        and CONFIG.get("WD_TAGGER_DEVICE", "auto").lower() != "cpu"
    )
    try:
        import onnxruntime as ort
        providers = set(ort.get_available_providers())
        if gpu_requested and "CUDAExecutionProvider" not in providers:
            if "DmlExecutionProvider" in providers:
                print("[INFO] CUDA runtime is missing, but DirectML is available — the tagger will use DirectML.")
            else:
                print("[WARN] This Python environment has CPU-only ONNX Runtime installed.")
                print("       Use the main-menu GPU Runtime Setup option to install CUDA support.")
        elif dml_requested and "DmlExecutionProvider" not in providers:
            print("[WARN] DirectML is not available in this ONNX Runtime (the tagger will use CPU).")
            print("       Use the main-menu GPU Runtime Setup option to install DirectML support.")
        return True
    except ImportError:
        if gpu_requested:
            package = 'onnxruntime-gpu[cuda,cudnn]'
        elif dml_requested:
            package = 'onnxruntime-directml'
        else:
            package = 'onnxruntime'
        print(f"[INFO] Installing {package} for the WD blood tagger...")
        result = subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", package])
        if result.returncode != 0:
            print("[WARN] ONNX Runtime installation failed — Stage C will be skipped.")
            return False
        try:
            import onnxruntime as ort
            providers = set(ort.get_available_providers())
            if gpu_requested and "CUDAExecutionProvider" not in providers:
                print("[WARN] GPU package installed, but CUDAExecutionProvider is unavailable.")
            if dml_requested and "DmlExecutionProvider" not in providers:
                print("[WARN] DirectML package installed, but DmlExecutionProvider is unavailable.")
            return True
        except ImportError:
            return False


def _create_wd_tagger_session(ort, model_path: str):
    """Creates the WD Tagger session. Tries CUDA first, then DirectML (any
    Windows GPU: AMD, Intel or NVIDIA), and uses CPU when neither can start.
    Returns the session, the provider name, and the reason when it is on CPU."""
    # Silence onnxruntime's own C++ WARNING logs (e.g. the garbled ANSI-colored
    # "No registered plugin EP device found" line during CUDA factory setup).
    # It is process-global, so this also covers warm-up fallbacks and inference.
    try:
        ort.set_default_logger_severity(3)  # 0 verbose, 1 info, 2 warning, 3 error
    except Exception:
        pass
    gpu_allowed = (
        CONFIG.get("ACCELERATION", "auto").lower() != "cpu"
        and CONFIG.get("WD_TAGGER_DEVICE", "auto").lower() != "cpu"
    )
    reason = "the GPU is turned off in settings"
    if gpu_allowed:
        try:
            preload = getattr(ort, "preload_dlls", None)
            if callable(preload):
                preload()
        except Exception as exc:
            print(f"[WARN] CUDA DLL preload did not complete ({exc}); testing GPU providers directly.")

        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            try:
                session = ort.InferenceSession(
                    model_path,
                    providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
                )
                if "CUDAExecutionProvider" in session.get_providers():
                    return session, "CUDAExecutionProvider", ""
                reason = "CUDA was listed but did not become active (missing CUDA or cuDNN files?)"
            except Exception as exc:
                reason = f"CUDA session failed: {exc}"
        elif "DmlExecutionProvider" in available:
            try:
                session = ort.InferenceSession(
                    model_path,
                    providers=[("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
                )
                if "DmlExecutionProvider" in session.get_providers():
                    return session, "DmlExecutionProvider", ""
                reason = "DirectML was listed but did not become active"
            except Exception as exc:
                reason = f"DirectML session failed: {exc}"
        else:
            reason = "this ONNX Runtime has no CUDA or DirectML support (main menu option 5 can install one)"
        print(f"[WARN] WD Tagger will use CPU: {reason}")

    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    return session, "CPUExecutionProvider", reason


def _download_model_file(url: str, dest_path: str) -> bool:
    """Streams one model file to disk (atomic, size-checked). Missing helper
    restored: the WD tagger init called this but it was never defined."""
    tmp_path = dest_path + ".part"
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(tmp_path, "wb") as file:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                file.write(chunk)
        if os.path.getsize(tmp_path) < 1024:
            raise RuntimeError("downloaded file is too small (error page?)")
        os.replace(tmp_path, dest_path)
        return True
    except Exception as exc:
        print(f"[WARN] Could not download {os.path.basename(dest_path)}: {exc}")
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        return False


def _init_blood_tagger(base_dir: str) -> bool:
    """Loads the configured WD Tagger model and its tag list.
    Prefers CUDA inference and retains CPU fallback."""
    if _TAGGER_STATE["ready"]:
        return True
    if _TAGGER_STATE["failed"]:
        return False
    if not _ensure_onnxruntime():
        _TAGGER_STATE["failed"] = True
        return False

    repo = str(CONFIG.get("BLOOD_TAGGER_MODEL", "SmilingWolf/wd-v1-4-moat-tagger-v2"))
    model_dir = os.path.join(base_dir, "models", repo.replace("/", "__"))
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "model.onnx")
    tags_path = os.path.join(model_dir, "selected_tags.csv")

    try:
        if not os.path.exists(model_path) or os.path.getsize(model_path) < 1024:
            print(f"[INFO] Downloading WD Tagger model ({repo}) — one-time, cached in models/.")
            url_base = f"https://huggingface.co/{repo}/resolve/main"
            if not _download_model_file(f"{url_base}/model.onnx", model_path):
                _TAGGER_STATE["failed"] = True
                return False
            _download_model_file(f"{url_base}/selected_tags.csv", tags_path)

        import onnxruntime as ort
        session, active_provider, cpu_reason = _create_wd_tagger_session(ort, model_path)

        blood_idx = -1
        n_rows = 0
        with open(tags_path, "r", encoding="utf-8") as file:
            first_char = file.read(1)
            file.seek(0)
            if first_char != "t":
                raise ValueError("selected_tags.csv is not a valid tag list (downloaded an error page?)")
            for row_idx, row in enumerate(csv.DictReader(file)):
                n_rows += 1
                if row["name"].strip() == "blood" and row["category"].strip() == "0":
                    blood_idx = row_idx
        if n_rows < 1000:
            raise ValueError(f"selected_tags.csv looks truncated ({n_rows} rows)")
        if blood_idx < 0:
            print("[WARN] 'blood' tag not found in selected_tags.csv — Stage C disabled.")
            _TAGGER_STATE["failed"] = True
            return False

        input_name = session.get_inputs()[0].name
        warmup_input = np.zeros((1, 448, 448, 3), np.float32)
        try:
            warmup_output = session.run(None, {input_name: warmup_input})
        except Exception as exc:
            if active_provider != "CUDAExecutionProvider":
                raise
            print(f"[WARN] WD Tagger CUDA warm-up failed ({exc}); using CPU instead.")
            session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
            active_provider = "CPUExecutionProvider"
            cpu_reason = f"CUDA warm-up failed: {exc}"
            input_name = session.get_inputs()[0].name
            warmup_output = session.run(None, {input_name: warmup_input})

        out_len = len(warmup_output[0][0])
        if blood_idx >= out_len:
            raise ValueError(f"blood index {blood_idx} out of range for model output ({out_len})")

        _TAGGER_STATE.update({
            "ready": True,
            "session": session,
            "input_name": input_name,
            "blood_idx": blood_idx,
            "provider": active_provider,
            "model_path": model_path,
        })
        print(f"[INFO] WD blood tagger ready ({repo}) | Provider: {active_provider}.")
        on_gpu = active_provider != "CPUExecutionProvider"
        note_device("Stage 3 WD tagger", "GPU" if on_gpu else "CPU", "" if on_gpu else cpu_reason)
        return True
    except Exception as exc:
        print(f"[WARN] WD tagger init failed ({exc}) — Stage C will be skipped.")
        _TAGGER_STATE["failed"] = True
        return False


def _wd_blood_confidence(bgr: np.ndarray) -> float | None:
    """Runs one frame through the WD Tagger model.
    Retries on CPU if CUDA inference fails."""
    if not _TAGGER_STATE["ready"]:
        return None

    h, w = bgr.shape[:2]
    side = max(h, w)
    canvas = np.full((side, side, 3), 255, dtype=np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = bgr
    resized = cv2.resize(canvas, (448, 448), interpolation=cv2.INTER_AREA)
    inp = np.expand_dims(resized.astype(np.float32), 0)

    try:
        provider = _TAGGER_STATE.get("provider", "CPUExecutionProvider")
        if provider != "CPUExecutionProvider":
            with temporary_process_priority("above_normal"):
                pred = _TAGGER_STATE["session"].run(None, {_TAGGER_STATE["input_name"]: inp})[0][0]
        else:
            pred = _TAGGER_STATE["session"].run(None, {_TAGGER_STATE["input_name"]: inp})[0][0]
    except Exception as exc:
        if _TAGGER_STATE.get("provider") != "CPUExecutionProvider":
            print(f"[WARN] WD Tagger GPU inference failed ({exc}); switching to CPU.")
            try:
                import onnxruntime as ort
                session = ort.InferenceSession(_TAGGER_STATE["model_path"], providers=["CPUExecutionProvider"])
                _TAGGER_STATE["session"] = session
                _TAGGER_STATE["input_name"] = session.get_inputs()[0].name
                _TAGGER_STATE["provider"] = "CPUExecutionProvider"
                note_device("Stage 3 WD tagger", "CPU", f"CUDA inference failed: {exc}")
                pred = session.run(None, {_TAGGER_STATE["input_name"]: inp})[0][0]
            except Exception as cpu_exc:
                print(f"[WARN] WD Tagger CPU fallback also failed ({cpu_exc}).")
                _TAGGER_STATE["failed"] = True
                _TAGGER_STATE["ready"] = False
                return None
        else:
            print(f"[WARN] WD tagger inference failed ({exc}) — treating as unavailable.")
            _TAGGER_STATE["failed"] = True
            _TAGGER_STATE["ready"] = False
            return None

    if pred.min() < 0.0 or pred.max() > 1.0:
        pred = 1.0 / (1.0 + np.exp(-pred))
    return float(pred[_TAGGER_STATE["blood_idx"]])


def _lewd_skin_flag(bgr: np.ndarray, threshold_pct: float) -> bool:
    """Checks whether a frame has a skin region large enough to censor.
    Same mask and contour rule as detect_and_censor_lewd, without the blur."""
    if OPENCL_GPU_ACTIVE:
        try:
            ycrcb_gpu = cv2.cvtColor(cv2.UMat(bgr), cv2.COLOR_BGR2YCrCb)
            skin_u8 = cv2.inRange(ycrcb_gpu, (0, 135, 85), (255, 170, 125)).get()
        except Exception as exc:
            _disable_opencl(str(exc))
            skin_u8 = None
    else:
        skin_u8 = None
    if skin_u8 is None:
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]
        skin_u8 = (((cr >= 135) & (cr <= 170) & (cb >= 85) & (cb <= 125)).astype(np.uint8)) * 255

    total_area = bgr.shape[0] * bgr.shape[1]
    contours, _ = cv2.findContours(skin_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        if cv2.contourArea(cnt) > (total_area * (threshold_pct / 100.0)):
            return True
    return False


def _blood_decide_from_pre(res: dict, confidence: float | None) -> bool:
    """Applies the blood decision tree to values precomputed by the scan phase.
    Reproduces detect_and_censor_blood's checks and statistics exactly; the WD
    tagger confidence was measured beforehand, because it is a pure function
    of the frame pixels and never depends on earlier decisions."""
    global _LAST_BLOOD_FLAGGED
    if res["mean_sat"] < 15.0:
        _LAST_BLOOD_FLAGGED = False
        return False
    if CONFIG.get("BLOOD_CONTINUITY", True) and _LAST_BLOOD_FLAGGED and res["gate_ratio"] >= 0.1:
        BLOOD_STATS["continuity"] += 1
        _LAST_BLOOD_FLAGGED = True
        return True
    if res["gate_ratio"] < CONFIG["BLOOD_THRESHOLD_PERCENT"]:
        BLOOD_STATS["gate_clear"] += 1
        _LAST_BLOOD_FLAGGED = False
        return False
    votes = res["votes"]
    if CONFIG["BLOOD_TAGGER_VARIANTS"] and votes == 0:
        BLOOD_STATS["lighting_clear"] += 1
        _LAST_BLOOD_FLAGGED = False
        return False
    if confidence is not None:
        if confidence >= CONFIG["BLOOD_TAG_CONFIDENCE"]:
            BLOOD_STATS["tagger_flag"] += 1
            _LAST_BLOOD_FLAGGED = True
            return True
        BLOOD_STATS["tagger_clear"] += 1
        _LAST_BLOOD_FLAGGED = False
        return False
    if res["gate_ratio"] >= CONFIG["BLOOD_HIGH_PERCENT"]:
        BLOOD_STATS["instant"] += 1
        _LAST_BLOOD_FLAGGED = True
        return True
    if votes >= 2:
        BLOOD_STATS["degraded_flag"] += 1
        _LAST_BLOOD_FLAGGED = True
        return True
    BLOOD_STATS["tagger_clear"] += 1
    _LAST_BLOOD_FLAGGED = False
    return False


def _safety_precompute_frame(frames_dir: str, idx: int) -> dict:
    """Scan phase for one frame: only the cheap color checks, no tagger, no writes.
    The sequential censoring pass turns these values into decisions."""
    res = {"readable": False, "mean_sat": 0.0, "gate_ratio": 0.0, "votes": 0, "lewd": False}
    frame_bgr = cv2.imread(os.path.join(frames_dir, f"frame_{idx}.jpg"))
    if frame_bgr is None:
        return res
    res["readable"] = True

    if CONFIG["ENABLE_BLOOD_CENSOR"]:
        crimson_mask, mean_saturation = _blood_color_features(frame_bgr)
        res["mean_sat"] = mean_saturation
        if mean_saturation >= 15.0:
            total_pixels = frame_bgr.shape[0] * frame_bgr.shape[1]
            min_blob_px = max(30, int(total_pixels * CONFIG["BLOOD_BLOB_MIN_PERCENT"] / 100.0))
            gate_ratio = _blob_filtered_ratio(crimson_mask, total_pixels, min_blob_px)
            res["gate_ratio"] = gate_ratio
            if gate_ratio >= CONFIG["BLOOD_THRESHOLD_PERCENT"]:
                if CONFIG["BLOOD_TAGGER_VARIANTS"]:
                    votes = 0
                    for variant in _augmented_variants(frame_bgr):
                        variant_mask, _ = _blood_color_features(variant)
                        v_ratio = _blob_filtered_ratio(variant_mask, total_pixels, min_blob_px)
                        if v_ratio >= CONFIG["BLOOD_THRESHOLD_PERCENT"]:
                            votes += 1
                    res["votes"] = votes
                else:
                    res["votes"] = 2

    if CONFIG["ENABLE_LEWD_CENSOR"]:
        res["lewd"] = _lewd_skin_flag(frame_bgr, CONFIG["LEWD_THRESHOLD_PERCENT"])
    return res


def run_safety_precompute(frames_dir: str, total_frames: int) -> dict[int, dict]:
    """Scan phase of Stage 3: cheap color checks for every survivor.
    Runs on a thread pool because OpenCV releases the GIL, so the scans really
    do run in parallel. Returns {frame_index: scan values}."""
    scan_workers = max(1, int(CONFIG.get("CHUNK_WORKERS", 1)))
    if getattr(sys, "frozen", False):
        scan_workers = 1
    device_tag = "[GPU OpenCL]" if OPENCL_GPU_ACTIVE else f"[CPU x{scan_workers}]" if scan_workers > 1 else "[CPU]"

    results: dict[int, dict] = {}
    completed = 0
    t0 = time.perf_counter()
    scan_progress = ProgressLine("Scan", indent="    ")

    def scan_one(idx: int) -> tuple[int, dict]:
        return idx, _safety_precompute_frame(frames_dir, idx)

    indices = range(1, total_frames + 1)
    if scan_workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=scan_workers) as pool:
            for idx, res in pool.map(scan_one, indices):
                results[idx] = res
                completed += 1
                elapsed = time.perf_counter() - t0
                rate = completed / elapsed if elapsed > 0 else 0.0
                scan_progress.update(
                    completed, total_frames,
                    detail=f"{device_tag} | {rate:.1f}/s | Blood candidates: "
                           f"{sum(1 for r in results.values() if r['votes'] > 0):,}",
                )
    else:
        for idx in indices:
            _, res = scan_one(idx)
            results[idx] = res
            completed += 1
            elapsed = time.perf_counter() - t0
            rate = completed / elapsed if elapsed > 0 else 0.0
            scan_progress.update(
                completed, total_frames,
                detail=f"{device_tag} | {rate:.1f}/s | Blood candidates: "
                       f"{sum(1 for r in results.values() if r['votes'] > 0):,}",
            )

    candidates = sum(1 for r in results.values() if r["votes"] > 0)
    elapsed = time.perf_counter() - t0
    scan_progress.finish(
        f"{total_frames:,} frames scanned in {elapsed:.0f}s ({total_frames / max(0.001, elapsed):.1f}/s) "
        f"{device_tag} | Blood candidates for the tagger: {candidates:,}"
    )
    return results


def _wd_tagger_max_batch() -> int:
    """Checks how many frames the tagger model accepts per inference call.
    Models with a fixed batch of 1 are run frame by frame."""
    session = _TAGGER_STATE.get("session")
    if session is None:
        return 1
    try:
        shape = session.get_inputs()[0].shape
        batch_dim = shape[0]
        if isinstance(batch_dim, int) and batch_dim >= 1:
            return batch_dim
    except Exception:
        pass
    return 8


def _wd_blood_confidences(frame_indices: list[int], frames_dir: str) -> dict[int, float]:
    """Tagger phase of Stage 3: runs the candidate frames in batches.
    Batched inference keeps a GPU busy; the per-frame path stays as fallback."""
    if not _TAGGER_STATE["ready"] or not frame_indices:
        return {}
    provider = _TAGGER_STATE.get("provider", "CPUExecutionProvider")
    device_tag = {"CUDAExecutionProvider": "[GPU CUDA]", "DmlExecutionProvider": "[GPU DirectML]"}.get(
        provider, "[CPU]")
    max_batch = _wd_tagger_max_batch()
    confidence_map: dict[int, float] = {}

    def build_input(idx: int) -> np.ndarray:
        bgr = cv2.imread(os.path.join(frames_dir, f"frame_{idx}.jpg"))
        if bgr is None:
            return np.zeros((448, 448, 3), np.float32)
        h, w = bgr.shape[:2]
        side = max(h, w)
        canvas = np.full((side, side, 3), 255, dtype=np.uint8)
        y0, x0 = (side - h) // 2, (side - w) // 2
        canvas[y0:y0 + h, x0:x0 + w] = bgr
        resized = cv2.resize(canvas, (448, 448), interpolation=cv2.INTER_AREA)
        return resized.astype(np.float32)

    t0 = time.perf_counter()
    tag_progress = ProgressLine("WD tagger", indent="    ")
    try:
        if max_batch <= 1:
            for done, idx in enumerate(frame_indices, 1):
                confidence_map[idx] = _wd_blood_confidence(cv2.imread(os.path.join(frames_dir, f"frame_{idx}.jpg")))
                elapsed = time.perf_counter() - t0
                tag_progress.update(
                    done, len(frame_indices),
                    detail=f"{device_tag} | {done / max(0.001, elapsed):.1f}/s",
                )
        else:
            input_name = _TAGGER_STATE["input_name"]
            for start in range(0, len(frame_indices), max_batch):
                batch_idx = frame_indices[start:start + max_batch]
                batch = np.stack([build_input(idx) for idx in batch_idx])
                if provider == "CPUExecutionProvider":
                    preds = _TAGGER_STATE["session"].run(None, {input_name: batch})[0]
                else:
                    with temporary_process_priority("above_normal"):
                        preds = _TAGGER_STATE["session"].run(None, {input_name: batch})[0]
                for idx, pred in zip(batch_idx, preds):
                    if pred.min() < 0.0 or pred.max() > 1.0:
                        pred = 1.0 / (1.0 + np.exp(-pred))
                    confidence_map[idx] = float(pred[_TAGGER_STATE["blood_idx"]])
                elapsed = time.perf_counter() - t0
                tag_progress.update(
                    start + len(batch_idx), len(frame_indices),
                    detail=f"{device_tag} | batch {max_batch} | {start + len(batch_idx) / max(0.001, elapsed):.1f}/s",
                )
    except Exception as exc:
        print(f"\n[WARN] Batched tagger inference failed ({exc}); falling back to per-frame calls.")
        for idx in frame_indices:
            if idx not in confidence_map:
                bgr = cv2.imread(os.path.join(frames_dir, f"frame_{idx}.jpg"))
                value = _wd_blood_confidence(bgr) if bgr is not None else None
                if value is not None:
                    confidence_map[idx] = value

    elapsed = time.perf_counter() - t0
    tag_progress.finish(
        f"{len(confidence_map):,} frames tagged in {elapsed:.0f}s "
        f"({len(confidence_map) / max(0.001, elapsed):.1f}/s) {device_tag}"
    )
    return confidence_map


def run_safety_censoring(
    frames_dir: str,
    review_dir: str,
    pre_results: dict[int, dict],
    confidence_map: dict[int, float],
    total_frames: int,
) -> tuple[int, int]:
    """Censoring phase of Stage 3: applies the decisions in frame order.
    The blood continuity flag depends on the previous frame, so this pass is
    sequential, but it only re-reads and rewrites frames that get censored."""
    global _LAST_BLOOD_FLAGGED
    blood_count = 0
    lewd_count = 0
    _LAST_BLOOD_FLAGGED = False

    device_tag = "[CPU]"
    t0 = time.perf_counter()
    censor_progress = ProgressLine("Censoring", indent="    ")
    for idx in range(1, total_frames + 1):
        res = pre_results.get(idx)
        if res is None or not res["readable"]:
            censor_progress.update(
                idx, total_frames,
                detail=f"{device_tag} | Blood greyed: {blood_count} | Lewd blurred: {lewd_count}",
            )
            continue

        blood_flagged = False
        if CONFIG["ENABLE_BLOOD_CENSOR"]:
            blood_flagged = _blood_decide_from_pre(res, confidence_map.get(idx))

        frame_path = os.path.join(frames_dir, f"frame_{idx}.jpg")
        if blood_flagged:
            frame_bgr = _to_grey(cv2.imread(frame_path))
            # The original pipeline ran the lewd check on the already-greyed frame
            lewd_flagged = _lewd_skin_flag(frame_bgr, CONFIG["LEWD_THRESHOLD_PERCENT"]) \
                if CONFIG["ENABLE_LEWD_CENSOR"] else False
        elif res["lewd"]:
            frame_bgr = cv2.imread(frame_path)
            lewd_flagged = True
        else:
            censor_progress.update(
                idx, total_frames,
                detail=f"{device_tag} | {idx / max(0.001, time.perf_counter() - t0):.1f}/s | "
                       f"Blood greyed: {blood_count} | Lewd blurred: {lewd_count}",
            )
            continue

        if blood_flagged or lewd_flagged:
            if blood_flagged:
                blood_count += 1
            if lewd_flagged:
                if CONFIG["ENABLE_LEWD_CENSOR"]:
                    _, frame_bgr = detect_and_censor_lewd(frame_bgr, CONFIG["LEWD_THRESHOLD_PERCENT"])
                    lewd_count += 1
            if CONFIG["SAVE_CENSORED_REVIEW"]:
                write_jpeg(os.path.join(review_dir, f"frame_{idx}.jpg"),
                           cv2.imread(frame_path), ffmpeg_quality_to_jpeg(CONFIG["QUALITY_CLEAN"]))
            write_jpeg(frame_path, frame_bgr, ffmpeg_quality_to_jpeg(CONFIG["QUALITY_CLEAN"]))

        censor_progress.update(
            idx, total_frames,
            detail=f"{device_tag} | {idx / max(0.001, time.perf_counter() - t0):.1f}/s | "
                   f"Blood greyed: {blood_count} | Lewd blurred: {lewd_count}",
        )

    elapsed = time.perf_counter() - t0
    censor_progress.finish(
        f"{total_frames:,} frames censored in {elapsed:.0f}s "
        f"({total_frames / max(0.001, elapsed):.1f}/s) {device_tag} | "
        f"Blood greyed: {blood_count} | Lewd blurred: {lewd_count}"
    )
    return blood_count, lewd_count

def detect_and_censor_blood(bgr: np.ndarray, threshold_pct: float, base_dir: str = ".") -> tuple[bool, np.ndarray]:
    """Checks frames for blood using color and semantic filters.
    Confirmed frames are converted to greyscale with scene continuity handling."""
    global _LAST_BLOOD_FLAGGED
    if not CONFIG["ENABLE_BLOOD_CENSOR"]:
        _LAST_BLOOD_FLAGGED = False
        return False, bgr

    crimson_mask, mean_saturation = _blood_color_features(bgr)
    if mean_saturation < 15.0:
        _LAST_BLOOD_FLAGGED = False
        return False, bgr

    total_pixels = bgr.shape[0] * bgr.shape[1]
    min_blob_px = max(30, int(total_pixels * CONFIG["BLOOD_BLOB_MIN_PERCENT"] / 100.0))

    gate_ratio = _blob_filtered_ratio(crimson_mask, total_pixels, min_blob_px)
    if CONFIG.get("BLOOD_CONTINUITY", True) and _LAST_BLOOD_FLAGGED and gate_ratio >= 0.1:
        BLOOD_STATS["continuity"] += 1
        _LAST_BLOOD_FLAGGED = True
        return True, _to_grey(bgr)
    if gate_ratio < threshold_pct:
        BLOOD_STATS["gate_clear"] += 1
        _LAST_BLOOD_FLAGGED = False
        return False, bgr

    votes = 0
    if CONFIG["BLOOD_TAGGER_VARIANTS"]:
        for variant in _augmented_variants(bgr):
            variant_mask, _ = _blood_color_features(variant)
            v_ratio = _blob_filtered_ratio(variant_mask, total_pixels, min_blob_px)
            if v_ratio >= threshold_pct:
                votes += 1
        if votes == 0:

            BLOOD_STATS["lighting_clear"] += 1
            _LAST_BLOOD_FLAGGED = False
            return False, bgr
    else:
        votes = 2

    if CONFIG["BLOOD_WD_TAGGER"] and _init_blood_tagger(base_dir):
        confidence = _wd_blood_confidence(bgr)
        if confidence is not None:
            if confidence >= CONFIG["BLOOD_TAG_CONFIDENCE"]:
                BLOOD_STATS["tagger_flag"] += 1
                _LAST_BLOOD_FLAGGED = True
                return True, _to_grey(bgr)
            BLOOD_STATS["tagger_clear"] += 1
            _LAST_BLOOD_FLAGGED = False
            return False, bgr

    if gate_ratio >= CONFIG["BLOOD_HIGH_PERCENT"]:
        BLOOD_STATS["instant"] += 1
        _LAST_BLOOD_FLAGGED = True
        return True, _to_grey(bgr)
    if votes >= 2:
        BLOOD_STATS["degraded_flag"] += 1
        _LAST_BLOOD_FLAGGED = True
        return True, _to_grey(bgr)
    BLOOD_STATS["tagger_clear"] += 1
    _LAST_BLOOD_FLAGGED = False
    return False, bgr

def detect_and_censor_lewd(bgr: np.ndarray, threshold_pct: float) -> tuple[bool, np.ndarray]:
    """Detects large skin-colored regions and blurs qualifying areas.
    Returns whether censorship was applied and the processed frame."""
    if not CONFIG["ENABLE_LEWD_CENSOR"]:
        return False, bgr

    if OPENCL_GPU_ACTIVE:
        try:
            with temporary_process_priority("above_normal"):
                ycrcb_gpu = cv2.cvtColor(cv2.UMat(bgr), cv2.COLOR_BGR2YCrCb)
                skin_mask_gpu = cv2.inRange(ycrcb_gpu, (0, 135, 85), (255, 170, 125))
                skin_u8 = skin_mask_gpu.get()
        except Exception as exc:
            _disable_opencl(str(exc))
            ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
            cr = ycrcb[:, :, 1]
            cb = ycrcb[:, :, 2]
            skin_u8 = (((cr >= 135) & (cr <= 170) & (cb >= 85) & (cb <= 125)).astype(np.uint8)) * 255
    else:
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]
        skin_u8 = (((cr >= 135) & (cr <= 170) & (cb >= 85) & (cb <= 125)).astype(np.uint8)) * 255

    contours, _ = cv2.findContours(skin_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total_area = bgr.shape[0] * bgr.shape[1]
    modified = False
    result_bgr = bgr.copy()

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > (total_area * (threshold_pct / 100.0)):
            x, y, w, h = cv2.boundingRect(cnt)
            roi = result_bgr[y:y+h, x:x+w]
            kernel_w = (w // 10) | 1
            kernel_h = (h // 10) | 1
            ksize = (max(25, kernel_w), max(25, kernel_h))
            result_bgr[y:y+h, x:x+w] = cv2.GaussianBlur(roi, ksize, 0)
            modified = True

    return modified, result_bgr

def is_truly_black(gray: np.ndarray) -> bool:
    """Detects frames that are almost entirely black.
    Uses the configured luma limit and black-pixel percentage."""
    threshold = CONFIG["BLACK_PIXEL_MAX_LUMA"]
    req_pct = CONFIG["BLACK_PIXEL_PERCENT"]
    black_pixels = np.count_nonzero(gray <= threshold)
    pct = (black_pixels / gray.size) * 100.0
    return pct >= req_pct

def analyze_grid_difference(prev_gray: np.ndarray, curr_gray: np.ndarray) -> tuple[float, float]:
    """Compares two frames across a grid (STILL_GRID_SIZE by default).
    Returns the strongest local change and the overall average difference."""
    diff = cv2.absdiff(prev_gray, curr_gray)
    h, w = diff.shape
    grid = max(2, int(CONFIG.get("STILL_GRID_SIZE") or 16))
    rows, cols = grid, grid
    cell_h, cell_w = h // rows, w // cols

    # One reshape gives every cell average at once, with the same result as looping over the cells
    cells = diff[:rows * cell_h, :cols * cell_w].reshape(rows, cell_h, cols, cell_w)
    max_cell = float(cells.mean(axis=(1, 3)).max())

    overall = float(diff.mean())
    return max_cell, overall

def is_fading_transition(prev_gray: np.ndarray, curr_gray: np.ndarray) -> bool:
    """Checks whether a frame change resembles a brightness fade.
    Compares luminance shifts against normalized structural differences."""
    luma_prev = float(prev_gray.mean())
    luma_curr = float(curr_gray.mean())
    luma_shift = abs(luma_curr - luma_prev)

    if luma_shift < 1.0:
        return False

    norm_prev = prev_gray.astype(float) / max(3.0, luma_prev)
    norm_curr = curr_gray.astype(float) / max(3.0, luma_curr)
    struct_diff = float(np.abs(norm_prev - norm_curr).mean())

    return struct_diff <= 0.22

PAN_SETTINGS = {"ORB_FEATURES": 400}
PAN_ORB = cv2.ORB_create(nfeatures=PAN_SETTINGS["ORB_FEATURES"])
PAN_FEATURE_CACHE = {"image": None, "keypoints": None, "descriptors": None}


def pan_features(gray: np.ndarray):
    # Finds ORB features once per frame. The next frame pair reuses them instead of searching again
    if PAN_FEATURE_CACHE["image"] is gray:
        return PAN_FEATURE_CACHE["keypoints"], PAN_FEATURE_CACHE["descriptors"]
    keypoints, descriptors = PAN_ORB.detectAndCompute(gray, None)
    PAN_FEATURE_CACHE.update(image=gray, keypoints=keypoints, descriptors=descriptors)
    return keypoints, descriptors


def estimate_pan_transform(prev_gray: np.ndarray, curr_gray: np.ndarray):
    """Estimates camera movement between frames using ORB features.
    Returns the transform and its matching inlier ratio."""
    kp_a, desc_a = pan_features(prev_gray)
    kp_b, desc_b = pan_features(curr_gray)

    if desc_a is None or desc_b is None or len(kp_a) < 15 or len(kp_b) < 15:
        return None, 0.0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(desc_a, desc_b)
    if len(matches) < 15:
        return None, 0.0

    pts_a = np.float32([kp_a[m.queryIdx].pt for m in matches])
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in matches])

    transform, inlier_mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, 4.0)
    if transform is None:
        return None, 0.0

    inlier_ratio = float(inlier_mask.sum()) / len(matches)
    return transform, inlier_ratio

def compute_pan_residual(prev_gray: np.ndarray, curr_gray: np.ndarray, transform: np.ndarray) -> float:
    """Measures visual difference after aligning a frame to its predecessor.
    A low residual indicates that the change is mostly camera movement."""
    h, w = curr_gray.shape
    aligned = cv2.warpPerspective(prev_gray, transform, (w, h))
    coverage = cv2.warpPerspective(np.full_like(prev_gray, 255), transform, (w, h))
    valid = coverage > 0

    diff = cv2.absdiff(aligned, curr_gray)
    changed = (diff > 25) & valid
    valid_count = int(valid.sum())
    if valid_count == 0:
        return 100.0
    return (float(changed.sum()) / valid_count) * 100.0

class FadeBuffer:
    """Collects consecutive fade-transition frames.
    Keeps up to the configured maximum across the transition."""
    def __init__(self, max_frames: int = 5):
        """Initializes the fade-frame limit and an empty buffer.
        The limit controls how many frames survive a transition."""
        self.max_frames = max_frames
        self.buffer = []

    def add(self, frame_data: dict) -> None:
        """Adds a frame to the pending fade sequence.
        Frames are selected when the buffer is flushed."""
        self.buffer.append(frame_data)

    def is_empty(self) -> bool:
        """Reports whether the fade buffer contains pending frames.
        Used before deciding whether the buffer needs flushing."""
        return len(self.buffer) == 0

    def flush(self) -> list[dict]:
        """Selects representative frames from the pending fade sequence.
        Returns no more than the configured maximum and clears the buffer."""
        if not self.buffer:
            return []

        N = len(self.buffer)
        if N <= self.max_frames:
            kept = list(self.buffer)
        else:
            kept = []
            for k in range(self.max_frames):
                target_idx = int(round((k / (self.max_frames - 1)) * (N - 1)))
                kept.append(self.buffer[target_idx])

        self.buffer = []
        return kept

class PanBuffer:
    """Collects frames while a camera pan is detected.
    Long pans are reduced to start, middle, and end samples."""
    def __init__(self, min_seconds: float):
        """Stores the minimum pan duration and creates an empty buffer.
        Short pans can retain all of their frames."""
        self.min_seconds = min_seconds
        self.buffer = []

    def add(self, frame_data: dict) -> None:
        """Adds a frame to the pending camera-pan sequence.
        The sequence is evaluated when the pan ends."""
        self.buffer.append(frame_data)

    def is_empty(self) -> bool:
        """Reports whether the pan buffer contains pending frames.
        Used before deciding whether the buffer needs flushing."""
        return len(self.buffer) == 0

    def flush(self) -> list[dict]:
        """Selects frames to represent the completed camera pan.
        Long pans keep three samples; shorter pans keep their frames."""
        if not self.buffer:
            return []

        if len(self.buffer) == 1:
            kept = [self.buffer[0]]
            self.buffer = []
            return kept

        t_start = self.buffer[0]["time_s"] or 0.0
        t_end = self.buffer[-1]["time_s"] or 0.0
        duration = t_end - t_start

        if duration >= self.min_seconds and len(self.buffer) >= 3:
            first = self.buffer[0]
            mid = self.buffer[len(self.buffer) // 2]
            last = self.buffer[-1]
            first["pan_point"] = "start"
            mid["pan_point"] = "mid"
            last["pan_point"] = "end"
            kept = [first, mid, last]
        else:
            kept = list(self.buffer)

        self.buffer = []
        return kept

def compute_phash(gray: np.ndarray) -> np.ndarray:
    """64-bit DCT perceptual hash (pHash) of a grayscale frame.

    Same algorithm as the imagehash library's phash(): resize to 32x32, apply a
    2D DCT-II, keep the top-left 8x8 block and threshold it against its median.
    Reimplemented with plain numpy so no extra package has to be installed.
    Returns an array of 64 values (0/1); the distance between two hashes is the
    number of differing bits."""
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    pixels = small.astype(np.float64)
    n = 32
    k = np.arange(n).reshape(-1, 1)
    x = np.arange(n).reshape(1, -1)
    dct_m = np.cos(np.pi * (2 * x + 1) * k / (2.0 * n))
    dct = dct_m @ pixels @ dct_m.T
    low = dct[:8, :8]
    return (low > np.median(low)).flatten().astype(np.int8)


def hamming_distance(h1: np.ndarray, h2: np.ndarray) -> int:
    """Number of differing bits between two pHash signatures."""
    return int(np.count_nonzero(h1 != h2))


def downscale_gray(gray: np.ndarray, width: int = 480) -> np.ndarray:
    """Aspect-preserving grayscale downscale used for the SSIM confirm step."""
    h, w = gray.shape[:2]
    if w <= width:
        return gray
    nh = max(8, round(h * width / w))
    return cv2.resize(gray, (width, nh), interpolation=cv2.INTER_AREA)


def ssim_min_score(small1: np.ndarray, small2: np.ndarray) -> float:
    """Worst-window SSIM (Wang et al. 2004) between two downscaled gray frames.

    Returns the MINIMUM of the local SSIM map instead of its mean: the mean
    hides a small structural change (a tiny blob, an open mouth) inside an
    otherwise identical picture, while the minimum collapses whenever any
    local window changes structurally. Compression noise only lowers the
    minimum a little, so a high minimum means "same picture".
    Both inputs must already be downscaled to the same size (downscale_gray)."""
    a = small1.astype(np.float64)
    b = small2.astype(np.float64)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2

    def _blur(x: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    mu1, mu2 = _blur(a), _blur(b)
    mu1sq, mu2sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = _blur(a * a) - mu1sq
    s2 = _blur(b * b) - mu2sq
    s12 = _blur(a * b) - mu12
    ssim_map = ((2 * mu12 + c1) * (2 * s12 + c2)) / ((mu1sq + mu2sq + c1) * (s1 + s2 + c2))
    return float(ssim_map.min())


def filter_cyclical_loops(base_dir: str, survivors: list[dict], frames_dir: str, window_size: int = 24) -> list[dict]:
    """Scene-scoped duplicate removal among surviving frames.

    pHash + SSIM fusion: every survivor gets a 64-bit pHash signature (cheap
    scout). A frame whose pHash distance to any frame already kept in the
    current comparison group is at or below LOOP_PHASH_MAX_DISTANCE becomes a
    duplicate candidate, and the candidate is only confirmed (dropped) if the
    worst-window SSIM against that kept frame stays at or above LOOP_SSIM_MIN,
    i.e. no local part of the picture changed. The group resets when the scene
    changes (consecutive-frame pHash distance above LOOP_PHASH_SCENE_RESET),
    or when window_size frames have been seen, so duplicates are only ever
    removed within the same scene."""
    total_survivors = len(survivors)
    if total_survivors < 10:
        return survivors

    max_distance = int(CONFIG["LOOP_PHASH_MAX_DISTANCE"])
    scene_distance = int(CONFIG["LOOP_PHASH_SCENE_RESET"])
    ssim_min_confirm = float(CONFIG["LOOP_SSIM_MIN"])

    print("\n>>> STAGE 2: Detecting and Thinning Cyclical / Talking Animation Loops...")
    print(f"    • Comparison groups: up to {window_size} frames, reset on pan / scene change")
    print(f"    • Duplicate = pHash <= {max_distance} bits AND worst-window SSIM >= {ssim_min_confirm:.2f} (scout + confirm)")
    print("    • Keeps the first occurrence of each distinct frame within a scene")

    keep_flags = [True] * total_survivors
    refs: list = []          # pHash signatures of kept frames in the current group
    ref_grays: list = []     # downscaled grays of the same kept frames (SSIM confirm)
    group_seen = 0           # frames (kept + removed) in the current group
    groups_started = 1
    frames_thinned = 0
    comparisons = 0
    prev_hash = None         # hash of the previous frame, kept or dropped
    loop_progress = ProgressLine("Loop detection")

    for idx in range(total_survivors):
        loop_progress.update(
            idx,
            total_survivors,
            detail=f"{groups_started:,} groups | {frames_thinned:,} removed | {comparisons:,} comparisons",
        )

        fnum = survivors[idx]["final_number"]
        path = os.path.join(frames_dir, f"frame_{fnum}.jpg")
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            gray = np.zeros((16, 16), dtype=np.uint8)
        frame_hash = compute_phash(gray)
        frame_small = downscale_gray(gray)

        # Reset the comparison group: window exhausted, or the previous frame
        # differs strongly enough to mark a pan / scene change.
        if group_seen >= window_size:
            refs = []
            ref_grays = []
            group_seen = 0
            groups_started += 1
        elif prev_hash is not None and group_seen > 0:
            comparisons += 1
            if hamming_distance(frame_hash, prev_hash) > scene_distance:
                refs = []
                ref_grays = []
                group_seen = 0
                groups_started += 1
        prev_hash = frame_hash

        # Drop the frame if it matches anything already kept in this group:
        # pHash is the scout (small hamming distance), SSIM the confirm step
        # (no local structural change anywhere in the picture).
        is_duplicate = False
        if refs:
            ref_stack = np.stack(refs)
            distances = np.count_nonzero(ref_stack != frame_hash, axis=1)
            comparisons += len(refs)
            for ref_pos in np.nonzero(distances <= max_distance)[0]:
                comparisons += 1
                if ssim_min_score(frame_small, ref_grays[int(ref_pos)]) >= ssim_min_confirm:
                    is_duplicate = True
                    break

        if is_duplicate:
            keep_flags[idx] = False
            frames_thinned += 1
            group_seen += 1
            continue

        refs.append(frame_hash)
        ref_grays.append(frame_small)
        group_seen += 1

    loop_progress.finish(
        f"{groups_started:,} groups | {frames_thinned:,} redundant frames removed"
    )

    print(f"    • Scanned {groups_started} comparison group(s).")
    print(f"    • Removed {frames_thinned} duplicate frames (first occurrence kept).")

    temp_frames_dir = os.path.join(base_dir, "frames_temp")
    if os.path.exists(temp_frames_dir):
        shutil.rmtree(temp_frames_dir)
    os.makedirs(temp_frames_dir, exist_ok=True)

    new_survivors = []
    new_timestamps = {}
    new_idx = 1
    rewrite_progress = ProgressLine("Rewriting loop-filtered frames")

    for idx, (surv, keep) in enumerate(zip(survivors, keep_flags)):
        old_fnum = surv["final_number"]
        old_path = os.path.join(frames_dir, f"frame_{old_fnum}.jpg")

        if keep and os.path.exists(old_path):
            new_path = os.path.join(temp_frames_dir, f"frame_{new_idx}.jpg")
            shutil.move(old_path, new_path)
            new_survivors.append({
                "final_number": new_idx,
                "time_s": surv["time_s"]
            })
            new_timestamps[str(new_idx)] = format_timestamp(surv["time_s"] or 0.0)
            new_idx += 1
        elif os.path.exists(old_path):
            os.remove(old_path)
        rewrite_progress.update(
            idx + 1,
            total_survivors,
            detail=f"{len(new_survivors):,} retained",
        )

    rewrite_progress.finish(f"{len(new_survivors):,} frames retained")

    shutil.rmtree(frames_dir)
    shutil.move(temp_frames_dir, frames_dir)

    ts_path = os.path.join(base_dir, "timestamps.json")
    with open(ts_path, "w", encoding="utf-8") as f:
        json.dump(new_timestamps, f, indent=2)

    print(f"[INFO] Stage 2 Complete! Clean survivors remaining: {len(new_survivors)} frames.")
    return new_survivors

def find_english_sub_stream(video_path: str) -> int:
    """Finds a usable English subtitle stream in the video.
    Falls back to the first available text subtitle stream."""
    try:
        cmd = [
            "ffprobe", "-v", "error", "-select_streams", "s",
            "-show_entries", "stream=index:stream_tags=language,title:stream=codec_name",
            "-of", "json", video_path
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        data = json.loads(res.stdout)
        streams = data.get("streams", [])

        if not streams:
            return -1

        for i, s in enumerate(streams):
            tags = s.get("tags", {})
            lang = tags.get("language", "").lower()
            title = tags.get("title", "").lower()
            codec = s.get("codec_name", "").lower()

            if codec in ("hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle"):
                continue

            if lang in ("eng", "en", "english") or "english" in title or "eng" in title:
                print(f"[INFO] Auto-detected English subtitle stream: #{i} ({codec})")
                return i

        for i, s in enumerate(streams):
            codec = s.get("codec_name", "").lower()
            if codec not in ("hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle"):
                print(f"[INFO] Using first text subtitle stream: #{i} ({codec})")
                return i

        return -1
    except Exception as e:
        print(f"[WARN] Subtitle probe failed: {e}")
        return -1

def escape_sub_path(path: str) -> str:
    """Escapes a subtitle file path for FFmpeg filter syntax.
    Applies Windows-specific path handling when required."""
    if platform.system() == "Windows":
        path = path.replace("\\", "/").replace(":", "\\:")
    return path.replace("'", "'\\''")

def burn_subtitles(
    base_dir: str,
    video_path: str,
    survivors: list[dict],
    sub_stream: int,
    output_dir: str | None = None,
    work_dir: str | None = None,
) -> bool:
    """Burns the source subtitle stream into the current frame sequence.
    Can write to a staging folder so existing commentsubs remain recoverable."""
    subs_dir = output_dir or os.path.join(base_dir, "commentsubs")
    os.makedirs(subs_dir, exist_ok=True)

    if sub_stream < 0 or not survivors:
        print("[INFO] No subtitle stream found or no frames available. commentsubs will be empty.")
        return True

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("[ERROR] FFmpeg was not found in PATH.")
        return False

    work_dir = work_dir or base_dir
    os.makedirs(work_dir, exist_ok=True)
    ass_path = os.path.join(work_dir, "subs_extracted.ass")
    timing_path = os.path.join(work_dir, "subs_timing_list.txt")

    try:
        for survivor in survivors:
            number = int(survivor["final_number"])
            frame_path = os.path.join(base_dir, "frames", f"frame_{number}.jpg")
            if not os.path.isfile(frame_path):
                print(f"[ERROR] Missing frame_{number}.jpg; subtitle rebuilding was stopped.")
                return False

        print("[INFO] Extracting subtitle track...")
        cmd_extract = [
            ffmpeg, "-hide_banner", "-y", "-i", video_path,
            "-map", f"0:s:{sub_stream}", "-c:s", "ass", ass_path
        ]
        try:
            extract_duration, _ = probe_video_timing(video_path)
        except Exception:
            extract_duration = None
        extract_result = run_ffmpeg_with_progress(
            cmd_extract,
            total_duration=extract_duration,
            label="Subtitle extraction",
            cwd=base_dir,
        )
        if extract_result.returncode != 0 or not os.path.isfile(ass_path):
            detail = (extract_result.stderr or "").strip().splitlines()
            print("[WARN] Could not extract the selected subtitle stream.")
            if detail:
                print(f"       {detail[-1]}")
            return False

        lines = ["ffconcat version 1.0"]
        manifest_progress = ProgressLine("Subtitle timing map")
        for index, item in enumerate(survivors[:-1]):
            number = int(item["final_number"])
            time_a = float(item["time_s"])
            time_b = float(survivors[index + 1]["time_s"])
            duration = max(0.001, time_b - time_a)
            frame_path = os.path.abspath(os.path.join(base_dir, "frames", f"frame_{number}.jpg"))
            manifest_path = os.path.relpath(frame_path, os.path.dirname(timing_path)).replace("\\", "/")
            manifest_path = manifest_path.replace("'", "'\\''")
            lines.append(f"file '{manifest_path}'")
            lines.append(f"duration {duration:.9f}")
            manifest_progress.update(index + 1, max(1, len(survivors) - 1))
        last_number = int(survivors[-1]["final_number"])
        last_frame_path = os.path.abspath(os.path.join(base_dir, "frames", f"frame_{last_number}.jpg"))
        last_manifest_path = os.path.relpath(last_frame_path, os.path.dirname(timing_path)).replace("\\", "/")
        last_manifest_path = last_manifest_path.replace("'", "'\\''")
        lines.append(f"file '{last_manifest_path}'")
        lines.append("duration 0.041667")

        with open(timing_path, "w", encoding="utf-8", newline="\n") as file:
            file.write("\n".join(lines) + "\n")
        manifest_progress.finish(f"{len(survivors):,} frame timings prepared")

        os.makedirs(subs_dir, exist_ok=True)
        start_time = float(survivors[0]["time_s"])
        subtitle_filter = f"setpts=PTS+{start_time:.9f}/TB,subtitles='{escape_sub_path(ass_path)}'"
        print(f"[INFO] Burning subtitles into {len(survivors):,} frames...")

        cmd_burn = [ffmpeg, "-hide_banner", "-y"]
        cmd_burn.extend([
            "-f", "concat", "-safe", "0", "-i", timing_path,
            "-vf", subtitle_filter,
            "-vsync", "passthrough",
            "-q:v", str(CONFIG["QUALITY_SUBS"]),
            os.path.join(subs_dir, "frame_%d.jpg")
        ])
        burn_duration = max(0.1, float(survivors[-1]["time_s"]) + 0.041667)
        burn_result = run_ffmpeg_with_progress(
            cmd_burn,
            total_duration=burn_duration,
            label="Subtitle rendering",
            cwd=base_dir,
        )
        if burn_result.returncode != 0:
            detail = (burn_result.stderr or "").strip().splitlines()
            print("[ERROR] FFmpeg failed while burning subtitles.")
            if detail:
                print(f"       {detail[-1]}")
            return False

        output_pattern = re.compile(r"^frame_(\d+)\.jpg$", re.IGNORECASE)
        output_numbers = sorted(
            int(match.group(1))
            for name in os.listdir(subs_dir)
            if (match := output_pattern.match(name))
        )
        expected_numbers = list(range(1, len(survivors) + 1))
        if output_numbers != expected_numbers:
            print(f"[ERROR] Subtitle output is incomplete: expected {len(expected_numbers)} images, generated {len(output_numbers)}.")
            return False

        print(f"[INFO] Subtitle images generated successfully ({len(output_numbers):,} frames).")
        return True
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"[ERROR] Subtitle generation failed: {exc}")
        return False
    finally:
        for temporary_path in (ass_path, timing_path):
            if os.path.exists(temporary_path):
                try:
                    os.remove(temporary_path)
                except OSError:
                    pass

def _format_missing_ranges(numbers: list[int]) -> str:
    """Groups missing frame numbers into compact ranges.
    Returns a readable summary for the repair confirmation prompt."""
    if not numbers:
        return "None"
    ranges = []
    start = previous = numbers[0]
    for number in numbers[1:]:
        if number == previous + 1:
            previous = number
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = number
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ", ".join(ranges)


def _load_repair_metadata(base_dir: str, frame_numbers: set[int]) -> tuple[dict | list | None, dict | None, set[int]]:
    """Loads timestamp sidecars and prepares their renumbered contents.
    Retains original source times while removing entries for missing images."""
    precise_path = os.path.join(base_dir, "frame_timestamps.json")
    simple_path = os.path.join(base_dir, "timestamps.json")
    precise_data = None
    simple_data = None
    expected_numbers = set(frame_numbers)

    if os.path.isfile(precise_path):
        with open(precise_path, "r", encoding="utf-8") as file:
            precise_data = json.load(file)
        entries = precise_data.get("frames", []) if isinstance(precise_data, dict) else precise_data
        if not isinstance(entries, list):
            raise ValueError("frame_timestamps.json has an unsupported format.")
        metadata_numbers = []
        for item in entries:
            number = int(item["frame"])
            timestamp = float(item["time_s"])
            if number < 1 or not np.isfinite(timestamp) or timestamp < 0:
                raise ValueError("frame_timestamps.json contains an invalid entry.")
            metadata_numbers.append(number)
        if len(metadata_numbers) != len(set(metadata_numbers)):
            raise ValueError("frame_timestamps.json contains duplicate frame numbers.")
        expected_numbers.update(metadata_numbers)

    if os.path.isfile(simple_path):
        with open(simple_path, "r", encoding="utf-8") as file:
            simple_data = json.load(file)
        if not isinstance(simple_data, dict):
            raise ValueError("timestamps.json has an unsupported format.")
        for key in simple_data:
            if str(key).isdigit():
                expected_numbers.add(int(key))

    upper_bound = max(expected_numbers, default=0)
    missing_numbers = set(range(1, upper_bound + 1)) - frame_numbers
    return precise_data, simple_data, missing_numbers


def repair_frames(base_dir: str) -> bool:
    """Compacts the surviving frames and remaps matching review images.
    Preserves original timestamps and leaves commentsubs for Finalize to rebuild."""
    frames_dir = os.path.join(base_dir, "frames")
    if not os.path.isdir(frames_dir):
        print("  [ERROR] frames/ was not found. Run extraction first.")
        return False

    frame_pattern = re.compile(r"^frame_(\d+)\.jpg$", re.IGNORECASE)
    frame_paths: dict[int, str] = {}
    frame_filenames = os.listdir(frames_dir)
    scan_progress = ProgressLine("Scanning frame folder", indent="  ")
    for scan_index, filename in enumerate(frame_filenames, 1):
        match = frame_pattern.match(filename)
        if match:
            number = int(match.group(1))
            if number in frame_paths:
                scan_progress.finish()
                print(f"  [ERROR] Multiple files use frame number {number}.")
                print("  Rename the duplicate manually before finalizing.")
                return False
            frame_paths[number] = os.path.join(frames_dir, filename)
        scan_progress.update(scan_index, max(1, len(frame_filenames)), detail="checking filenames")
    scan_progress.finish(f"{len(frame_paths):,} frames found")

    if not frame_paths:
        print("  [ERROR] No frame_N.jpg files were found in frames/.")
        return False

    original_numbers = sorted(frame_paths)
    try:
        precise_data, simple_data, missing_map = _load_repair_metadata(base_dir, set(original_numbers))
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        print(f"  [ERROR] Could not read timestamp metadata: {exc}")
        print("  No files were changed.")
        return False

    missing_numbers = sorted(missing_map)
    old_to_new = {old_number: new_number for new_number, old_number in enumerate(original_numbers, 1)}
    changed_count = sum(old != new for old, new in old_to_new.items())
    review_dir = os.path.join(base_dir, "censored_review")
    legacy_review_names = False
    if os.path.isdir(review_dir):
        legacy_review_names = any(
            re.match(r"^frame_\d+_original\.jpg$", name, re.IGNORECASE)
            for name in os.listdir(review_dir)
        )

    if not missing_numbers and changed_count == 0 and not legacy_review_names:
        print(f"\n  [INFO] frames/ is already continuous ({len(original_numbers):,} frames).")
        print("  No renumbering is necessary.")
        return True

    print("\n  ── Frame Repair Preview ─────────────────────────────")
    print(f"  Existing frames:  {len(original_numbers):,}")
    print(f"  Missing numbers:  {_format_missing_ranges(missing_numbers)}")
    print(f"  Frames after repair: {len(original_numbers):,} (renumbered from 1)")
    print("  Matching censored-review images will receive the same new numbers.")
    with temporary_process_priority("normal"):
        confirm = input("\n  Repair and renumber these frames? (y/n): ").strip().lower()
    if confirm != "y":
        print("  Finalize cancelled before changing files.")
        return False

    plan: list[tuple[str, str, str]] = []
    staged_root = None
    moved_to_stage: list[tuple[str, str, str]] = []
    moved_to_destination: list[tuple[str, str, str]] = []
    metadata_originals: dict[str, bytes] = {}
    metadata_replacements: dict[str, object] = {}
    precise_entries_after = None

    try:
        for old_number, source_path in frame_paths.items():
            new_number = old_to_new[old_number]
            destination_path = os.path.join(frames_dir, f"frame_{new_number}.jpg")
            if os.path.normcase(os.path.abspath(source_path)) != os.path.normcase(os.path.abspath(destination_path)):
                plan.append((source_path, "frames", destination_path))

        review_pattern = re.compile(r"^frame_(\d+)(?:_original)?\.jpg$", re.IGNORECASE)
        if os.path.isdir(review_dir):
            for filename in os.listdir(review_dir):
                match = review_pattern.match(filename)
                if not match:
                    continue
                old_number = int(match.group(1))
                source_path = os.path.join(review_dir, filename)
                if old_number in old_to_new:
                    destination_name = f"frame_{old_to_new[old_number]}.jpg"
                else:
                    orphan_name = f"orphan_{filename}"
                    destination_name = orphan_name
                    suffix = 2
                    while os.path.exists(os.path.join(review_dir, destination_name)):
                        stem, extension = os.path.splitext(orphan_name)
                        destination_name = f"{stem}_{suffix}{extension}"
                        suffix += 1
                destination_path = os.path.join(review_dir, destination_name)
                if os.path.normcase(os.path.abspath(source_path)) != os.path.normcase(os.path.abspath(destination_path)):
                    plan.append((source_path, "censored_review", destination_path))

        normalized_destinations = [os.path.normcase(os.path.abspath(item[2])) for item in plan]
        if len(normalized_destinations) != len(set(normalized_destinations)):
            raise RuntimeError("Multiple review images would map to the same frame number. Resolve duplicate review images first.")

        source_paths = {os.path.normcase(os.path.abspath(item[0])) for item in plan}
        for source_path, _, destination_path in plan:
            destination_key = os.path.normcase(os.path.abspath(destination_path))
            if os.path.exists(destination_path) and destination_key not in source_paths:
                raise RuntimeError(f"Repair would overwrite an unrelated file: {destination_path}")

        if precise_data is not None:
            precise_path = os.path.join(base_dir, "frame_timestamps.json")
            old_entries = precise_data.get("frames", []) if isinstance(precise_data, dict) else precise_data
            new_entries = []
            for item in old_entries:
                old_number = int(item["frame"])
                if old_number in old_to_new:
                    updated = dict(item)
                    updated["frame"] = old_to_new[old_number]
                    new_entries.append(updated)
            new_entries.sort(key=lambda item: int(item["frame"]))
            precise_entries_after = len(new_entries)
            if isinstance(precise_data, dict):
                updated_precise = dict(precise_data)
                updated_precise["frames"] = new_entries
            else:
                updated_precise = new_entries
            metadata_replacements[precise_path] = updated_precise

        if simple_data is not None:
            simple_path = os.path.join(base_dir, "timestamps.json")
            updated_simple = {key: value for key, value in simple_data.items() if not str(key).isdigit()}
            remapped_values = {}
            for old_key, value in simple_data.items():
                if str(old_key).isdigit() and int(old_key) in old_to_new:
                    remapped_values[str(old_to_new[int(old_key)])] = value
            updated_simple.update(remapped_values)
            metadata_replacements[simple_path] = dict(sorted(
                updated_simple.items(),
                key=lambda item: (0, int(item[0])) if str(item[0]).isdigit() else (1, str(item[0]))
            ))

        staged_root = tempfile.mkdtemp(prefix=".efioex7_frame_repair_", dir=base_dir)
        stage_paths = []
        for index, (source_path, folder_name, destination_path) in enumerate(plan):
            stage_path = os.path.join(staged_root, f"file_{index:08d}.tmp")
            stage_paths.append((source_path, stage_path, destination_path))

        repair_progress = ProgressLine("Renumbering frames and review images", indent="  ")
        total_moves = max(1, len(stage_paths) * 2)
        for move_index, (source_path, stage_path, destination_path) in enumerate(stage_paths, 1):
            shutil.move(source_path, stage_path)
            moved_to_stage.append((source_path, stage_path, destination_path))
            repair_progress.update(
                move_index,
                total_moves,
                detail="staging files",
            )

        for move_index, (source_path, stage_path, destination_path) in enumerate(stage_paths, len(stage_paths) + 1):
            shutil.move(stage_path, destination_path)
            moved_to_destination.append((source_path, stage_path, destination_path))
            repair_progress.update(
                move_index,
                total_moves,
                detail="placing files",
            )
        repair_progress.finish(f"{len(stage_paths):,} file mappings applied")

        for metadata_path, replacement in metadata_replacements.items():
            with open(metadata_path, "rb") as file:
                metadata_originals[metadata_path] = file.read()
            temporary_path = os.path.join(staged_root, os.path.basename(metadata_path) + ".new")
            with open(temporary_path, "w", encoding="utf-8") as file:
                json.dump(replacement, file, indent=2)
                file.write("\n")
            os.replace(temporary_path, metadata_path)

        print("\n  [SUCCESS] Frame numbering repaired.")
        print(f"  Frames retained: {len(original_numbers):,}")
        print(f"  Missing frame numbers removed: {len(missing_numbers):,}")
        print(f"  New sequence: frame_1.jpg through frame_{len(original_numbers)}.jpg")
        review_count = sum(1 for _, folder, _ in plan if folder == "censored_review")
        orphan_count = sum(
            1 for _, folder, destination in plan
            if folder == "censored_review" and os.path.basename(destination).startswith("orphan_")
        )
        if review_count:
            print(f"  Censored-review images renamed: {review_count:,}")
        if orphan_count:
            print(f"  Unmatched review images preserved as orphans: {orphan_count:,}")
        if precise_data is None:
            print("  [WARN] frame_timestamps.json was not found.")
        elif precise_entries_after is not None and precise_entries_after < len(original_numbers):
            print(f"  [WARN] {len(original_numbers) - precise_entries_after} surviving frames have no precise timestamp entry.")
        print("  Original source timestamps were retained.")
        return True

    except Exception as exc:
        for metadata_path, original_bytes in metadata_originals.items():
            try:
                restore_path = metadata_path + ".restore"
                with open(restore_path, "wb") as file:
                    file.write(original_bytes)
                os.replace(restore_path, metadata_path)
            except OSError:
                pass

        if moved_to_destination and staged_root:
            for source_path, stage_path, destination_path in reversed(moved_to_destination):
                try:
                    if os.path.exists(destination_path):
                        shutil.move(destination_path, stage_path)
                except OSError:
                    pass
        if moved_to_stage:
            for source_path, stage_path, destination_path in reversed(moved_to_stage):
                try:
                    if os.path.exists(stage_path):
                        os.makedirs(os.path.dirname(source_path), exist_ok=True)
                        shutil.move(stage_path, source_path)
                except OSError:
                    pass
        print(f"\n  [ERROR] Frame repair failed: {exc}")
        print("  The program attempted to restore original filenames and metadata.")
        return False
    finally:
        if staged_root and os.path.isdir(staged_root):
            shutil.rmtree(staged_root, ignore_errors=True)


def _read_frame_timeline(base_dir: str) -> tuple[list[dict], dict]:
    """Validates numbered frames against their precise timestamp sidecar.
    Returns one chronological record for every image in the folder."""
    frames_dir = os.path.join(base_dir, "frames")
    timestamp_path = os.path.join(base_dir, "frame_timestamps.json")
    if not os.path.isdir(frames_dir):
        raise ValueError("frames/ was not found.")
    if not os.path.isfile(timestamp_path):
        raise ValueError("frame_timestamps.json was not found. Run extraction with this version first.")

    pattern = re.compile(r"^frame_(\d+)\.jpg$", re.IGNORECASE)
    frame_numbers = sorted(
        int(match.group(1))
        for name in os.listdir(frames_dir)
        if (match := pattern.match(name))
    )
    if not frame_numbers:
        raise ValueError("No frame_N.jpg images were found in frames/.")
    expected = list(range(1, len(frame_numbers) + 1))
    if frame_numbers != expected:
        missing = sorted(set(expected) - set(frame_numbers))
        extra = sorted(set(frame_numbers) - set(expected))
        details = []
        if missing:
            details.append(f"missing frame numbers: {_format_missing_ranges(missing)}")
        if extra:
            details.append(f"unexpected frame numbers: {extra[:12]}")
        raise ValueError("Frame numbering is not continuous (" + "; ".join(details) + "). Run Finalize first.")

    with open(timestamp_path, "r", encoding="utf-8") as file:
        timestamp_data = json.load(file)
    if isinstance(timestamp_data, dict):
        entries = timestamp_data.get("frames", [])
    elif isinstance(timestamp_data, list):
        entries = timestamp_data
        timestamp_data = {"frames": entries}
    else:
        raise ValueError("frame_timestamps.json has an unsupported format.")
    if not isinstance(entries, list) or not entries:
        raise ValueError("frame_timestamps.json contains no frame records.")

    by_number = {}
    for item in entries:
        number = int(item["frame"])
        time_s = float(item["time_s"])
        if number < 1 or not np.isfinite(time_s) or time_s < 0:
            raise ValueError("frame_timestamps.json contains an invalid frame number or time.")
        if number in by_number:
            raise ValueError(f"frame_timestamps.json contains duplicate frame_{number} entries.")
        by_number[number] = time_s

    if sorted(by_number) != expected:
        missing_times = sorted(set(expected) - set(by_number))
        missing_images = sorted(set(by_number) - set(expected))
        details = []
        if missing_times:
            details.append(f"frames without timestamps: {missing_times[:12]}")
        if missing_images:
            details.append(f"timestamps without frames: {missing_images[:12]}")
        raise ValueError("Frame files and timestamp metadata do not match (" + "; ".join(details) + "). Run Finalize first.")

    survivors = [{"final_number": number, "time_s": by_number[number]} for number in expected]
    times = [item["time_s"] for item in survivors]
    # Some sources (VFR MKVs especially) carry two frames on the same PTS, so
    # consecutive survivors can share a timestamp. Refusing to reconstruct is
    # the wrong answer: nudge non-increasing times forward by half a typical
    # frame interval so every preview duration stays positive, and report it.
    positive_deltas = sorted(b - a for a, b in zip(times, times[1:]) if b > a)
    if positive_deltas:
        half_step = max(0.5 * positive_deltas[len(positive_deltas) // 2], 0.0005)
    else:
        half_step = 1.0 / 48.0
    repaired = 0
    for position in range(1, len(times)):
        if times[position] <= times[position - 1]:
            times[position] = times[position - 1] + half_step
            survivors[position]["time_s"] = times[position]
            repaired += 1
    if repaired:
        print(f"  [WARN] {repaired} frame timestamp(s) were not strictly increasing "
              f"(duplicate PTS on the source). Nudged forward by {half_step * 1000:.1f} ms for reconstruction.")

    for number in expected:
        image_path = os.path.join(frames_dir, f"frame_{number}.jpg")
        if not os.path.isfile(image_path):
            raise ValueError(f"Missing generated image: frame_{number}.jpg")
    return survivors, timestamp_data


def finalize_manual_changes(base_dir: str) -> None:
    """Repairs user-edited frame numbering and rebuilds subtitle images.
    Keeps the reconstructed preview as a separate, optional operation."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        print("  [ERROR] FFmpeg and FFprobe must both be available in PATH.")
        return

    timestamp_path = os.path.join(base_dir, "frame_timestamps.json")
    if not os.path.isfile(timestamp_path):
        print("  [ERROR] frame_timestamps.json was not found. Run extraction with this version first.")
        return
    try:
        with open(timestamp_path, "r", encoding="utf-8") as file:
            timestamp_data = json.load(file)
        if not isinstance(timestamp_data, dict):
            raise ValueError("Unsupported timestamp metadata format.")
        saved_source = timestamp_data.get("source_video")
        if not saved_source:
            raise ValueError("The timestamp metadata does not identify its source video.")
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        print(f"  [ERROR] Could not identify the source video: {exc}")
        return

    saved_path = saved_source if os.path.isabs(saved_source) else os.path.join(base_dir, saved_source)
    if os.path.isfile(saved_path):
        video_path = os.path.abspath(saved_path)
        print(f"  [INFO] Using extraction source: {os.path.basename(video_path)}")
    else:
        print(f"  [WARN] Extraction source was not found: {saved_source}")
        with temporary_process_priority("normal"):
            selected = select_video_file(base_dir)
        if not selected:
            return
        video_path = selected if os.path.isabs(selected) else os.path.join(base_dir, selected)
        video_path = os.path.abspath(video_path)

    if os.path.normcase(os.path.basename(saved_source)) != os.path.normcase(os.path.basename(video_path)):
        print(f"  [WARN] These frames were extracted from: {saved_source}")
        print(f"  Selected subtitle source: {os.path.basename(video_path)}")
        with temporary_process_priority("normal"):
            confirm_source = input("  Rebuild subtitles using this different source? (y/n): ").strip().lower()
        if confirm_source != "y":
            print("  Finalize cancelled.")
            return

    print("\n  ── Finalize Manual Changes ─────────────────────────")
    print("  1. Repair and renumber surviving frames.")
    print("  2. Keep each surviving frame's original source timestamp.")
    print("  3. Rebuild commentsubs/ from the corrected frames.")
    print("  This does not rerun extraction, censorship, or video reconstruction.")

    if not repair_frames(base_dir):
        return

    try:
        survivors, updated_timestamp_data = _read_frame_timeline(base_dir)
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        print(f"\n  [ERROR] Finalize cannot safely rebuild commentsubs: {exc}")
        print("  The frame repair may have completed, but subtitle output was left untouched.")
        return

    sub_stream = int(CONFIG.get("SUBTITLE_STREAM", -1))
    if sub_stream < 0:
        sub_stream = find_english_sub_stream(video_path)

    staging_root = tempfile.mkdtemp(prefix=".efioex7_finalize_", dir=base_dir)
    staged_commentsubs = os.path.join(staging_root, "commentsubs")
    os.makedirs(staged_commentsubs, exist_ok=True)
    try:
        success = burn_subtitles(
            base_dir,
            video_path,
            survivors,
            sub_stream,
            output_dir=staged_commentsubs,
            work_dir=staging_root,
        )
        if not success:
            print("  [ERROR] commentsubs/ was not replaced. The previous folder was preserved.")
            return

        commentsubs_path = os.path.join(base_dir, "commentsubs")
        backup_path = os.path.join(base_dir, ".efioex7_commentsubs_backup")
        if os.path.exists(backup_path):
            shutil.rmtree(backup_path, ignore_errors=True)
        had_previous = os.path.exists(commentsubs_path)
        if had_previous:
            os.replace(commentsubs_path, backup_path)
        try:
            os.replace(staged_commentsubs, commentsubs_path)
        except Exception:
            if had_previous and os.path.exists(backup_path):
                os.replace(backup_path, commentsubs_path)
            raise
        if os.path.isdir(backup_path):
            shutil.rmtree(backup_path, ignore_errors=True)

        generated_count = sum(
            1 for name in os.listdir(commentsubs_path)
            if re.match(r"^frame_\d+\.jpg$", name, re.IGNORECASE)
        )
        print("\n  [SUCCESS] Finalize completed.")
        print(f"  Frames: {len(survivors):,} | commentsubs images: {generated_count:,}")
        print("  Manual frame edits are now reflected in commentsubs/.")
    except (OSError, RuntimeError) as exc:
        print(f"  [ERROR] Could not replace commentsubs/: {exc}")
        print("  The previous commentsubs folder was preserved where possible.")
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)

def find_video_files(base_dir: str) -> list[str]:
    """Finds supported video files in the script folder.
    Returns matching filenames in sorted order."""
    valid_exts = (".mkv", ".mp4", ".webm")
    try:
        files = [
            f for f in os.listdir(base_dir)
            if f.lower().endswith(valid_exts) and os.path.isfile(os.path.join(base_dir, f))
        ]
        files.sort()
        return files
    except Exception:
        return []

def probe_video_timing(video_path: str) -> tuple[float, str]:
    """Reads the source video's duration and frame rate.
    Returns the values needed to rebuild its original playback timeline."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries",
            "stream=codec_type,duration,avg_frame_rate,r_frame_rate:format=duration",
            "-of", "json", video_path
        ],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "ffprobe could not read the selected video.")

    data = json.loads(result.stdout or "{}")
    video_stream = next(
        (stream for stream in data.get("streams", []) if stream.get("codec_type") == "video"),
        None
    )
    if video_stream is None:
        raise RuntimeError("The selected file does not contain a video stream.")

    duration_value = video_stream.get("duration") or data.get("format", {}).get("duration")
    try:
        duration = float(duration_value)
    except (TypeError, ValueError):
        duration = 0.0
    if duration <= 0:
        raise RuntimeError("Could not determine the source video's duration.")

    fps_value = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "24/1"
    try:
        fps = Fraction(fps_value)
        if fps <= 0 or float(fps) > 240:
            raise ValueError
    except (ValueError, ZeroDivisionError):
        fps = Fraction(24, 1)

    return duration, f"{fps.numerator}/{fps.denominator}"


def _stamp_preview_label(frame_path: str, out_path: str, lines: list[str]) -> bool:
    """Draws the three preview info lines (white with black outline) on a copy."""
    img = cv2.imread(frame_path)
    if img is None:
        return False
    scale = max(0.45, img.shape[1] / 1280.0 * 0.6)
    thickness = max(1, int(round(scale * 1.6)))
    margin = max(6, int(12 * scale))
    line_height = int(34 * scale)
    y = margin + line_height
    origin = (margin, y)
    for text in lines:
        cv2.putText(img, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(img, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)
        y += line_height
        origin = (margin, y)
    return cv2.imwrite(out_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def _write_labeled_preview_frames(base_dir: str, frame_paths: list[str],
                                  frame_times: list[float], src_fps: float,
                                  source_duration: float) -> list[str]:
    """Creates labeled copies of every survivor frame for the preview overlay.

    Each copy is stamped in the upper-left with:
      1. survivor frame number / total survivor frames
      2. original video frame number / original video total frames
      3. the frame's source timestamp (HH:MM:SS.mmm)
    Copies live in a temporary subfolder that is deleted after encoding."""
    labeled_dir = os.path.join(base_dir, "efioex7_preview_labeled")
    if os.path.exists(labeled_dir):
        shutil.rmtree(labeled_dir)
    os.makedirs(labeled_dir, exist_ok=True)

    total = len(frame_paths)
    orig_total = max(1, int(round(source_duration * src_fps)))
    labeled_paths = [None] * total

    def stamp_one(index: int) -> str:
        frame_path = frame_paths[index]
        time_s = float(frame_times[index] or 0.0)
        orig_frame = min(orig_total, int(round(time_s * src_fps)) + 1)
        s = max(0.0, time_s)
        ms = int(round((s - int(s)) * 1000))
        timestamp = f"{int(s // 3600):02d}:{int((s % 3600) // 60):02d}:{int(s % 60):02d}.{ms:03d}"
        out_path = os.path.join(labeled_dir, os.path.basename(frame_path))
        if not _stamp_preview_label(
            frame_path, out_path,
            [f"{index + 1}/{total}", f"{orig_frame}/{orig_total}", timestamp],
        ):
            # Fall back to the unlabeled frame if the copy could not be drawn.
            shutil.copy(frame_path, out_path)
        return out_path

    label_progress = ProgressLine("Labeling preview frames", indent="  ")
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(stamp_one, i) for i in range(total)]
        for index, future in enumerate(futures, 1):
            labeled_paths[index - 1] = future.result()
            label_progress.update(index, total, detail="drawing overlays")
    label_progress.finish(f"{total:,} labeled frames written")
    return labeled_paths


def _find_preview_font() -> "str | None":
    """Locates a usable TrueType font for the ffmpeg dynamic overlay."""
    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _ff_escape_path(path: str) -> str:
    """Escapes a font path for use inside an ffmpeg filtergraph string."""
    return path.replace("\\", "/").replace(":", "\\:")


def _build_dynamic_label_assets(base_dir: str, frame_times: list[float],
                                src_fps: float, source_duration: float,
                                frame_width: int) -> "tuple[str, str, str] | None":
    """Writes the assets for the dynamic preview label overlay.

    Line 1 (survivor counter) is switched per survivor via sendcmd, so it
    pauses with the held frame. Lines 2 (original frame counter) and 3
    (source timestamp) are pure functions of the output frame index and
    advance continuously, matching what the source video would show there.
    Returns the graph, line2-template, and line3-template paths, or None if
    no usable font was found (caller falls back to stamped frame copies)."""
    font_path = _find_preview_font()
    if not font_path:
        return None

    frame_count = len(frame_times)
    total_frames = max(1, int(round(source_duration * src_fps)))
    fps_val = float(src_fps)

    # Line 1: one interval per survivor; default enter flag fires it once.
    parts = []
    for index, frame_time in enumerate(frame_times, 1):
        start = max(0.0, float(frame_time or 0.0))
        parts.append(f"{start:.6f} drawtext@l1 text {index}/{frame_count}")
    cmds_path = os.path.join(base_dir, "efioex7_labels_cmds.txt")
    with open(cmds_path, "w", encoding="utf-8") as file:
        file.write("; ".join(parts) + "\n")

    # Line 2: original video frame counter (output rate == source rate).
    lt2_path = os.path.join(base_dir, "efioex7_labels_lt2.txt")
    with open(lt2_path, "w", encoding="utf-8") as file:
        file.write(f"%{{eif:n+1:d}}/{total_frames}")

    # Line 3: source timestamp HH:MM:SS.mmm derived from the frame index.
    # eif only supports bare d/u/x/X formats, so every digit position is
    # rendered by its own expression (zero padding done by digit splitting).
    hours = f"trunc(n/{fps_val * 3600:.9f})"
    minutes = f"trunc(mod(n,{fps_val * 3600:.9f})/{fps_val * 60:.9f})"
    seconds = f"trunc(mod(n,{fps_val * 60:.9f})/{fps_val:.9f})"
    millis = f"trunc(mod(n,{fps_val:.9f})*1000/{fps_val:.9f}+0.5)"
    lt3_text = (
        f"%{{eif:trunc({hours}/10):d}}%{{eif:mod({hours},10):d}}:"
        f"%{{eif:trunc({minutes}/10):d}}%{{eif:mod({minutes},10):d}}:"
        f"%{{eif:trunc({seconds}/10):d}}%{{eif:mod({seconds},10):d}}."
        f"%{{eif:trunc({millis}/100):d}}%{{eif:mod(trunc({millis}/10),10):d}}"
        f"%{{eif:mod({millis},10):d}}"
    )
    lt3_path = os.path.join(base_dir, "efioex7_labels_lt3.txt")
    with open(lt3_path, "w", encoding="utf-8") as file:
        file.write(lt3_text)

    # Label geometry mirrors the stamped-copy look (scale with resolution).
    scale = max(0.45, frame_width / 1280.0 * 0.6)
    fontsize = max(8, round(30 * scale))
    borderw = max(1, round(fontsize / 11))
    line_height = round(34 * scale)
    margin = max(6, round(12 * scale))
    y_first = margin + line_height - fontsize
    font_escaped = _ff_escape_path(font_path)
    common = (
        f"fontfile={font_escaped}:fontsize={fontsize}"
        ":fontcolor=white:borderw=" + str(borderw) + ":bordercolor=black"
    )

    graph_path = os.path.join(base_dir, "efioex7_labels_graph.txt")
    graph_text = (
        "[0:v]fps={fps}[fr];\n"
        "[fr]sendcmd=f=efioex7_labels_cmds.txt,"
        "drawtext@l1={common}:x={x}:y={y1}:text='1/{n}',"
        "drawtext={common}:x={x}:y={y2}:textfile=efioex7_labels_lt2.txt,"
        "drawtext={common}:x={x}:y={y3}:textfile=efioex7_labels_lt3.txt[vout]\n"
    ).format(
        fps=src_fps, x=margin, y1=y_first,
        y2=y_first + line_height, y3=y_first + 2 * line_height,
        n=frame_count, common=common,
    )
    with open(graph_path, "w", encoding="utf-8") as file:
        file.write(graph_text)
    return graph_path, lt2_path, lt3_path


def reconstruct_video(base_dir: str, video_file: str) -> None:
    """Rebuilds a playable video from processed frames and precise timestamps.
    Reuses the source video's frame rate, duration, and audio track."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        print("  [ERROR] FFmpeg and FFprobe must both be available in PATH.")
        return

    video_path = video_file if os.path.isabs(video_file) else os.path.join(base_dir, video_file)
    video_path = os.path.abspath(video_path)
    frames_dir = os.path.join(base_dir, "frames")
    timestamp_path = os.path.join(base_dir, "frame_timestamps.json")

    if not os.path.isfile(video_path):
        print(f"  [ERROR] Source video not found: {sanitize_path(video_path)}")
        return
    if not os.path.isdir(frames_dir):
        print("  [ERROR] frames/ was not found. Run extraction first.")
        return
    if not os.path.isfile(timestamp_path):
        print("  [ERROR] frame_timestamps.json was not found.")
        print("  Run extraction with this version first to save precise frame timing.")
        return

    try:
        survivors, timestamp_data = _read_frame_timeline(base_dir)
        frame_paths = [
            os.path.join(frames_dir, f"frame_{item['final_number']}.jpg")
            for item in survivors
        ]
        frame_times = [float(item["time_s"]) for item in survivors]
        saved_source = timestamp_data.get("source_video") if isinstance(timestamp_data, dict) else None

        if saved_source and os.path.normcase(os.path.basename(saved_source)) != os.path.normcase(os.path.basename(video_path)):
            print(f"  [WARN] These frames were extracted from: {saved_source}")
            print(f"  Selected source video: {os.path.basename(video_path)}")
            with temporary_process_priority("normal"):
                confirm = input("  Use this source anyway? (y/n): ").strip().lower()
            if confirm != "y":
                print("  Reconstruction cancelled. Returning to the main menu.")
                return

        source_duration, output_fps = probe_video_timing(video_path)
        last_time = frame_times[-1]
        if source_duration <= last_time:
            intervals = [b - a for a, b in zip(frame_times, frame_times[1:]) if b > a]
            fallback_interval = sorted(intervals)[len(intervals) // 2] if intervals else 1.0 / float(Fraction(output_fps))
            source_duration = last_time + fallback_interval

        output_stem = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(base_dir, f"{output_stem}_efioex7_preview.mp4")
        if os.path.exists(output_path):
            overwrite = input(f"  {os.path.basename(output_path)} already exists. Overwrite? (y/n): ").strip().lower()
            if overwrite != "y":
                print("  Reconstruction cancelled.")
                return

        # Preview labels: line 1 (survivor counter) pauses with the held frame,
        # while lines 2-3 (original frame counter, source timestamp) advance
        # continuously. Done in ffmpeg directly when a font is available;
        # otherwise falls back to stamped copies of each survivor frame.
        src_fps = float(Fraction(output_fps))
        first_image = cv2.imread(frame_paths[0])
        if first_image is None:
            raise RuntimeError("Could not read the first generated frame.")
        label_assets = _build_dynamic_label_assets(
            base_dir, frame_times, src_fps, source_duration, first_image.shape[1]
        )
        if label_assets is None:
            print("  [WARN] No suitable font found; stamping labels onto frame copies.")
            frame_paths = _write_labeled_preview_frames(
                base_dir, frame_paths, frame_times, src_fps, source_duration
            )
        manifest_path = os.path.join(base_dir, "efioex7_reconstruction.ffconcat")
        black_path = os.path.join(base_dir, "efioex7_reconstruction_black.jpg")
        use_option = _concat_supports_option_directive(ffmpeg, base_dir)
        if not use_option:
            print("  [WARN] This FFmpeg build rejects the concat 'option' directive; "
                  "writing a plain manifest (frame timing falls back to the 'duration' values).")

        def write_preview_manifest(target_paths: list[str], suffix: str = "") -> str:
            """Writes an ffconcat manifest that references the given frame files.
            The stamped-label plan calls this again for its own copy set."""
            manifest_target = os.path.join(base_dir, f"efioex7_reconstruction{suffix}.ffconcat")
            lines = ["ffconcat version 1.0"]
            if frame_times[0] > 0.000001:
                if not os.path.isfile(black_path):
                    filler = cv2.imread(target_paths[0])
                    if filler is None:
                        raise RuntimeError("Could not read the first generated frame.")
                    if not cv2.imwrite(black_path, np.zeros_like(filler)):
                        raise RuntimeError("Could not create the opening timeline filler frame.")
                lines.append("file 'efioex7_reconstruction_black.jpg'")
                if use_option:
                    lines.append("option framerate 1000000")
                lines.append(f"duration {frame_times[0]:.9f}")

            progress = ProgressLine("Preview timing map", indent="  ")
            for index, (frame_path, frame_time) in enumerate(zip(target_paths, frame_times)):
                if index + 1 < len(frame_times):
                    frame_duration = frame_times[index + 1] - frame_time
                else:
                    frame_duration = source_duration - frame_time
                frame_duration = max(0.000001, frame_duration)
                frame_name = os.path.relpath(frame_path, base_dir).replace("\\", "/")
                lines.append(f"file '{frame_name}'")
                if use_option:
                    lines.append("option framerate 1000000")
                lines.append(f"duration {frame_duration:.9f}")
                progress.update(index + 1, len(target_paths), detail="preparing frame timestamps")

            last_frame_name = os.path.relpath(target_paths[-1], base_dir).replace("\\", "/")
            lines.append(f"file '{last_frame_name}'")
            if use_option:
                lines.append("option framerate 1000000")
            with open(manifest_target, "w", encoding="utf-8", newline="\n") as file:
                file.write("\n".join(lines) + "\n")
            progress.finish(f"{len(target_paths):,} frame timings prepared")
            return manifest_target

        manifest_path = write_preview_manifest(frame_paths)

        print("\n  Reconstructing video from processed frames...")
        print(f"  Frames: {len(frame_paths):,} | Source duration: {source_duration:.3f}s | Output FPS: {output_fps}")
        encoder_setting = CONFIG.get("PREVIEW_ENCODER", "auto").lower()
        ffmpeg_encoders = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True
        )
        nvenc_available = "h264_nvenc" in (ffmpeg_encoders.stdout or "")
        nvidia_present = detect_gpu_capabilities().get("has_nvidia", False)
        try_nvenc = encoder_setting in ("auto", "nvenc") and nvenc_available and nvidia_present
        if encoder_setting == "nvenc" and not (nvenc_available and nvidia_present):
            print("  [WARN] NVENC or NVIDIA hardware is unavailable; using libx264.")
        elif try_nvenc:
            print("  Preview encoder: NVIDIA NVENC (hardware)")
        else:
            print("  Preview encoder: libx264 (CPU)")

        encoder_attempts = (["h264_nvenc", "libx264"] if try_nvenc else ["libx264"])
        # Overlay plans, tried in order. "drawtext" is the dynamic overlay; if
        # every attempt with it fails (drawtext/fontconfig init can hard-crash
        # some FFmpeg builds before printing any error), "stamped" bakes the
        # labels into frame copies with OpenCV — no FFmpeg filters involved —
        # and "plain" renders without labels at all.
        stamped_paths: "list[str] | None" = None
        stamped_manifest: "str | None" = None
        label_plans: list[tuple[str, "str | None", "str | None"]] = []
        if label_assets:
            with open(label_assets[0], "r", encoding="utf-8") as file:
                label_plans.append(("drawtext", file.read(), manifest_path))
            label_plans.append(("stamped", None, None))
        label_plans.append(("plain", None, manifest_path))
        result = None
        success = False
        for plan_name, graph_text, plan_manifest in label_plans:
            if plan_name == "stamped":
                print("  [WARN] Retrying with labels stamped onto frame copies (no drawtext involved).")
                if stamped_paths is None:
                    stamped_paths = _write_labeled_preview_frames(
                        base_dir, frame_paths, frame_times, src_fps, source_duration
                    )
                    stamped_manifest = write_preview_manifest(stamped_paths, "_stamped")
                plan_manifest = stamped_manifest
                graph_text = None
            elif plan_name == "plain" and label_assets:
                print("  [WARN] Retrying without the overlay labels (frames and audio stay synchronized).")
            for encoder_name in encoder_attempts:
                for audio_name in ("copy", "aac"):
                    if os.path.exists(output_path):
                        os.remove(output_path)
                    command = [
                        ffmpeg, "-hide_banner", "-y",
                        "-f", "concat", "-safe", "0", "-i", plan_manifest,
                        "-i", video_path,
                    ]
                    if graph_text:
                        # Inline graph text: -filter_complex_script is deprecated
                        # on newer FFmpeg builds and is avoided entirely here.
                        command.extend(["-filter_complex", graph_text])
                    command.extend([
                        "-map", "[vout]" if graph_text else "0:v:0",
                        "-map", "1:a?", "-map_metadata", "1",
                        "-r", output_fps, "-t", f"{source_duration:.9f}",
                    ])
                    if encoder_name == "h264_nvenc":
                        command.extend(["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19", "-b:v", "0"])
                    else:
                        command.extend(["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"])
                    command.extend([
                        "-pix_fmt", "yuv420p", "-video_track_timescale", "90000",
                        "-c:a", audio_name,
                    ])
                    if audio_name == "aac":
                        command.extend(["-b:a", "192k"])
                    command.extend(["-movflags", "+faststart", output_path])

                    label = f"Preview rendering ({encoder_name}, audio {audio_name}, labels {plan_name})"
                    if encoder_name == "h264_nvenc":
                        with temporary_process_priority("above_normal"):
                            result = run_ffmpeg_with_progress(command, source_duration, label, cwd=base_dir)
                    else:
                        result = run_ffmpeg_with_progress(command, source_duration, label, cwd=base_dir)

                    success = (
                        result.returncode == 0
                        and os.path.isfile(output_path)
                        and os.path.getsize(output_path) > 0
                    )
                    if success:
                        break
                    if os.path.exists(output_path):
                        os.remove(output_path)
                    print_ffmpeg_error_tail(result, label)
                    if encoder_name == "h264_nvenc" and audio_name == "copy":
                        print("  [WARN] NVENC attempt failed; retrying with AAC audio before CPU fallback.")
                    elif audio_name == "copy":
                        print("  [WARN] Audio stream copy failed; retrying with AAC.")
                    elif encoder_name == "h264_nvenc":
                        print("  [WARN] NVENC failed; falling back to software libx264.")
                if success:
                    break
            if success:
                break

        if success:
            print("\n  [SUCCESS] Reconstructed video created:")
            print(f"  {sanitize_path(output_path)}")
            print("  This preview does not modify or participate in the extraction folders.")
            print("  Processed frames and original audio are synchronized on the source timeline.")
        else:
            print("  [ERROR] FFmpeg could not finish the reconstructed video.")
            if os.path.exists(output_path):
                os.remove(output_path)

    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, RuntimeError) as exc:
        print(f"  [ERROR] Reconstruction failed: {exc}")
        print("  Returning to the main menu.")
    finally:
        for temporary_path in (
            os.path.join(base_dir, "efioex7_reconstruction.ffconcat"),
            os.path.join(base_dir, "efioex7_reconstruction_stamped.ffconcat"),
            os.path.join(base_dir, "efioex7_labels_graph.txt"),
            os.path.join(base_dir, "efioex7_labels_cmds.txt"),
            os.path.join(base_dir, "efioex7_labels_lt2.txt"),
            os.path.join(base_dir, "efioex7_labels_lt3.txt"),
            os.path.join(base_dir, "efioex7_preview_labeled"),
            os.path.join(base_dir, "efioex7_reconstruction_black.jpg")
        ):
            if os.path.exists(temporary_path):
                try:
                    if os.path.isdir(temporary_path):
                        shutil.rmtree(temporary_path)
                    else:
                        os.remove(temporary_path)
                except OSError:
                    pass


def select_video_file(base_dir: str) -> str | None:
    """Lets the user choose a video from the script folder.
    Supports manual paths and cancellation when needed."""
    video_files = find_video_files(base_dir)

    if not video_files:
        print("\n  [WARN] No .mkv video files found in this folder!")
        print("  Place your anime .mkv episode in this folder or type the path below.")
        manual = input("  Video path (or Enter to cancel): ").strip()
        if manual and os.path.exists(os.path.join(base_dir, manual)):
            return manual
        elif manual and os.path.exists(manual):
            return manual
        return None

    if len(video_files) == 1:
        print(f"\n  [INFO] Auto-selected single video file: {video_files[0]}")
        return video_files[0]

    print("\n  ── Available Video Files in Folder ──────────────────")
    for idx, fname in enumerate(video_files, 1):
        print(f"    [{idx}] {fname}")
    print("    [M] Enter manual filename")
    print("    [0] Cancel / Back to menu\n")

    while True:
        choice = input(f"  Select video (1-{len(video_files)}): ").strip().lower()
        if choice in ("0", "cancel", "c"):
            return None
        elif choice == "m":
            manual = input("  Enter filename (or Enter to cancel): ").strip()
            if manual:
                return manual
            return None
        try:
            val = int(choice)
            if 1 <= val <= len(video_files):
                return video_files[val - 1]
        except ValueError:
            pass
        print(f"  Invalid selection. Please enter 1 to {len(video_files)}.")

def _open_video_decoder(video_path: str, use_gpu: bool):
    """Opens the source with PyAV CUDA hardware decoding when supported.
    Verifies the first decoded frame before accepting NVDEC; otherwise uses CPU."""
    if not use_gpu:
        note_device("Stage 1 decode", "CPU", gpu_off_reason(use_gpu))
    if use_gpu:
        container = None
        try:
            version_parts = tuple(int(x) for x in re.findall(r"\d+", getattr(av, "__version__", "0"))[:2])
            if version_parts < (17, 0):
                raise RuntimeError(
                    f"PyAV {getattr(av, '__version__', 'unknown')} is too old for safe CUDA decoding; "
                    "update with: py -m pip install --upgrade av"
                )

            from av.codec.hwaccel import HWAccel, hwdevices_available
            available_devices = {str(item).lower() for item in hwdevices_available()}
            if "cuda" not in available_devices:
                raise RuntimeError(
                    "the FFmpeg library bundled with PyAV was not built with CUDA hardware-device support"
                )

            hwaccel = HWAccel(device_type="cuda", allow_software_fallback=False)
            container = av.open(video_path, hwaccel=hwaccel)
            stream = container.streams.video[0]
            blocked_reason = nvdec_unsupported_reason(stream)
            if blocked_reason:
                raise RuntimeError(blocked_reason)
            if not bool(getattr(stream.codec_context, "is_hwaccel", False)):
                raise RuntimeError("PyAV opened the stream, but the codec context is not hardware-accelerated")

            decoded = iter(container.decode(video=0))
            first_frame = next(decoded)
            note_device("Stage 1 decode", "GPU")
            return container, stream, chain((first_frame,), decoded), "GPU NVDEC (PyAV CUDA)"
        except StopIteration:
            if container is not None:
                container.close()
            raise RuntimeError("The source video contains no decodable video frames.")
        except Exception as exc:
            if container is not None:
                try:
                    container.close()
                except Exception:
                    pass
            print(f"\n[WARN] NVDEC could not be activated ({exc}). Using CPU decoder for this video.")
            note_device("Stage 1 decode", "CPU", str(exc))

    container = av.open(video_path)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    stream.thread_count = os.cpu_count() or 4
    return container, stream, iter(container.decode(video=0)), "CPU (Multithreaded)"


def _prepare_acceleration_globals() -> tuple[bool, bool, dict]:
    """Decides GPU usage for the current process from the config and hardware.
    Sets the OpenCL globals and returns the decoder choice and gpu info.
    Chunk workers call this too, so each process reaches the same decision."""
    global OPENCL_GPU_ACTIVE, _OPENCL_GPU_WARNED
    OPENCL_GPU_ACTIVE = False
    _OPENCL_GPU_WARNED = False
    gpu_info = detect_gpu_capabilities()
    accel_mode = CONFIG.get("ACCELERATION", "auto").lower()
    use_gpu = accel_mode in ("auto", "cuda", "gpu") and (
        gpu_info["has_nvidia"] or gpu_info["opencl_is_nvidia"]
    )
    opencl_active = bool(
        use_gpu
        and CONFIG.get("OPENCL_PREPROCESSING", True)
        and gpu_info.get("opencl_is_nvidia", False)
        and gpu_info.get("opencl_ready", False)
    )
    return use_gpu, opencl_active, gpu_info


def _write_stage1_status(
    status_path: str | None,
    processed: int,
    survivors: int,
    fps: float,
    done: bool = False,
    error: str = "",
) -> None:
    """Writes a worker's live counters for the parent's combined progress line.
    The write is atomic, so the parent never reads a half-finished file."""
    if not status_path:
        return
    payload = {
        "processed": int(processed),
        "survivors": int(survivors),
        "fps": round(float(fps), 2),
        "done": bool(done),
    }
    if error:
        payload["error"] = error
    tmp_path = status_path + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as file:
            json.dump(payload, file)
        os.replace(tmp_path, status_path)
    except OSError:
        pass


def _stage1_stream_loop(
    video_path: str,
    out_dir: str,
    use_gpu: bool,
    start_s: float = 0.0,
    end_s: float | None = None,
    status_path: str | None = None,
    ram_share: float = 1.0,
) -> dict:
    """Runs the Stage 1 streaming pass over one time range of the video.
    Saves survivors as chunk-local frame_N.jpg files in out_dir and returns
    their metadata. The single-pass run and every chunk worker use this same
    function, so both paths share one implementation of the filtering rules."""
    os.makedirs(out_dir, exist_ok=True)

    # Auto resolution frames can be any size; assume 1920x1080 for the RAM
    # estimate so the queue stays safe for the largest common case.
    est_w = int(CONFIG["OUTPUT_WIDTH"]) if int(CONFIG["OUTPUT_WIDTH"] or 0) > 0 else 1920
    frame_size_mb = (est_w * int(est_w * 9 / 16) * 3) / (1024 * 1024)
    max_queue_frames = max(20, int((CONFIG["MAX_RAM_BUFFER_MB"] * 0.70 * ram_share) / max(0.5, frame_size_mb)))

    async_writer = AsyncFrameWriter(max_buffer_frames=max_queue_frames, quality=ffmpeg_quality_to_jpeg(CONFIG["QUALITY_CLEAN"]))
    pan_buffer = PanBuffer(min_seconds=CONFIG["PAN_MIN_SECONDS"])
    fade_buffer = FadeBuffer(max_frames=CONFIG["FADE_MAX_FRAMES"])
    survivors = []

    prev_small = None
    last_kept_small = None
    processed = 0
    t0 = time.perf_counter()
    last_status_time = 0.0
    chop_progress = ProgressLine("Chopping", interval=0.5, indent="    ")

    def submit_survivor(item: dict) -> None:
        """Saves one selected frame under a chunk-local number.
        The parent renumbers the merged results by timestamp."""
        local_idx = len(survivors) + 1
        out_path = os.path.join(out_dir, f"frame_{local_idx}.jpg")
        async_writer.submit(out_path, item["bgr"])
        survivors.append({
            "file": f"frame_{local_idx}.jpg",
            "time_s": item["time_s"],
            "orig_idx": item["orig_idx"],
        })
        item["bgr"] = None
        item["small"] = None

    container, stream, decoded_frames, decoder_info = _open_video_decoder(video_path, use_gpu)
    nvdec_active = decoder_info.startswith("GPU NVDEC")

    if start_s > 0:
        # Backward seeking lands on a keyframe at or before the chunk start.
        try:
            time_base = float(stream.time_base)
            container.seek(int(round(start_s / time_base)), stream=stream, backward=True)
        except Exception as exc:
            print(f"[WARN] Chunk seek to {start_s:.3f}s failed ({exc}); decoding from the start instead.")

    with container:
        print(f"    Active Decoder: {decoder_info}\n")

        while True:
            try:
                if nvdec_active:
                    with temporary_process_priority("above_normal"):
                        frame = next(decoded_frames)
                else:
                    frame = next(decoded_frames)
            except StopIteration:
                break
            processed += 1
            time_s = frame.time or 0.0

            # Chunked runs skip frames left over from seeking backward into the previous chunk.
            # The single pass keeps every decoded frame, like the original streaming loop.
            if start_s > 0 and time_s < start_s:
                del frame
                continue
            if end_s is not None and time_s >= end_s:
                break

            now = time.perf_counter()
            if now - last_status_time >= 0.5:
                last_status_time = now
                elapsed = now - t0
                fps = processed / elapsed if elapsed > 0 else 0
                chop_progress.update(
                    processed,
                    detail=(
                        f"Survivors: {len(survivors):,} | "
                        f"Queue: {async_writer.queue.qsize()}/{max_queue_frames} | {fps:.0f} fps"
                    ),
                )
                _write_stage1_status(status_path, processed, len(survivors), fps)

            bgr = frame.to_ndarray(format="bgr24")
            h, w = bgr.shape[:2]

            # OUTPUT_WIDTH 0 = auto: keep the source frame exactly as decoded.
            cfg_w = int(CONFIG.get("OUTPUT_WIDTH") or 0)
            if cfg_w <= 0:
                out_w, out_h = w, h
            else:
                out_w = int(cfg_w) + int(cfg_w) % 2
                out_h = int(round(h * out_w / w / 2)) * 2
            bgr, small = preprocess_stage1_frame(bgr, out_w, out_h)

            if is_truly_black(small):
                del bgr, small, frame
                continue

            frame_data = {
                "orig_idx": processed,
                "bgr": bgr,
                "small": small,
                "time_s": time_s,
            }

            if last_kept_small is None:
                submit_survivor(frame_data)
                last_kept_small = small
                prev_small = small
                del bgr, frame
                continue

            max_cell, overall_diff = analyze_grid_difference(prev_small, small)

            if max_cell < CONFIG["STILL_DIFF_THRESHOLD"]:
                prev_small = small
                del bgr, frame
                continue

            is_micro_anim = (
                max_cell >= float(CONFIG["MICRO_ANIM_CELL_DIFF"])
                and overall_diff < float(CONFIG["MICRO_ANIM_OVERALL_DIFF"])
            )

            is_fade = False
            if not is_micro_anim:
                is_fade = is_fading_transition(prev_small, small)

            if is_fade:
                fade_buffer.add(frame_data)
                prev_small = small
                del bgr, frame
                continue
            else:
                if not fade_buffer.is_empty():
                    for ff in fade_buffer.flush():
                        submit_survivor(ff)

            transform, inlier_ratio = estimate_pan_transform(prev_small, small)
            is_pan = False

            if not is_micro_anim and transform is not None and inlier_ratio >= 0.65:
                residual = compute_pan_residual(prev_small, small, transform)
                if residual <= 1.5:
                    is_pan = True

            if is_pan:
                pan_buffer.add(frame_data)
            else:
                if not pan_buffer.is_empty():
                    for pf in pan_buffer.flush():
                        submit_survivor(pf)
                submit_survivor(frame_data)
                last_kept_small = small

            prev_small = small

            del bgr, frame

            if processed % 1000 == 0:
                gc.collect()

        chop_progress.finish(f"{processed:,} frames decoded | {len(survivors):,} survivors")

        if not fade_buffer.is_empty():
            for ff in fade_buffer.flush():
                submit_survivor(ff)

        if not pan_buffer.is_empty():
            for pf in pan_buffer.flush():
                submit_survivor(pf)

    print("    • Flushing buffered frames to disk...")
    writer_progress = ProgressLine("Writing frames", indent="    ")
    async_writer.wait_completion(writer_progress)

    elapsed = time.perf_counter() - t0
    fps = processed / elapsed if elapsed > 0 else 0
    _write_stage1_status(status_path, processed, len(survivors), fps, done=True)

    return {
        "processed": processed,
        "survivors": survivors,
        "decoder": decoder_info,
        "decode_gpu": bool(nvdec_active),
        "opencl": bool(OPENCL_GPU_ACTIVE),
        "device_report": dict(DEVICE_REPORT),
        "out_dir": out_dir,
    }


def _stage1_keyframe_split_times(video_path: str, workers: int) -> list[float]:
    """Picks keyframe-aligned split points for chunked decoding.
    Scans packet headers only (no decoding), then returns at most workers-1
    increasing timestamps nearest the even splits. Empty means chunking is not
    possible and the caller should use a single streaming pass."""
    split_count = max(0, workers - 1)
    if split_count == 0:
        return []

    keyframe_times: list[float] = []
    duration = None
    try:
        container = av.open(video_path)
        try:
            stream = container.streams.video[0]
            if container.duration:
                duration = float(container.duration / av.time_base)
            for packet in container.demux(stream):
                if packet.is_keyframe and packet.pts is not None:
                    time_base = packet.time_base or stream.time_base
                    stamp = float(packet.pts * time_base)
                    if stamp > 0:
                        keyframe_times.append(stamp)
        finally:
            container.close()
    except Exception as exc:
        print(f"    • Keyframe scan failed ({exc}); falling back to a single streaming pass.")
        return []

    if not keyframe_times:
        return []

    keyframe_times.sort()
    picks: list[float] = []
    for index in range(1, split_count + 1):
        target = duration * index / workers if duration else 0.0
        nearest = min(keyframe_times, key=lambda stamp: abs(stamp - target))
        if picks and nearest <= picks[-1]:
            continue
        picks.append(nearest)
    return picks


def _stage1_seam_small(path: str):
    """Rebuilds the small analysis image of a saved frame for the seam check.
    Saved frames are already resized, so this mirrors the worker's analysis size."""
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    height, width = image.shape[:2]
    return cv2.resize(image, (480, int(height * 480 / width)), interpolation=cv2.INTER_AREA)


def _stage1_seam_dedup(ordered: list[dict]) -> list[dict]:
    """Drops a chunk's first survivor when it repeats the previous kept frame.
    Keyframe-aligned splits usually land on scene changes, so this rarely
    removes more than one frame per boundary. Every worker keeps its first
    frame unconditionally, and this removes the duplicate that can create."""
    kept = []
    seen_chunks = set()
    dropped = 0
    for item in ordered:
        if kept and item["chunk"] not in seen_chunks:
            prev_small = _stage1_seam_small(kept[-1]["file"])
            curr_small = _stage1_seam_small(item["file"])
            if prev_small is not None and curr_small is not None:
                max_cell, _ = analyze_grid_difference(prev_small, curr_small)
                if max_cell < CONFIG["STILL_DIFF_THRESHOLD"]:
                    dropped += 1
                    continue
        kept.append(item)
        seen_chunks.add(item["chunk"])
    if dropped:
        print(f"    • Seam check dropped {dropped} near-duplicate frame(s) at chunk boundaries.")
    return kept


def _stage1_chunked(
    base_dir: str,
    video_path: str,
    frames_dir: str,
    use_gpu: bool,
    split_times: list[float],
) -> tuple | None:
    """Runs Stage 1 in parallel worker processes over keyframe-aligned ranges.
    Each worker saves its own survivors; the parent then merges everything by
    source timestamp, renumbers from 1, and hands the result to later stages.
    Returns (survivors, timestamps, processed) or None when a worker failed."""
    ranges = list(zip([0.0] + split_times, split_times + [None]))
    worker_count = len(ranges)

    chunk_root = os.path.join(base_dir, ".stage1_chunks")
    if os.path.exists(chunk_root):
        shutil.rmtree(chunk_root)
    os.makedirs(chunk_root)

    split_text = ", ".join(format_timestamp(stamp) for stamp in split_times)
    print(f"    • Splitting decode work into {worker_count} chunk(s) at: {split_text}")
    print(f"    • RAM buffer is shared: {CONFIG['MAX_RAM_BUFFER_MB']} MB across {worker_count} workers")

    jobs = []
    for index, (start_s, end_s) in enumerate(ranges):
        chunk_dir = os.path.join(chunk_root, f"chunk_{index + 1}")
        os.makedirs(chunk_dir)
        job = {
            "index": index,
            "video_path": os.path.abspath(video_path),
            "start_s": start_s,
            "end_s": end_s,
            "out_dir": chunk_dir,
            "meta_path": os.path.join(chunk_dir, "meta.json"),
            "status_path": os.path.join(chunk_dir, "status.json"),
            "ram_share": 1.0 / worker_count,
            "cfg": dict(CONFIG),
        }
        job_path = os.path.join(chunk_dir, "job.json")
        with open(job_path, "w", encoding="utf-8") as file:
            json.dump(job, file, indent=2)
        jobs.append((job, job_path))

    script_path = os.path.abspath(__file__)
    processes = []
    log_handles = []
    for job, job_path in jobs:
        log_handle = open(os.path.join(job["out_dir"], "run.log"), "w", encoding="utf-8", errors="replace")
        log_handles.append(log_handle)
        processes.append(subprocess.Popen(
            [sys.executable, script_path, "--stage1-worker", job_path],
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            creationflags=current_subprocess_priority_flags(),
        ))

    stop_polling = threading.Event()

    def poll_statuses() -> None:
        """Shows one combined progress line fed by every worker's status file."""
        progress = ProgressLine("Chopping", interval=0.5, indent="    ")
        while not stop_polling.is_set():
            parts = []
            total_processed = 0
            total_survivors = 0
            for job, _ in jobs:
                try:
                    with open(job["status_path"], "r", encoding="utf-8") as file:
                        status = json.load(file)
                except (OSError, json.JSONDecodeError):
                    continue
                worker_processed = int(status.get("processed", 0))
                total_processed += worker_processed
                total_survivors += int(status.get("survivors", 0))
                fps = float(status.get("fps", 0.0))
                done_mark = status.get("done")
                if done_mark:
                    # Finished workers collapse to save line width; their count
                    # is already inside the totals on the left.
                    parts.append(f"c{job['index'] + 1} done")
                else:
                    parts.append(f"c{job['index'] + 1} {worker_processed:,}@{fps:.0f}")
            progress.update(
                total_processed,
                detail=f"kept {total_survivors:,} | " + " | ".join(parts),
            )
            stop_polling.wait(0.5)
        progress.finish()

    poller = threading.Thread(target=poll_statuses, daemon=True)
    poller.start()

    try:
        try:
            for process in processes:
                process.wait()
        except KeyboardInterrupt:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
            raise
    finally:
        stop_polling.set()
        poller.join(timeout=2.0)
        for handle in log_handles:
            handle.close()

    failed = False
    for index, process in enumerate(processes):
        if process.returncode != 0:
            failed = True
            log_path = os.path.join(jobs[index][0]["out_dir"], "run.log")
            print(f"\n[ERROR] Stage 1 worker {index + 1} exited with code {process.returncode}.")
            try:
                with open(log_path, "r", encoding="utf-8", errors="replace") as file:
                    tail = [line.rstrip() for line in file if line.strip()][-8:]
                for line in tail:
                    print(f"    c{index + 1} | {line}")
            except OSError:
                pass
            print(f"    Worker log: {sanitize_path(log_path)}")

    metas = []
    if not failed:
        for job, _ in jobs:
            try:
                with open(job["meta_path"], "r", encoding="utf-8") as file:
                    metas.append(json.load(file))
            except (OSError, json.JSONDecodeError) as exc:
                failed = True
                print(f"\n[ERROR] Stage 1 worker {job['index'] + 1} produced no result file: {exc}")

    if failed:
        print("[ERROR] Chunked extraction failed. Chunk folders were kept in .stage1_chunks/ for inspection.")
        return None

    # Merge: order every survivor by its source timestamp, then renumber from 1.
    merged = []
    for meta in metas:
        for item in meta["survivors"]:
            merged.append({
                "chunk": meta["chunk"],
                "file": os.path.join(meta["out_dir"], item["file"]),
                "time_s": float(item["time_s"]),
            })
    merged.sort(key=lambda item: (item["time_s"], item["chunk"]))
    kept = _stage1_seam_dedup(merged)

    survivors = []
    timestamps = {}
    for final_number, item in enumerate(kept, 1):
        destination = os.path.join(frames_dir, f"frame_{final_number}.jpg")
        shutil.move(item["file"], destination)
        survivors.append({"final_number": final_number, "time_s": item["time_s"]})
        timestamps[str(final_number)] = format_timestamp(item["time_s"] or 0.0)

    processed_total = sum(int(meta["processed"]) for meta in metas)
    decoder_counts = {}
    for meta in metas:
        decoder_counts[meta["decoder"]] = decoder_counts.get(meta["decoder"], 0) + 1
    decoder_text = ", ".join(f"{count}x {name}" for name, count in decoder_counts.items())
    print(f"    Active Decoders: {decoder_text}")

    # The workers report their own devices; copy the truth into this process's summary.
    sample_report = metas[0].get("device_report", {})
    gpu_workers = sum(1 for meta in metas if meta.get("decode_gpu"))
    if gpu_workers:
        note_device("Stage 1 decode", "GPU", f"{gpu_workers}/{len(metas)} chunk workers used NVDEC")
    else:
        device, reason = sample_report.get("Stage 1 decode", ("CPU", ""))
        note_device("Stage 1 decode", device, reason)
    opencl_workers = sum(1 for meta in metas if meta.get("opencl"))
    if opencl_workers:
        note_device(OPENCL_LABEL, "GPU", f"OpenCL active in {opencl_workers}/{len(metas)} chunk workers")
    else:
        device, reason = sample_report.get(OPENCL_LABEL, ("CPU", "OpenCL was not active in the chunk workers"))
        note_device(OPENCL_LABEL, device, reason)

    shutil.rmtree(chunk_root, ignore_errors=True)
    print(f"[INFO] Stage 1 chunks merged: {processed_total:,} frames decoded -> {len(survivors):,} survivors.")
    return survivors, timestamps, processed_total


def _stage1_worker_main(job_path: str) -> int:
    """Entry point for one Stage 1 chunk worker process.
    Called as: python efioex7.py --stage1-worker <job.json>"""
    job = None
    try:
        with open(job_path, "r", encoding="utf-8") as file:
            job = json.load(file)
    except Exception as exc:
        print(f"[ERROR] Worker could not read its job file {job_path}: {exc}")
        return 2

    status_path = job.get("status_path")
    try:
        global CONFIG
        CONFIG.update(job["cfg"])

        use_gpu, opencl_active, _ = _prepare_acceleration_globals()
        global OPENCL_GPU_ACTIVE
        OPENCL_GPU_ACTIVE = opencl_active

        meta = _stage1_stream_loop(
            job["video_path"],
            job["out_dir"],
            use_gpu,
            start_s=float(job["start_s"]),
            end_s=None if job["end_s"] is None else float(job["end_s"]),
            status_path=status_path,
            ram_share=float(job["ram_share"]),
        )
        meta["chunk"] = int(job["index"])
        tmp_path = job["meta_path"] + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as file:
            json.dump(meta, file)
        os.replace(tmp_path, job["meta_path"])
        print(f"[INFO] Worker {job['index'] + 1} finished: {meta['processed']:,} frames decoded, "
              f"{len(meta['survivors']):,} survivors.")
        return 0
    except KeyboardInterrupt:
        _write_stage1_status(status_path, 0, 0, 0.0, done=True, error="interrupted")
        return 130
    except Exception as exc:
        print(f"[ERROR] Stage 1 worker {job.get('index', 0) + 1} failed: {exc}")
        traceback.print_exc()
        _write_stage1_status(status_path, 0, 0, 0.0, done=True, error=str(exc))
        return 1


def run_extraction(base_dir: str, video_file: str) -> None:
    """Runs the frame extraction and post-processing stages.
    Coordinates decoding, filtering, censorship, timestamps, and subtitles."""
    video_path = os.path.join(base_dir, video_file)
    if not os.path.exists(video_path):
        print(f"[ERROR] Video file not found: {sanitize_path(video_path)}")
        return

    frames_dir = os.path.join(base_dir, "frames")
    subs_dir = os.path.join(base_dir, "commentsubs")
    review_dir = os.path.join(base_dir, "censored_review")

    if os.path.exists(frames_dir) and os.listdir(frames_dir):
        ans = input("  frames/ already contains files. Overwrite? (y/n): ").strip().lower()
        if ans != "y":
            print("  Extraction cancelled.")
            return

    for folder in (frames_dir, subs_dir, review_dir):
        if os.path.exists(folder):
            shutil.rmtree(folder)
        os.makedirs(folder, exist_ok=True)

    precise_timestamp_path = os.path.join(base_dir, "frame_timestamps.json")
    if os.path.exists(precise_timestamp_path):
        os.remove(precise_timestamp_path)

    global OPENCL_GPU_ACTIVE, _OPENCL_GPU_WARNED
    use_gpu, OPENCL_GPU_ACTIVE, gpu_info = _prepare_acceleration_globals()

    print("\n" + "="*60)
    print("  efioex7 — Smart Streaming Frame Extractor")
    print("="*60)
    workers_setting = max(1, int(CONFIG.get("CHUNK_WORKERS", 1)))
    if getattr(sys, "frozen", False) and workers_setting > 1:
        print("[WARN] Chunk workers are not supported in frozen builds; using a single streaming pass.")
        workers_setting = 1
    print(f"  Input Video:   {sanitize_path(video_file)}")
    res_mode = "Auto (source resolution)" if int(CONFIG["OUTPUT_WIDTH"] or 0) <= 0 else f"{CONFIG['OUTPUT_WIDTH']}px width"
    print(f"  Resolution:    {res_mode}")
    if workers_setting > 1:
        print(f"  RAM Buffer:    Up to {CONFIG['MAX_RAM_BUFFER_MB']} MB shared by {workers_setting} chunk workers")
    else:
        print(f"  RAM Buffer:    Up to {CONFIG['MAX_RAM_BUFFER_MB']} MB (Asynchronous Parallel Disk Writer)")
    DEVICE_REPORT.clear()
    opencl_reason = "" if OPENCL_GPU_ACTIVE else opencl_fallback_reason(gpu_info, use_gpu)
    note_device(OPENCL_LABEL, "GPU" if OPENCL_GPU_ACTIVE else "CPU", opencl_reason)
    note_device("Stage 1 pan/still analysis, Stage 2 loop filter, Stage 4 subtitles", "CPU", "these have no GPU path")
    if use_gpu:
        dev_desc = gpu_info["gpu_name"] if gpu_info["gpu_name"] else "NVIDIA OpenCL GPU"
        print(f"  Acceleration:  ENABLED ({dev_desc})")
        if OPENCL_GPU_ACTIVE:
            print(f"  OpenCL Image Ops: ENABLED ({gpu_info['opencl_device']})")
            print("  OpenCL stages:     Frame resize/downsample + blood/lewd color masks")
        else:
            print(f"  OpenCL Image Ops: CPU fallback ({opencl_reason})")
    else:
        print(f"  Acceleration:  CPU Multithreaded - {opencl_reason}")
    print("-"*60)

    print("\n>>> STAGE 1: Chopping & Deduplicating Frames...")
    print("    • Drops pitch-black frames")
    print("    • Drops frozen stills (protects blinks & mouth flaps)")
    print("    • Thins long camera pans (keeps Start 0%, Mid 50%, End 100%)")
    print(f"    • Caps black & text fade transitions (strictly {CONFIG['FADE_MAX_FRAMES']} frames max)")

    t0 = time.perf_counter()

    split_times = []
    if workers_setting > 1:
        split_times = _stage1_keyframe_split_times(video_path, workers_setting)
        if not split_times:
            print("    • Not enough keyframe split points found; using a single streaming pass.")

    if split_times:
        print(f"    • Mode: {len(split_times) + 1} parallel chunk workers (keyframe-aligned)")
        chunk_result = _stage1_chunked(base_dir, video_path, frames_dir, use_gpu, split_times)
        if chunk_result is None:
            print("[ERROR] Chunked Stage 1 failed; later stages were not run.")
            return
        survivors, timestamps, processed = chunk_result
    else:
        print("    • Mode: single streaming pass")
        stage1_meta = _stage1_stream_loop(video_path, frames_dir, use_gpu)
        processed = stage1_meta["processed"]
        survivors = [
            {"final_number": index + 1, "time_s": item["time_s"]}
            for index, item in enumerate(stage1_meta["survivors"])
        ]
        timestamps = {
            str(item["final_number"]): format_timestamp(item["time_s"] or 0.0)
            for item in survivors
        }

    ts_path = os.path.join(base_dir, "timestamps.json")
    with open(ts_path, "w", encoding="utf-8") as f:
        json.dump(timestamps, f, indent=2)

    stage1_time = time.perf_counter() - t0
    print(f"\n[INFO] Stage 1 Complete in {stage1_time/60:.1f} min! Processed: {processed} frames -> Initial Survivors: {len(survivors)}")

    if CONFIG["ENABLE_LOOP_FILTER"]:
        survivors = filter_cyclical_loops(base_dir, survivors, frames_dir, CONFIG["LOOP_WINDOW_SIZE"])

    precise_timestamp_data = {
        "source_video": os.path.basename(video_path),
        "frames": [
            {"frame": item["final_number"], "time_s": float(item["time_s"] or 0.0)}
            for item in survivors
        ]
    }
    with open(precise_timestamp_path, "w", encoding="utf-8") as f:
        json.dump(precise_timestamp_data, f, indent=2)

    blood_count = 0
    lewd_count = 0

    if CONFIG["ENABLE_BLOOD_CENSOR"] or CONFIG["ENABLE_LEWD_CENSOR"]:
        print("\n>>> STAGE 3: Applying Safety Filters on Survivors...")
        print(f"    • Blood cascade: gate >={CONFIG['BLOOD_THRESHOLD_PERCENT']}% crimson | instant >={CONFIG['BLOOD_HIGH_PERCENT']}% | WD 'blood' tag >={CONFIG['BLOOD_TAG_CONFIDENCE']}")
        print(f"    • Lewd threshold:  >={CONFIG['LEWD_THRESHOLD_PERCENT']}% body skin (blur)")

        # Starting the tagger now shows its device before the progress line begins
        if CONFIG["ENABLE_BLOOD_CENSOR"] and CONFIG["BLOOD_WD_TAGGER"]:
            if not _init_blood_tagger(base_dir):
                note_device("Stage 3 WD tagger", "OFF", "could not start, so only the color check is used (see warnings above)")

        t_filter = time.perf_counter()
        total_safety_frames = len(survivors)

        # Phase 1: parallel cheap scans (crimson gate, lighting votes, skin flags)
        pre_results = run_safety_precompute(frames_dir, total_safety_frames)

        # Phase 2: batched WD tagger inference on the blood candidates only
        tagger_on = CONFIG["ENABLE_BLOOD_CENSOR"] and CONFIG["BLOOD_WD_TAGGER"] and _TAGGER_STATE["ready"]
        confidence_map = {}
        if tagger_on:
            candidates = [idx for idx in range(1, total_safety_frames + 1)
                          if pre_results.get(idx, {}).get("votes", 0) > 0]
            confidence_map = _wd_blood_confidences(candidates, frames_dir)

        # Phase 3: sequential decisions (blood continuity) + censoring writes
        blood_count, lewd_count = run_safety_censoring(
            frames_dir, review_dir, pre_results, confidence_map, total_safety_frames)

        filter_elapsed = time.perf_counter() - t_filter
        print(f"[INFO] Stage 3 Complete in {filter_elapsed:.1f}s! Censored: {blood_count} blood, {lewd_count} lewd.")
        print(f"    Blood cascade breakdown: {BLOOD_STATS['gate_clear']} cleared at color gate | "
              f"{BLOOD_STATS['lighting_clear']} cleared by lighting vote | "
              f"{BLOOD_STATS['tagger_clear']} cleared by WD tagger | "
              f"{BLOOD_STATS['tagger_flag']} flagged by WD tagger | "
              f"{BLOOD_STATS['instant']} instant-grey | "
              f"{BLOOD_STATS['degraded_flag']} flagged (tagger offline) | "
              f"{BLOOD_STATS['continuity']} flagged by continuity")
    else:
        print("\n[INFO] Stage 3 Skipped (Safety filters disabled in config).")

    print("\n>>> STAGE 4: Subtitle Generation (commentsubs/)...")
    sub_stream = CONFIG["SUBTITLE_STREAM"]
    if sub_stream < 0:
        sub_stream = find_english_sub_stream(video_path)

    burn_subtitles(base_dir, video_path, survivors, sub_stream)

    total_time = time.perf_counter() - t0
    print()
    print_device_report()
    print("\n" + "="*60)
    print(f"  All Stages Finished in {total_time/60:.1f} minutes!")
    print(f"  Total Video Frames:  {processed}")
    print(f"  Final Survivors:     {len(survivors)}")
    print(f"  Clean Frames:        {sanitize_path(frames_dir)}/")
    print(f"  Comment Subtitles:   {sanitize_path(subs_dir)}/")
    if blood_count > 0 or lewd_count > 0:
        print(f"  Censored Review:     {sanitize_path(review_dir)}/ ({blood_count} blood, {lewd_count} lewd to review)")
    print("="*60 + "\n")

def _probe_onnx_providers() -> tuple[set[str], str]:
    """Checks ONNX Runtime providers in a clean child process.
    Avoids importing its native DLLs into the menu process before package repair."""
    probe_code = (
        "import onnxruntime as ort; "
        "getattr(ort, 'preload_dlls', lambda: None)(); "
        "print(','.join(ort.get_available_providers()))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe_code],
        capture_output=True,
        text=True,
        creationflags=current_subprocess_priority_flags(),
    )
    if result.returncode != 0:
        return set(), (result.stderr or result.stdout or "ONNX Runtime import failed").strip()
    return {x.strip() for x in result.stdout.strip().split(",") if x.strip()}, ""


def _pyav_cuda_devices() -> tuple[list[str], str]:
    """Reports hardware devices compiled into PyAV's FFmpeg library.
    CUDA must be listed here before PyAV can use NVDEC."""
    try:
        from av.codec.hwaccel import hwdevices_available
        return [str(x) for x in hwdevices_available()], ""
    except Exception as exc:
        return [], str(exc)


def mode_gpu_runtime_setup() -> None:
    """Checks NVIDIA inference and PyAV decoder support.
    Offers to replace CPU-only ONNX Runtime with the official CUDA package."""
    print("\n  ── GPU Runtime Diagnostics / Setup ─────────────────")
    gpu = detect_gpu_capabilities()
    if gpu.get("has_nvidia"):
        print(f"    NVIDIA GPU: {gpu['gpu_name']}")
    else:
        print("    NVIDIA GPU: not detected by nvidia-smi")

    providers, provider_error = _probe_onnx_providers()
    if providers:
        print(f"    ONNX Runtime providers: {', '.join(sorted(providers))}")
        if "CUDAExecutionProvider" in providers:
            print("    WD Tagger CUDA: available (model session will verify it during Stage 3)")
        else:
            print("    WD Tagger CUDA: unavailable; CPU-only runtime is currently installed")
        if "DmlExecutionProvider" in providers:
            print("    WD Tagger DirectML: available (works on AMD, Intel and NVIDIA GPUs)")
        else:
            print("    WD Tagger DirectML: unavailable (Windows GPUs need the onnxruntime-directml package)")
    else:
        print(f"    ONNX Runtime: unavailable ({provider_error})")

    hw_devices, hw_error = _pyav_cuda_devices()
    if "cuda" in {item.lower() for item in hw_devices}:
        print("    PyAV CUDA hardware decoding: compiled in")
    else:
        detail = f" ({hw_error})" if hw_error else f" (available devices: {', '.join(hw_devices) or 'none'})"
        print(f"    PyAV CUDA hardware decoding: not compiled in{detail}")
        print("    The current PyAV decoder therefore cannot activate NVDEC in this environment.")
        print("    This is separate from ONNX Runtime CUDA and requires a CUDA-capable decode backend.")

    if "CUDAExecutionProvider" in providers or "DmlExecutionProvider" in providers:
        active = "CUDAExecutionProvider" if "CUDAExecutionProvider" in providers else "DmlExecutionProvider"
        print(f"\n[INFO] ONNX Runtime already exposes {active}.")
        cfg = load_config(get_script_dir())
        if cfg.get("ACCELERATION", "auto").lower() != "cpu":
            cfg["WD_TAGGER_DEVICE"] = "auto"
            save_config(get_script_dir(), cfg)
            CONFIG.update(cfg)
            print("[INFO] WD Tagger device mode set to auto (GPU first, CPU if it fails) in config.txt.")
        input("  Press Enter to return to the main menu...")
        return

    if not gpu.get("has_nvidia"):
        if sys.platform != "win32":
            print("\n[WARN] NVIDIA GPU was not detected and DirectML needs Windows. No setup was attempted.")
            input("  Press Enter to return to the main menu...")
            return
        print("\n[INFO] No NVIDIA GPU was detected, so CUDA is not an option.")
        print("  DirectML works with any GPU brand (AMD, Intel, NVIDIA) on Windows 10/11")
        print("  and speeds up the Stage 3 WD tagger. It replaces the current onnxruntime package.")
        answer = input("  Install the DirectML runtime now? (y/n): ").strip().lower()
        if answer != "y":
            print("  No packages were changed.")
            input("  Press Enter to return to the main menu...")
            return
        print("\n[INFO] Removing conflicting ONNX Runtime packages...")
        subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "-y",
             "onnxruntime", "onnxruntime-gpu", "onnxruntime-directml"],
            check=False,
            creationflags=current_subprocess_priority_flags(),
        )
        print("\n[INFO] Installing ONNX Runtime with DirectML...")
        install = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--upgrade", "onnxruntime-directml"],
            check=False,
            creationflags=current_subprocess_priority_flags(),
        )
        if install.returncode != 0:
            print("\n[ERROR] DirectML installation failed. Restoring the CPU runtime...")
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--upgrade", "onnxruntime"],
                check=False,
                creationflags=current_subprocess_priority_flags(),
            )
            input("  Press Enter to return to the main menu...")
            return
        providers, provider_error = _probe_onnx_providers()
        if "DmlExecutionProvider" in providers:
            print("\n[SUCCESS] DmlExecutionProvider is now available.")
            cfg = load_config(get_script_dir())
            if cfg.get("ACCELERATION", "auto").lower() != "cpu":
                cfg["WD_TAGGER_DEVICE"] = "auto"
                save_config(get_script_dir(), cfg)
                CONFIG.update(cfg)
                print("[INFO] WD Tagger device mode set to auto (GPU first, CPU if it fails) in config.txt.")
            print("[INFO] Restart efioex7 before starting a new extraction.")
        else:
            print("\n[WARN] DirectML package installed, but provider verification failed.")
            print(f"       {provider_error or ', '.join(sorted(providers)) or 'No providers returned.'}")
            print("       Check that your GPU drivers are up to date.")
        input("  Press Enter to return to the main menu...")
        return

    print("\n  The current ONNX Runtime installation cannot expose CUDAExecutionProvider.")
    print("  This setup replaces the CPU-only onnxruntime package with the official GPU package.")
    print("  Only one of onnxruntime and onnxruntime-gpu should be installed in this Python environment.")
    answer = input("  Install/repair the CUDA-enabled runtime now? (y/n): ").strip().lower()
    if answer != "y":
        print("  No packages were changed.")
        input("  Press Enter to return to the main menu...")
        return

    print("\n[INFO] Removing conflicting ONNX Runtime packages...")
    subprocess.run(
        [sys.executable, "-m", "pip", "uninstall", "-y", "onnxruntime", "onnxruntime-gpu"],
        check=False,
        creationflags=current_subprocess_priority_flags(),
    )
    print('\n[INFO] Installing ONNX Runtime GPU with CUDA/cuDNN dependencies...')
    install = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--upgrade", "onnxruntime-gpu[cuda,cudnn]"],
        check=False,
        creationflags=current_subprocess_priority_flags(),
    )

    if install.returncode != 0:
        print("\n[ERROR] GPU runtime installation failed. Restoring the CPU runtime...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--upgrade", "onnxruntime"],
            check=False,
            creationflags=current_subprocess_priority_flags(),
        )
        input("  Press Enter to return to the main menu...")
        return

    providers, provider_error = _probe_onnx_providers()
    if "CUDAExecutionProvider" in providers:
        print("\n[SUCCESS] CUDAExecutionProvider is now available.")
        cfg = load_config(get_script_dir())
        if cfg.get("ACCELERATION", "auto").lower() != "cpu":
            cfg["WD_TAGGER_DEVICE"] = "auto"
            save_config(get_script_dir(), cfg)
            CONFIG.update(cfg)
            print("[INFO] WD Tagger device mode set to auto (GPU first, CPU if it fails) in config.txt.")
        print("[INFO] Restart efioex7 before starting a new extraction.")
    else:
        print("\n[WARN] GPU package installed, but CUDA provider verification failed.")
        print(f"       {provider_error or ', '.join(sorted(providers)) or 'No providers returned.'}")
        print("       Check NVIDIA driver and Visual C++ runtime compatibility.")
        print("       CPU runtime was not automatically reinstalled because the GPU package installed successfully.")
    input("  Press Enter to return to the main menu...")


def mode_settings(base_dir: str) -> None:
    """Displays and updates the extractor configuration.
    Changes are saved to config.txt and reloaded by the main menu."""
    while True:
        cfg = load_config(base_dir)
        gpu = detect_gpu_capabilities()
        gpu_label = gpu["gpu_name"] if gpu["has_nvidia"] else "None (CPU)"

        print("\n  ── Settings ────────────────────────────────────────")
        print(f"    [1] Acceleration Mode:          {cfg['ACCELERATION']} (Detected: {gpu_label})")
        print(f"    [2] Select Video File:          {cfg['VIDEO_FILE']}")
        print(f"    [3] Output Width:               {'Auto (source)' if int(cfg['OUTPUT_WIDTH'] or 0) <= 0 else str(cfg['OUTPUT_WIDTH']) + 'px'}")
        print(f"    [4] Clean Quality (frames/):    {cfg['QUALITY_CLEAN']} (1 = best, 31 = smallest)")
        print(f"    [5] Subtitle Quality (subs/):   {cfg['QUALITY_SUBS']} (1 = best, 31 = smallest)")
        print(f"    [6] Subtitle Stream Index:      {cfg['SUBTITLE_STREAM']} (-1 = auto)")
        print(f"    [7] Pan Min Duration:           {cfg['PAN_MIN_SECONDS']} seconds")
        print(f"    [8] Fade Max Frames:            {cfg['FADE_MAX_FRAMES']} frames max")
        print(f"    [9] Max RAM Buffer:             {cfg['MAX_RAM_BUFFER_MB']} MB")
        print(f"    [F] Stage 1 Chunk Workers:      {cfg['CHUNK_WORKERS']} (1 = single pass)")
        print(f"    [A] Talking Loop Filter:        {cfg['ENABLE_LOOP_FILTER']} (pHash <= {cfg['LOOP_PHASH_MAX_DISTANCE']} bits + SSIM >= {cfg['LOOP_SSIM_MIN']:.2f} | scene reset > {cfg['LOOP_PHASH_SCENE_RESET']} bits | window {cfg['LOOP_WINDOW_SIZE']})")
        print(f"    [B] Blood Censorship:           {cfg['ENABLE_BLOOD_CENSOR']} (Gate: {cfg['BLOOD_THRESHOLD_PERCENT']}% | Instant: {cfg['BLOOD_HIGH_PERCENT']}% | WD: {cfg['WD_TAGGER_DEVICE']} / {cfg['BLOOD_TAG_CONFIDENCE']})")
        print(f"    [C] Lewd Censorship:            {cfg['ENABLE_LEWD_CENSOR']} (Threshold: {cfg['LEWD_THRESHOLD_PERCENT']}%)")
        print(f"    [D] OpenCL Image Operations:       {cfg['OPENCL_PREPROCESSING']}")
        print(f"    [E] Preview Encoder:            {cfg['PREVIEW_ENCODER']} (auto/nvenc/cpu)")
        print(f"    [G] Movement Detector:          Still {cfg['STILL_DIFF_THRESHOLD']} | Analysis {cfg['STILL_ANALYSIS_WIDTH']}px grid {cfg['STILL_GRID_SIZE']}x{cfg['STILL_GRID_SIZE']} | Micro-anim {cfg['MICRO_ANIM_CELL_DIFF']}/{cfg['MICRO_ANIM_OVERALL_DIFF']} (edit config.txt)")
        print("    [R] Reset to Defaults")
        print("    [0] Back to Main Menu\n")

        choice = input("  Enter option: ").strip().lower()
        if choice == "0":
            break
        elif choice == "r":
            save_config(base_dir, dict(CONFIG_DEFAULTS))
            print("  Settings reset to default values.")
        elif choice == "1":
            new_accel = "cpu" if cfg["ACCELERATION"] == "auto" else "auto"
            cfg["ACCELERATION"] = new_accel
            save_config(base_dir, cfg)
            print(f"  Acceleration set to: {new_accel}")
        elif choice == "2":
            selected = select_video_file(base_dir)
            if selected:
                cfg["VIDEO_FILE"] = selected
                save_config(base_dir, cfg)
                print(f"  Default video set to: {selected}")
        elif choice in ("3", "4", "5", "6", "7", "8", "9"):
            key_map = {"3": "OUTPUT_WIDTH", "4": "QUALITY_CLEAN", "5": "QUALITY_SUBS",
                       "6": "SUBTITLE_STREAM", "7": "PAN_MIN_SECONDS", "8": "FADE_MAX_FRAMES",
                       "9": "MAX_RAM_BUFFER_MB"}
            key = key_map[choice]
            val = input(f"  Enter new value for {key}: ").strip()
            if val:
                if key == "OUTPUT_WIDTH" and val.lower() in ("auto", "0", "source"):
                    cfg[key] = 0
                    save_config(base_dir, cfg)
                    print("  Output width set to: Auto (source resolution)")
                    continue
                try:
                    cfg[key] = float(val) if "." in val else int(val)
                    if key in ("QUALITY_CLEAN", "QUALITY_SUBS"):
                        cfg[key] = max(1, min(31, int(cfg[key])))
                        print("  Quality uses the ffmpeg scale: 1 = best, 31 = smallest.")
                    save_config(base_dir, cfg)
                except ValueError:
                    print("  Invalid number.")
        elif choice == "f":
            cycle = {1: 2, 2: 3, 3: 4, 4: 1}
            cfg["CHUNK_WORKERS"] = cycle.get(int(cfg.get("CHUNK_WORKERS", 1)), 1)
            save_config(base_dir, cfg)
            if cfg["CHUNK_WORKERS"] == 1:
                print("  Stage 1 chunk workers set to: 1 (single streaming pass)")
            else:
                print(f"  Stage 1 chunk workers set to: {cfg['CHUNK_WORKERS']} parallel processes")
        elif choice == "a":
            cfg["ENABLE_LOOP_FILTER"] = not cfg["ENABLE_LOOP_FILTER"]
            save_config(base_dir, cfg)
            print(f"  Talking Loop Filter set to: {cfg['ENABLE_LOOP_FILTER']}")
        elif choice == "b":
            print("  Blood cascade: [T]oggle censor | [C] gate % | [H] instant-grey %")
            print("  WD Tagger: [V] confidence | [G] toggle | [D] device (auto/cpu) | [W] lighting vote")
            sub_opt = input("  Choose: ").strip().lower()
            pct_keys = {"c": "BLOOD_THRESHOLD_PERCENT", "h": "BLOOD_HIGH_PERCENT", "v": "BLOOD_TAG_CONFIDENCE"}
            if sub_opt in pct_keys:
                key = pct_keys[sub_opt]
                v = input(f"  Enter new value for {key} (current: {cfg[key]}): ").strip()
                if v:
                    try:
                        cfg[key] = float(v)
                        save_config(base_dir, cfg)
                    except ValueError:
                        print("  Invalid number.")
            elif sub_opt == "t":
                cfg["ENABLE_BLOOD_CENSOR"] = not cfg["ENABLE_BLOOD_CENSOR"]
                save_config(base_dir, cfg)
            elif sub_opt == "g":
                cfg["BLOOD_WD_TAGGER"] = not cfg["BLOOD_WD_TAGGER"]
                save_config(base_dir, cfg)
            elif sub_opt == "w":
                cfg["BLOOD_TAGGER_VARIANTS"] = not cfg["BLOOD_TAGGER_VARIANTS"]
                save_config(base_dir, cfg)
            elif sub_opt == "d":
                current = cfg.get("WD_TAGGER_DEVICE", "auto").lower()
                options = {"auto": "cpu", "cpu": "auto"}
                cfg["WD_TAGGER_DEVICE"] = options.get(current, "auto")
                save_config(base_dir, cfg)
                print(f"  WD Tagger device set to: {cfg['WD_TAGGER_DEVICE']}")
        elif choice == "d":
            cfg["OPENCL_PREPROCESSING"] = not cfg["OPENCL_PREPROCESSING"]
            save_config(base_dir, cfg)
            print(f"  OpenCL preprocessing set to: {cfg['OPENCL_PREPROCESSING']}")
        elif choice == "e":
            current = cfg.get("PREVIEW_ENCODER", "auto").lower()
            options = {"auto": "nvenc", "nvenc": "cpu", "cpu": "auto"}
            cfg["PREVIEW_ENCODER"] = options.get(current, "auto")
            save_config(base_dir, cfg)
            print(f"  Preview encoder set to: {cfg['PREVIEW_ENCODER']}")
        elif choice == "c":
            sub_opt = input("  Toggle lewd censorship [T] or change threshold % [C]? ").strip().lower()
            if sub_opt == "c":
                v = input(f"  Enter lewd % threshold (current: {cfg['LEWD_THRESHOLD_PERCENT']}): ").strip()
                if v:
                    try:
                        cfg["LEWD_THRESHOLD_PERCENT"] = float(v)
                        save_config(base_dir, cfg)
                    except ValueError:
                        print("  Invalid number.")
            else:
                cfg["ENABLE_LEWD_CENSOR"] = not cfg["ENABLE_LEWD_CENSOR"]
                save_config(base_dir, cfg)

def main() -> None:
    """Loads settings and starts the interactive menu.
    Routes user choices to extraction, configuration, or exit."""
    base_dir = get_script_dir()
    global CONFIG
    CONFIG = load_config(base_dir)
    priority_ready = set_process_priority("normal")
    if os.name == "nt":
        if priority_ready:
            print("[INFO] Dynamic priority: Idle=Normal | CPU=High | GPU decode=Above Normal")
        else:
            print("[WARN] Dynamic process priority could not be enabled; Windows defaults will apply.")

    cli_video = None
    if len(sys.argv) > 1 and sys.argv[1].endswith((".mkv", ".mp4", ".webm", ".avi")):
        cli_video = sys.argv[1]

    while True:
        set_process_priority("normal")
        gpu = detect_gpu_capabilities()
        gpu_status = f"GPU: {gpu['gpu_name']}" if gpu["has_nvidia"] else "CPU Mode"
        found_videos = find_video_files(base_dir)
        vid_count_str = f"{len(found_videos)} video(s) found in folder" if found_videos else "No MKVs found in folder"

        print("\n  ╔══════════════════════════════════════════════════════╗")
        print("  ║         efioex7 — Smart Anime Frame Extractor        ║")
        print("  ╚══════════════════════════════════════════════════════╝")
        print(f"   Status: {vid_count_str}  |  {gpu_status}\n")
        print("    [1] Start Streaming Extraction")
        print("    [2] Settings")
        print("    [3] Reconstruct Preview Video")
        print("    [4] Finalize Manual Frame Changes")
        print("    [5] GPU Runtime Setup / Diagnostics")
        print("    [6] Exit\n")

        choice = input("  Enter 1, 2, 3, 4, 5, or 6: ").strip()
        if choice == "1":
            target = cli_video if cli_video else select_video_file(base_dir)
            if target:
                run_with_process_priority("high", run_extraction, base_dir, target)
        elif choice == "2":
            mode_settings(base_dir)
            CONFIG = load_config(base_dir)
        elif choice == "3":
            target = cli_video if cli_video else select_video_file(base_dir)
            if target:
                run_with_process_priority("high", reconstruct_video, base_dir, target)
        elif choice == "4":
            run_with_process_priority("high", finalize_manual_changes, base_dir)
        elif choice == "5":
            mode_gpu_runtime_setup()
        elif choice == "6":
            set_process_priority("normal")
            print("  Bye!")
            sys.exit(0)
        else:
            print("  Invalid choice.")

if __name__ == "__main__":
    # Chunk workers re-invoke this file with a job file instead of the interactive menu.
    if len(sys.argv) >= 3 and sys.argv[1] == "--stage1-worker":
        sys.exit(_stage1_worker_main(sys.argv[2]))
    main()
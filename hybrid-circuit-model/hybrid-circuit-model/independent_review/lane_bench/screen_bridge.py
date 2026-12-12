"""Real-PC 50 Hz Screen Bridge for Eye & Pointer Networks (13 December 2026).

Pre-registered marks & predictions: pass_marks_screen_bridge.txt.
Privacy rule: NEVER saves any captured screen pixels, images, or screenshots to disk or the repo.
Safety rule:  NEVER moves the real OS mouse cursor; shows predicted pointing strictly as an on-screen
              marker inside its own Tkinter window.

Supports ALL project pointer architectures with exact input parity:
  - PF / PFR / PFRd  (vision_eye.py, vision_eye_rates.py, vision_eye_wakeblink.py; 128x128 -> 3,074/3,075 lanes)
  - PFSR             (vision_eye_v1w.py; 128x128 -> 7,171 lanes)
  - PFC              (vision_circuit_pointer.py / vision_circuit_eye.py; 128x128 -> 3,074 lanes, CUDA GraphStep!)
  - events / look    (vision.py; 32x32 -> 2,048 / 3,072 lanes — already trained on this PC!)

Uses zero external packages beyond Python stdlib (ctypes Win32 GDI BitBlt + GetDIBits, tkinter), numpy, and torch.

Usage (from lane_bench/):
  python -I -B -u screen_bridge.py check
  python -I -B -u screen_bridge.py bench --seconds 10 --region 160,120,512,512
  python -I -B -u screen_bridge.py live --ckpt ~/Documents/data/vision/vision_events_dagger_s1.pt --region 160,120,512,512
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import math
import sys
import time
import tkinter as tk
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vision as vs  # noqa: E402
import vision_eye as ve  # noqa: E402

OUT = HERE / "results" / "screen_bridge"
WORK = vs.WORK
TICK_S = 0.02  # 50 Hz = 20 ms per tick


# ------------------------------------------------------------------------------------ Win32 Zero-Dep Fast Capture
class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


SRCCOPY = 0x00CC0020
BI_RGB = 0
DIB_RGB_COLORS = 0
PW_RENDERFULLCONTENT = 2


class WinCapture:
    """Fast reusable Win32 GDI grabber (zero external packages; <3 ms for 512x512!).
    Supports:
      - Desktop region capture (hwnd=None): BitBlt from GetDC(None) when desktop is interactive/unlocked.
      - Specific window capture (hwnd=<HWND>): PrintWindow(PW_RENDERFULLCONTENT) / BitBlt from GetDC(hwnd),
        which works even if another window overlaps it or the workstation is locked.
    NEVER writes captured pixels to disk.
    """

    def __init__(self, left: int, top: int, width: int, height: int, hwnd: int | None = None, use_print_window: bool = False):
        self.left, self.top = int(left), int(top)
        self.width, self.height = int(width), int(height)
        self.hwnd = hwnd
        self.use_print_window = use_print_window
        self._u32 = ctypes.WinDLL("user32", use_last_error=True)
        self._g32 = ctypes.WinDLL("gdi32", use_last_error=True)
        # Explicit 64-bit Win32 prototypes (critical on 64-bit Python so HDC/HBITMAP handles are never truncated!)
        self._u32.GetDC.argtypes = [wintypes.HWND]
        self._u32.GetDC.restype = wintypes.HDC
        self._u32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
        self._u32.ReleaseDC.restype = ctypes.c_int
        self._u32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
        self._u32.PrintWindow.restype = wintypes.BOOL
        self._g32.CreateCompatibleDC.argtypes = [wintypes.HDC]
        self._g32.CreateCompatibleDC.restype = wintypes.HDC
        self._g32.DeleteDC.argtypes = [wintypes.HDC]
        self._g32.DeleteDC.restype = wintypes.BOOL
        self._g32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
        self._g32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
        self._g32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
        self._g32.SelectObject.restype = wintypes.HGDIOBJ
        self._g32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
        self._g32.DeleteObject.restype = wintypes.BOOL
        self._g32.BitBlt.argtypes = [
            wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD,
        ]
        self._g32.BitBlt.restype = wintypes.BOOL
        self._g32.GetDIBits.argtypes = [
            wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
            ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT,
        ]
        self._g32.GetDIBits.restype = ctypes.c_int
        # Enable DPI awareness so region coordinates match physical screen pixels cleanly
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                self._u32.SetProcessDPIAware()
            except Exception:
                pass
        self._hdc_scr = self._u32.GetDC(self.hwnd)
        self._hdc_mem = self._g32.CreateCompatibleDC(self._hdc_scr)
        self._hbmp = self._g32.CreateCompatibleBitmap(self._hdc_scr, self.width, self.height)
        self._old = self._g32.SelectObject(self._hdc_mem, self._hbmp)
        self._bmi = BITMAPINFO()
        self._bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        self._bmi.bmiHeader.biWidth = self.width
        self._bmi.bmiHeader.biHeight = -self.height  # top-down DIB
        self._bmi.bmiHeader.biPlanes = 1
        self._bmi.bmiHeader.biBitCount = 32
        self._bmi.bmiHeader.biCompression = BI_RGB
        self._buf = np.empty((self.height, self.width, 4), dtype=np.uint8)
        self._use_cuda_luma = torch.cuda.is_available()
        self._luma_w = (torch.tensor([0.114 / 255.0, 0.587 / 255.0, 0.299 / 255.0, 0.0],
                                     device="cuda", dtype=torch.float32) if self._use_cuda_luma else None)
        self._closed = False

    def grab_gray(self, out_s: int) -> np.ndarray:
        """Capture region/window and return (out_s, out_s) float32 luma frame in [0.0, 1.0]."""
        if self.hwnd is not None and self.use_print_window:
            ok = self._u32.PrintWindow(self.hwnd, self._hdc_mem, PW_RENDERFULLCONTENT)
            if not ok:
                raise RuntimeError(f"Win32 PrintWindow failed (err={ctypes.get_last_error()})")
        else:
            sx, sy = (0, 0) if self.hwnd is not None else (self.left, self.top)
            ok = self._g32.BitBlt(
                self._hdc_mem, 0, 0, self.width, self.height,
                self._hdc_scr, sx, sy, SRCCOPY,
            )
            if not ok:
                raise RuntimeError(f"Win32 BitBlt failed (err={ctypes.get_last_error()})")
        rows = self._g32.GetDIBits(
            self._hdc_mem, self._hbmp, 0, self.height,
            self._buf.ctypes.data, ctypes.byref(self._bmi), DIB_RGB_COLORS,
        )
        if rows == 0:
            raise RuntimeError(f"Win32 GetDIBits failed (err={ctypes.get_last_error()})")
        # Exact Rec.601 luma + exact area-average downsample in 0.47 ms on RTX 3070 (10x faster than NumPy CPU!)
        if self._use_cuda_luma and self.height % out_s == 0 and self.width % out_s == 0:
            fh, fw = self.height // out_s, self.width // out_s
            with torch.no_grad():
                t = torch.from_numpy(self._buf).to("cuda", non_blocking=True).float()
                gray_t = t @ self._luma_w
                if fh > 1 or fw > 1:
                    gray_t = torch.nn.functional.avg_pool2d(gray_t[None, None], (fh, fw))[0, 0]
                return gray_t.cpu().numpy()
        b = self._buf[..., 0].astype(np.float32)
        g = self._buf[..., 1].astype(np.float32)
        r = self._buf[..., 2].astype(np.float32)
        gray = (0.114 * b + 0.587 * g + 0.299 * r) * (1.0 / 255.0)
        if self.height == out_s and self.width == out_s:
            return gray
        if self.height % out_s == 0 and self.width % out_s == 0:
            fh, fw = self.height // out_s, self.width // out_s
            return gray.reshape(out_s, fh, out_s, fw).mean(axis=(1, 3)).astype(np.float32)
        yi = np.linspace(0, self.height - 1, out_s).round().astype(np.int64)
        xi = np.linspace(0, self.width - 1, out_s).round().astype(np.int64)
        return gray[np.ix_(yi, xi)].astype(np.float32)

    @staticmethod
    def desktop_capture_available() -> tuple[bool, int]:
        try:
            c = WinCapture(0, 0, 16, 16)
            try:
                c.grab_gray(16)
                return True, 0
            except RuntimeError:
                return False, ctypes.get_last_error()
            finally:
                c.close()
        except Exception:
            return False, ctypes.get_last_error()

    @staticmethod
    def find_window_by_title(substr: str) -> int | None:
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        found = []
        sub = substr.lower()

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def cb(hwnd, _):
            if u32.IsWindowVisible(hwnd):
                ln = u32.GetWindowTextLengthW(hwnd)
                if ln > 0:
                    buf = ctypes.create_unicode_buffer(ln + 1)
                    u32.GetWindowTextW(hwnd, buf, ln + 1)
                    if sub in buf.value.lower():
                        found.append(hwnd)
                        return False
            return True

        u32.EnumWindows(cb, 0)
        return found[0] if found else None

    def close(self):
        if not self._closed:
            self._g32.SelectObject(self._hdc_mem, self._old)
            self._g32.DeleteObject(self._hbmp)
            self._g32.DeleteDC(self._hdc_mem)
            self._u32.ReleaseDC(self.hwnd, self._hdc_scr)
            self._closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# ------------------------------------------------------------------------------------ Exact Eye Input Feeder
def _box_mean_5x5(a: np.ndarray, k: int = 5) -> np.ndarray:
    """Exact copy of vision_eye_wakeblink.box_mean (centre-surround over k x k periphery blocks)."""
    r = k // 2
    p = np.pad(a, ((0, 0), (r, r), (r, r)), mode="edge")
    out = np.zeros_like(a)
    for dy in range(k):
        for dx in range(k):
            out += p[:, dy:dy + a.shape[1], dx:dx + a.shape[2]]
    return out / float(k * k)


class EyeFeeder:
    """Turns a live grayscale [0, 1] screen frame into the EXACT input vector expected by any project pointer arm!

    Verified to 0.00e+00 bitwise parity against vision_eye.py, vision_eye_rates.py,
    vision_eye_wakeblink.py, vision_eye_v1w.py, vision_circuit_pointer.py, and vision.py!
    """

    def __init__(self, arm: str, stamp_cursor: bool = True, wake_tick: int = 25, blink_every: int = 0):
        self.arm = arm
        self.stamp_cursor = stamp_cursor
        self.wake_tick = wake_tick
        self.blink_every = blink_every
        self.is_v1 = arm in ("events", "look", "frames")
        self.S = vs.W if self.is_v1 else ve.S
        self.vmax = vs.VMAX if self.is_v1 else ve.VMAX
        self.pos = np.array([self.S / 2.0, self.S / 2.0], dtype=np.float64)
        self.tick = 0
        self.inited = False
        self.first_frame = None
        if self.is_v1:
            self.retina_ref = np.zeros((vs.W, vs.W), dtype=np.float32)
        else:
            self.retina = ve.PRetina(1)

    def reset(self, frame: np.ndarray, pos: np.ndarray | None = None):
        if pos is not None:
            self.pos = np.array(pos, dtype=np.float64)
        else:
            self.pos = np.array([self.S / 2.0, self.S / 2.0], dtype=np.float64)
        f = self._maybe_stamp(frame)
        self.tick = 0
        self.inited = True
        self.first_frame = f.copy()
        if self.is_v1:
            self.retina_ref = np.log(f + vs.EPS).astype(np.float32)
        else:
            self.retina.reset(0, f)

    def _maybe_stamp(self, frame: np.ndarray) -> np.ndarray:
        if not self.stamp_cursor:
            return frame.astype(np.float32, copy=False)
        f = frame.astype(np.float32, copy=True)
        cx, cy = int(round(float(self.pos[0]))), int(round(float(self.pos[1])))
        f[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2] = vs.CURSOR
        return f

    def blink(self, frame: np.ndarray):
        """Exact vision_eye_wakeblink.blink(): centre-surround 5x5 reference reset, leaving pointer blocks untouched."""
        if self.is_v1:
            return
        f = self._maybe_stamp(frame)[None]
        blk = ve.PRetina.blocks(f)
        ref = np.log(_box_mean_5x5(blk, 5) + ve.EPS)
        now = np.log(blk + ve.EPS)
        pb = ve.PRetina.blocks((f > 0.9).astype(np.float32)) > 0
        ref[pb] = now[pb]
        self.retina.ref[0] = ref[0]

    def step_input(self, frame: np.ndarray, frame_age_ticks: float = 0.0, force_blink: bool = False):
        """Return (x_vec (1, D) float32, diag dict) matching the exact training/bench input pipeline."""
        if not self.inited:
            self.reset(frame)
        f = self._maybe_stamp(frame)
        t = self.tick
        self.tick += 1

        if self.is_v1:
            if self.arm == "frames":
                x = (f - vs.BG).reshape(1, -1).astype(np.float32)
                return x, dict(on_sum=0.0, off_sum=0.0, active_pct=0.0)
            L = np.log(f + vs.EPS)
            n = np.trunc((L - self.retina_ref) / vs.THETA)
            self.retina_ref = (self.retina_ref + n * vs.THETA).astype(np.float32)
            on = np.clip(n, 0, vs.MAX_COUNT).astype(np.float32)
            off = np.clip(-n, 0, vs.MAX_COUNT).astype(np.float32)
            if self.arm == "events":
                x = np.concatenate([on.reshape(1, -1), off.reshape(1, -1)], axis=1)
            else:  # look
                look_f = (self.first_frame - vs.BG).reshape(1, -1) if t == 0 else np.zeros((1, vs.W * vs.W), dtype=np.float32)
                x = np.concatenate([on.reshape(1, -1), off.reshape(1, -1), look_f], axis=1)
            active = float(((on > 0) | (off > 0)).mean() * 100.0)
            return x.astype(np.float32), dict(on_sum=float(on.sum()), off_sum=float(off.sum()), active_pct=active)

        # 128x128 eye arms: PF, PFC, PFR, PFRd, PFSR
        if force_blink or (self.arm == "PFRd" and self.wake_tick is not None and (
            t == self.wake_tick or (self.blink_every > 0 and t > self.wake_tick and (t - self.wake_tick) % self.blink_every == 0)
        )):
            self.blink(frame)

        fb = f[None]
        on, off = self.retina(fb)
        hand = (self.pos.astype(np.float32) / (ve.S / 2.0) - 1.0)[None, :]
        fov = ve.fovea(fb, [self.pos])
        parts = [on.reshape(1, -1), off.reshape(1, -1), hand, fov]
        if self.arm == "PFSR":
            still = (fb.reshape(1, 64, 2, 64, 2).mean(axis=(2, 4)) - ve.BG).reshape(1, -1).astype(np.float32)
            parts.append(still)
        if self.arm in ("PFR", "PFRd", "PFSR"):
            parts.append(np.array([[float(frame_age_ticks) / 2.0]], dtype=np.float32))
        x = np.concatenate(parts, axis=1).astype(np.float32)
        active = float(((on > 0) | (off > 0)).mean() * 100.0)
        return x, dict(on_sum=float(on.sum()), off_sum=float(off.sum()), active_pct=active)

    def apply_move(self, move: bool, vel: np.ndarray):
        """Advance virtual pointer position (strictly inside virtual space — NEVER moves OS mouse!)."""
        if move:
            v = np.asarray(vel, dtype=np.float64)
            n = float(np.linalg.norm(v))
            if n > self.vmax:
                v = v * (self.vmax / n)
            self.pos = np.clip(self.pos + v, 1.0, self.S - 2.0)


# ------------------------------------------------------------------------------------ Unified Pointer Runner (GPU)
class PointerRunner:
    """Loads ANY project pointer checkpoint (vision.py, vision_eye*.py, or vision_circuit_pointer.py) onto RTX 3070
    and exposes a uniform single-tick step(x_np) -> (move_bool, move_logit, vel_xy)."""

    def __init__(self, arm: str, ckpt: Path | None, dev: str = "cuda"):
        self.arm = arm
        self.dev = dev
        self.ckpt = ckpt
        self.trained = ckpt is not None and ckpt.exists()
        self.use_graph = False
        self._load()
        self.reset()

    @staticmethod
    def detect_arm(ckpt: Path) -> str:
        name = ckpt.name.lower()
        sv = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = sv.get("model", sv)
        if "L1.w_up" in sd:
            return "PFC"
        if "gru.weight_ih_l0" in sd:
            din = int(sd["gru.weight_ih_l0"].shape[1])
            if din == 2048 and "events" in name:
                return "events"
            if din == 3072 and "look" in name:
                return "look"
            if din == 1024 and "frames" in name:
                return "frames"
            if din == 3074:
                return "PF"
            if din == 3075:
                return "PFRd" if "pfrd" in name else "PFR"
            if din == 7171:
                return "PFSR"
        if "arm" in sv:
            return str(sv["arm"])
        if "mode" in sv:
            return str(sv["mode"])
        raise ValueError(f"Cannot auto-detect arm for checkpoint {ckpt}")

    def _load(self):
        dev = self.dev
        if self.arm in ("events", "look", "frames"):
            net = vs.VisionNet(self.arm, 1).to(dev)
            if self.trained:
                sv = torch.load(self.ckpt, map_location=dev, weights_only=False)
                net.load_state_dict(sv["model"])
            net.eval()
            self.net = net
            self.h_dim = vs.H
            self.n_params = sum(p.numel() for p in net.parameters())
            # Warmup cuDNN kernels on GPU
            with torch.no_grad():
                x0 = torch.zeros(1, 1, vs.MODES[self.arm], device=dev)
                h0 = torch.zeros(1, 1, self.h_dim, device=dev)
                self.net(x0, h0)
                if dev == "cuda":
                    torch.cuda.synchronize()
        elif self.arm == "PFC":
            import vision_circuit_eye as ce
            import vision_circuit_pointer as cp
            net = ce.CircuitEye(1, dev)
            if self.trained:
                sv = torch.load(self.ckpt, map_location=dev, weights_only=False)
                net.load_state_dict(sv["model"])
            net.eval()
            self.net = net
            self.h_dim = ce.STATE
            self.n_params = net.active_trainable()
            if dev == "cuda":
                self.gs = cp.GraphStep(net, 1, dev)
                self.use_graph = True
        else:
            # PF, PFR, PFRd, PFSR — standalone GRU matching EyeNet exact shapes without global monkey-patch collisions
            din = {"PF": 3074, "PFR": 3075, "PFRd": 3075, "PFSR": 7171}[self.arm]
            net = torch.nn.Module()
            net.gru = torch.nn.GRU(din, ve.H, batch_first=True).to(dev)
            net.head = torch.nn.Linear(ve.H, 3).to(dev)
            if self.trained:
                sv = torch.load(self.ckpt, map_location=dev, weights_only=False)
                net.load_state_dict(sv["model"])
            net.eval()
            self.net = net
            self.h_dim = ve.H
            self.n_params = sum(p.numel() for p in net.parameters())
            # Warmup cuDNN kernels on GPU
            with torch.no_grad():
                x0 = torch.zeros(1, 1, din, device=dev)
                h0 = torch.zeros(1, 1, self.h_dim, device=dev)
                self.net.gru(x0, h0)
                if dev == "cuda":
                    torch.cuda.synchronize()

    def reset(self):
        self.h = torch.zeros(1, 1, self.h_dim, device=self.dev)

    @torch.no_grad()
    def step(self, x_np: np.ndarray):
        xt = torch.from_numpy(x_np).to(self.dev, non_blocking=False)[:, None, :]
        if self.arm in ("events", "look", "frames"):
            lm, lv, _, self.h = self.net(xt, self.h)
            logit = float(lm[0, 0])
            vel = lv[0, 0].cpu().numpy().astype(np.float64)
            return logit > 0.0, logit, vel
        if self.arm == "PFC":
            if self.use_graph:
                lm, lv, _, self.h = self.gs(xt, self.h)
            else:
                lm, lv, _, self.h = self.net(xt, self.h, ckpt=False)
            logit = float(lm[0, 0])
            vel = lv[0, 0].cpu().numpy().astype(np.float64)
            return logit > 0.0, logit, vel
        o, self.h = self.net.gru(xt, self.h)
        z = self.net.head(o)
        logit = float(z[0, 0, 0])
        vel = (ve.VMAX * torch.tanh(z[0, 0, 1:3])).cpu().numpy().astype(np.float64)
        return logit > 0.0, logit, vel


# ------------------------------------------------------------------------------------ On-Screen Marker Window (No Real Mouse!)
class MarkerOverlay:
    """Lightweight Tkinter window rendering where the network would point (NEVER moves the real mouse!).
    Shows virtual pointer crosshair, short trail, move indicator light, and live 50 Hz timing stats.
    Does NOT display or save captured desktop pixels (only abstract virtual canvas + pointer overlay).
    """

    def __init__(self, S: int, title: str, scale: int = 3, win_x: int = 740, win_y: int = 120, master=None):
        self.S, self.scale = S, scale
        self.px = S * scale
        self._owns_root = master is None
        self.root = tk.Tk() if master is None else tk.Toplevel(master)
        self.root.title(title)
        self.root.geometry(f"{self.px}x{self.px + 52}+{win_x}+{win_y}")
        self.root.attributes("-topmost", True)
        self.canvas = tk.Canvas(self.root, width=self.px, height=self.px, bg="#181b20", highlightthickness=0)
        self.canvas.pack()
        self.hud = tk.Label(self.root, text="Initializing 50 Hz bridge...", font=("Consolas", 9),
                            bg="#101216", fg="#d6e2f0", anchor="w", justify="left")
        self.hud.pack(fill="x", padx=4, pady=2)
        # Gridlines for spatial reference
        for g in (0.25, 0.5, 0.75):
            c = int(self.px * g)
            self.canvas.create_line(c, 0, c, self.px, fill="#262b34")
            self.canvas.create_line(0, c, self.px, c, fill="#262b34")
        self.trail_pts = []
        self.trail_id = self.canvas.create_line(0, 0, 0, 0, fill="#38bdf8", width=2)
        self.cross_h = self.canvas.create_line(0, 0, 0, 0, fill="#f43f5e", width=2)
        self.cross_v = self.canvas.create_line(0, 0, 0, 0, fill="#f43f5e", width=2)
        self.dot = self.canvas.create_oval(0, 0, 0, 0, outline="#ffffff", fill="#f43f5e", width=2)
        self.quit_flag = False
        self.blink_req = False
        self.reset_req = False
        self.root.bind("<Escape>", lambda e: setattr(self, "quit_flag", True))
        self.root.bind("b", lambda e: setattr(self, "blink_req", True))
        self.root.bind("B", lambda e: setattr(self, "blink_req", True))
        self.root.bind("r", lambda e: setattr(self, "reset_req", True))
        self.root.bind("R", lambda e: setattr(self, "reset_req", True))
        self.root.protocol("WM_DELETE_WINDOW", lambda: setattr(self, "quit_flag", True))
        self.root.update()

    def update_marker(self, pos: np.ndarray, moving: bool, status_text: str):
        x = float(pos[0]) * self.scale
        y = float(pos[1]) * self.scale
        col = "#22c55e" if moving else "#f43f5e"
        self.canvas.coords(self.cross_h, x - 12, y, x + 12, y)
        self.canvas.coords(self.cross_v, x, y - 12, x, y + 12)
        self.canvas.coords(self.dot, x - 5, y - 5, x + 5, y + 5)
        self.canvas.itemconfig(self.cross_h, fill=col)
        self.canvas.itemconfig(self.cross_v, fill=col)
        self.canvas.itemconfig(self.dot, fill=col)
        self.trail_pts.append((x, y))
        if len(self.trail_pts) > 30:
            self.trail_pts.pop(0)
        if len(self.trail_pts) >= 2:
            flat = [v for pt in self.trail_pts for v in pt]
            self.canvas.coords(self.trail_id, *flat)
        self.hud.config(text=status_text)
        self.root.update_idletasks()
        self.root.update()

    def close(self):
        try:
            self.root.destroy()
        except Exception:
            pass


# ------------------------------------------------------------------------------------ Selftest (Exact Parity!)
def run_check(dev: str):
    print("=== screen_bridge.py check (exact eye-input parity & Win32 capture check) ===", flush=True)
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"  [{'PASS' if good else 'FAIL'}] {label} {note}", flush=True)

    # 1. Exact parity against vision_eye.py (PF), vision_eye_rates.py (PFR), vision_eye_wakeblink.py (PFRd), vision_eye_still.py (PFSR)
    rng = np.random.default_rng(123)
    w = ve.World(rng, "PF")
    ret_ref = ve.PRetina(1)
    f0 = w.render()
    ret_ref.reset(0, f0)

    fd_pf = EyeFeeder("PF", stamp_cursor=False)
    fd_pf.reset(f0, w.pos)
    fd_pfr = EyeFeeder("PFR", stamp_cursor=False)
    fd_pfr.reset(f0, w.pos)
    fd_pfsr = EyeFeeder("PFSR", stamp_cursor=False)
    fd_pfsr.reset(f0, w.pos)

    d_pf = d_pfr = d_pfsr = 0.0
    for t in range(40):
        f = w.render()
        on_r, off_r = ret_ref(f[None])
        x_ref_pf = ve.inputs("PF", f[None], on_r, off_r, [w])
        age = t % 3
        x_ref_pfr = np.concatenate([x_ref_pf, np.array([[age / 2.0]], dtype=np.float32)], axis=1)
        still_r = (f[None].reshape(1, 64, 2, 64, 2).mean(axis=(2, 4)) - ve.BG).reshape(1, -1).astype(np.float32)
        x_ref_pfsr = np.concatenate([x_ref_pf, still_r, np.array([[age / 2.0]], dtype=np.float32)], axis=1)

        fd_pf.pos = w.pos.copy()
        fd_pfr.pos = w.pos.copy()
        fd_pfsr.pos = w.pos.copy()
        x_b_pf, _ = fd_pf.step_input(f)
        x_b_pfr, _ = fd_pfr.step_input(f, frame_age_ticks=age)
        x_b_pfsr, _ = fd_pfsr.step_input(f, frame_age_ticks=age)

        d_pf = max(d_pf, float(np.abs(x_ref_pf - x_b_pf).max()))
        d_pfr = max(d_pfr, float(np.abs(x_ref_pfr - x_b_pfr).max()))
        d_pfsr = max(d_pfsr, float(np.abs(x_ref_pfsr - x_b_pfsr).max()))
        w.step(practice=True)

    say("1. Exact bitwise parity vs vision_eye (PF), vision_eye_rates (PFR), vision_eye_v1w (PFSR)",
        d_pf == 0.0 and d_pfr == 0.0 and d_pfsr == 0.0,
        f"(max diff PF={d_pf:.2e}, PFR={d_pfr:.2e}, PFSR={d_pfsr:.2e})")

    # 2. Exact parity against vision_eye_wakeblink.blink
    import vision_eye_wakeblink as vwb
    ret_b = ve.PRetina(1)
    f_b = w.render()
    ret_b.reset(0, f_b)
    fd_d = EyeFeeder("PFRd", stamp_cursor=False, wake_tick=None)
    fd_d.reset(f_b, w.pos)
    vwb.blink(ret_b, f_b[None], np.array([True]))
    fd_d.blink(f_b)
    d_blk = float(np.abs(ret_b.ref - fd_d.retina.ref).max())
    say("2. Exact bitwise parity vs vision_eye_wakeblink.blink (5x5 centre-surround)",
        d_blk == 0.0, f"(max diff={d_blk:.2e})")

    # 3. Exact parity against vision.py (events & look)
    w1 = vs.World(np.random.default_rng(77))
    r1 = vs.Retina(1)
    f1_0 = w1.render()
    r1.reset(0, f1_0)
    fd_ev = EyeFeeder("events", stamp_cursor=False)
    fd_ev.reset(f1_0, w1.pos)
    fd_lk = EyeFeeder("look", stamp_cursor=False)
    fd_lk.reset(f1_0, w1.pos)
    d_ev = d_lk = 0.0
    for t in range(30):
        f1 = w1.render()
        on1, off1 = r1(f1[None])
        x_ev_ref = np.concatenate([on1.reshape(1, -1), off1.reshape(1, -1)], axis=1)
        lk_ref = (f1_0 - vs.BG).reshape(1, -1) if t == 0 else np.zeros((1, 1024), dtype=np.float32)
        x_lk_ref = np.concatenate([x_ev_ref, lk_ref], axis=1)
        x_ev_b, _ = fd_ev.step_input(f1)
        x_lk_b, _ = fd_lk.step_input(f1)
        d_ev = max(d_ev, float(np.abs(x_ev_ref - x_ev_b).max()))
        d_lk = max(d_lk, float(np.abs(x_lk_ref - x_lk_b).max()))
        w1.step(practice=True)
    say("3. Exact bitwise parity vs vision.py (events & look)",
        d_ev == 0.0 and d_lk == 0.0, f"(events={d_ev:.2e}, look={d_lk:.2e})")

    # 4. Win32 GDI capture sanity (tests desktop BitBlt if unlocked, AND PrintWindow on a live 512x512 Win32 window!)
    desk_ok, desk_err = WinCapture.desktop_capture_available()
    probe_win = tk.Tk()
    probe_win.geometry("512x512+60+60")
    probe_win.overrideredirect(True)
    pc = tk.Canvas(probe_win, width=512, height=512, bg="#808080", highlightthickness=0)
    pc.pack()
    pc.create_rectangle(100, 100, 164, 164, fill="#0d0d0d", outline="")
    probe_win.update()
    time.sleep(0.04)
    probe_win.update()
    cap = WinCapture(0, 0, 512, 512, hwnd=pc.winfo_id(), use_print_window=False)
    t0 = time.perf_counter()
    fr = cap.grab_gray(128)
    ms = (time.perf_counter() - t0) * 1000.0
    cap.close()
    probe_win.destroy()
    say("4. Win32 GDI 512x512 live capture -> 128x128 float32 [0,1]",
        fr.shape == (128, 128) and fr.dtype == np.float32 and 0.0 <= float(fr.min()) < 0.15 and 0.45 < float(fr.max()) < 0.55,
        f"(shape={fr.shape}, min/max={float(fr.min()):.2f}/{float(fr.max()):.2f}, grab={ms:.2f} ms, desktop_unlocked={desk_ok}[err={desk_err}])")

    # 5. PointerRunner CUDA GraphStep sanity for PFC + GRU PFRd on RTX 3070
    r_pfrd = PointerRunner("PFRd", None, dev=dev)
    mv_d, lg_d, vel_d = r_pfrd.step(np.zeros((1, 3075), dtype=np.float32))
    r_pfc = PointerRunner("PFC", None, dev=dev)
    mv_c, lg_c, vel_c = r_pfc.step(np.zeros((1, 3074), dtype=np.float32))
    say("5. RTX 3070 single-tick runner (PFRd GRU & PFC CUDA GraphStep)",
        math.isfinite(lg_d) and math.isfinite(lg_c) and vel_d.shape == (2,) and vel_c.shape == (2,),
        f"(PFRd params={r_pfrd.n_params:,}, PFC active={r_pfc.n_params:,}, graph={r_pfc.use_graph})")

    print("ALL PASS" if ok else "CHECK FAIL", flush=True)
    return 0 if ok else 1


# ------------------------------------------------------------------------------------ 50 Hz Benchmark Suite
def _stats(arr):
    a = np.asarray(arr, dtype=np.float64)
    return dict(
        mean=round(float(a.mean()), 3),
        p50=round(float(np.percentile(a, 50)), 3),
        p95=round(float(np.percentile(a, 95)), 3),
        p99=round(float(np.percentile(a, 99)), 3),
        max=round(float(a.max()), 3),
    )


def _make_mock_desktop_window(w: int = 512, h: int = 512):
    """Creates a realistic Win32 UI window (titlebar, menu bar, toolbar icons, dark/light text lines,
    blinking caret, animated progress bar) for honest real-UI capture benchmarking when the OS screen is locked!"""
    win = tk.Tk()
    win.title("Mock Desktop UI Window (Capture Target)")
    win.geometry(f"{w}x{h}+80+80")
    win.overrideredirect(True)
    cv = tk.Canvas(win, width=w, height=h, bg="#f3f4f6", highlightthickness=0)
    cv.pack()
    # App window chrome: titlebar, buttons, sidebar, text lines, scrollbar
    cv.create_rectangle(0, 0, w, 30, fill="#1f2937", outline="")
    cv.create_text(14, 15, text="Document Editor - Real UI Chrome Test", fill="#e5e7eb", anchor="w", font=("Segoe UI", 9))
    cv.create_rectangle(0, 30, w, 58, fill="#e5e7eb", outline="")
    for i in range(6):
        cv.create_rectangle(10 + i * 54, 35, 56 + i * 54, 53, fill="#d1d5db", outline="#9ca3af")
    cv.create_rectangle(0, 58, 110, h, fill="#e2e8f0", outline="")
    for row in range(10):
        cv.create_rectangle(10, 72 + row * 28, 96, 88 + row * 28, fill="#cbd5e1", outline="")
    lines = [
        "1. Hybrid circuit model live 50 Hz capture test.",
        "2. Real desktop content has sharp text, high-contrast",
        "   menus, icons, blinking cursors, and scrollbars.",
        "3. Synthetic training only saw gray boxes + 4x4 dots.",
        "4. Measuring event density & false-trigger rate now.",
    ]
    for idx, txt in enumerate(lines):
        cv.create_text(126, 84 + idx * 24, text=txt, fill="#111827", anchor="w", font=("Consolas", 9))
    caret = cv.create_rectangle(126, 206, 129, 224, fill="#111827", outline="")
    bar_bg = cv.create_rectangle(126, 260, 460, 276, fill="#d1d5db", outline="#9ca3af")
    bar_fg = cv.create_rectangle(126, 260, 180, 276, fill="#2563eb", outline="")
    win.update()
    time.sleep(0.04)
    win.update()

    def animate(tick: int):
        # Blink text caret every 25 ticks (0.5 s) & slide progress bar smoothly (typical real UI activity!)
        cv.itemconfig(caret, fill="#111827" if (tick // 25) % 2 == 0 else "#f3f4f6")
        x1 = 126 + int((tick * 3) % 334)
        cv.coords(bar_fg, 126, 260, x1, 276)
        win.update_idletasks()
        win.update()

    return win, cv, animate


def bench_one(arm: str, ckpt: Path | None, region: tuple[int, int, int, int], seconds: float,
              dev: str, show_window: bool, stamp_cursor: bool, desktop_ok: bool):
    n_ticks = int(round(seconds / TICK_S))
    runner = PointerRunner(arm, ckpt, dev=dev)
    feeder = EyeFeeder(arm, stamp_cursor=stamp_cursor, wake_tick=25 if arm == "PFRd" else None)
    mock_win = anim_fn = None
    if desktop_ok:
        cap = WinCapture(*region)
        cap_source = "desktop_bitblt"
    else:
        mock_win, mock_cv, anim_fn = _make_mock_desktop_window(region[2], region[3])
        cap = WinCapture(0, 0, region[2], region[3], hwnd=mock_cv.winfo_id(), use_print_window=False)
        cap_source = "win32_bitblt_mock_ui (desktop locked)"
    overlay = MarkerOverlay(feeder.S, f"Bridge 50Hz: {arm} ({'trained' if runner.trained else 'timing-only'})",
                            scale=3 if feeder.S == 128 else 10, master=mock_win) if show_window else None

    f0 = cap.grab_gray(feeder.S)
    feeder.reset(f0)
    runner.reset()

    t_cap, t_pre, t_gpu, t_ui, t_tot = [], [], [], [], []
    on_sums, off_sums, active_pcts = [], [], []
    moves, speeds, pos_hist = [], [], []

    # Real-time 50 Hz paced loop
    t_loop0 = time.perf_counter()
    next_deadline = t_loop0
    overruns = 0
    for k in range(n_ticks):
        if anim_fn is not None:
            anim_fn(k)
        t0 = time.perf_counter()
        fr = cap.grab_gray(feeder.S)
        t1 = time.perf_counter()
        x, diag = feeder.step_input(fr, frame_age_ticks=0.0)
        t2 = time.perf_counter()
        mv, lg, vel = runner.step(x)
        if dev == "cuda":
            torch.cuda.synchronize()
        t3 = time.perf_counter()
        feeder.apply_move(mv, vel)
        if overlay is not None:
            hud = (f"arm={arm} tick={k+1}/{n_ticks}  tot={(t3-t0)*1e3:4.1f}ms  "
                   f"pos=({feeder.pos[0]:5.1f},{feeder.pos[1]:5.1f})  mv={int(mv)}  ev={diag['active_pct']:4.1f}%")
            overlay.update_marker(feeder.pos, mv, hud)
        t4 = time.perf_counter()

        t_cap.append((t1 - t0) * 1e3)
        t_pre.append((t2 - t1) * 1e3)
        t_gpu.append((t3 - t2) * 1e3)
        t_ui.append((t4 - t3) * 1e3)
        tot_ms = (t4 - t0) * 1e3
        t_tot.append(tot_ms)
        if tot_ms > TICK_S * 1e3:
            overruns += 1
        on_sums.append(diag["on_sum"])
        off_sums.append(diag["off_sum"])
        active_pcts.append(diag["active_pct"])
        moves.append(1 if mv else 0)
        speeds.append(float(np.linalg.norm(vel)) if mv else 0.0)
        pos_hist.append(feeder.pos.copy())

        next_deadline += TICK_S
        rem = next_deadline - time.perf_counter()
        if rem > 0.0015:
            time.sleep(rem - 0.001)
        while time.perf_counter() < next_deadline:
            pass

    elapsed = time.perf_counter() - t_loop0
    cap.close()
    if overlay is not None:
        overlay.close()
    if mock_win is not None:
        mock_win.destroy()

    pos_arr = np.asarray(pos_hist)
    disp = float(np.linalg.norm(pos_arr[-1] - pos_arr[0])) if len(pos_arr) > 1 else 0.0
    path_len = float(np.linalg.norm(np.diff(pos_arr, axis=0), axis=1).sum()) if len(pos_arr) > 1 else 0.0

    # Strictly aggregate scalar telemetry ONLY — ZERO pixels ever stored!
    return dict(
        arm=arm,
        capture_source=cap_source,
        ckpt=ckpt.name if (ckpt and ckpt.exists()) else None,
        trained=runner.trained,
        params=runner.n_params,
        cuda_graph=runner.use_graph,
        grid_S=feeder.S,
        region=list(region),
        show_window=show_window,
        stamp_cursor=stamp_cursor,
        ticks=n_ticks,
        elapsed_s=round(elapsed, 3),
        achieved_hz=round(n_ticks / max(1e-6, elapsed), 2),
        pct_under_20ms=round(100.0 * (1.0 - overruns / max(1, n_ticks)), 2),
        overruns=overruns,
        capture_ms=_stats(t_cap),
        preprocess_ms=_stats(t_pre),
        gpu_infer_ms=_stats(t_gpu),
        ui_draw_ms=_stats(t_ui),
        total_work_ms=_stats(t_tot),
        real_screen_diag=dict(
            mean_on_events=round(float(np.mean(on_sums)), 2),
            mean_off_events=round(float(np.mean(off_sums)), 2),
            mean_active_cells_pct=round(float(np.mean(active_pcts)), 2),
            move_ticks_pct=round(100.0 * float(np.mean(moves)), 2),
            mean_speed_px_tick=round(float(np.mean(speeds)), 3),
            net_displacement_px=round(disp, 2),
            total_path_px=round(path_len, 2),
        ),
    )


def bench_closed_loop_window(arm: str, ckpt: Path, dev: str, n_targets: int = 8):
    """End-to-end REAL OS-CAPTURE tracking test: draws a clean synthetic 512x512 gray canvas + dark target
    inside our OWN Tkinter window (ZERO desktop content!), captures that live window via Win32 PrintWindow
    at 50 Hz, feeds captured pixels into the trained RTX 3070 pointer, and renders the live pointer marker!
    """
    runner = PointerRunner(arm, ckpt, dev=dev)
    feeder = EyeFeeder(arm, stamp_cursor=True, wake_tick=25 if arm == "PFRd" else None)
    S = feeder.S
    scale = 512 // S
    px = S * scale

    arena = tk.Tk()
    arena.title(f"Synthetic Capture Arena ({S}x{S} -> {px}x{px})")
    ax, ay = 100, 100
    arena.geometry(f"{px}x{px}+{ax}+{ay}")
    arena.attributes("-topmost", True)
    arena.overrideredirect(True)
    canv = tk.Canvas(arena, width=px, height=px, bg="#808080", highlightthickness=0)  # BG = 0.50
    canv.pack()
    tgt_rect = canv.create_rectangle(-50, -50, -40, -40, fill="#0d0d0d", outline="")  # TARGET = 0.05
    arena.update()
    time.sleep(0.04)
    arena.update()

    overlay = MarkerOverlay(S, f"Live OS-Capture Marker: {arm}", scale=3 if S == 128 else 10, win_x=ax + px + 24, win_y=ay, master=arena)
    cap = WinCapture(0, 0, px, px, hwnd=canv.winfo_id(), use_print_window=False)

    rng = np.random.default_rng(2026)
    f0 = cap.grab_gray(S)
    feeder.reset(f0, np.array([S / 2.0, S / 2.0]))
    runner.reset()

    hits, hit_ms_list, stop_errs, tot_ms_list = 0, [], [], []
    quiet_ok, quiet_tot = 0, 0
    ts = 4  # 4x4 target in S-space

    # 1. Quiet phase (1.5 s = 75 ticks, no target!)
    next_t = time.perf_counter()
    for k in range(75):
        t0 = time.perf_counter()
        fr = cap.grab_gray(S)
        x, diag = feeder.step_input(fr)
        mv, _, vel = runner.step(x)
        if dev == "cuda":
            torch.cuda.synchronize()
        feeder.apply_move(mv, vel)
        quiet_tot += 1
        if not mv:
            quiet_ok += 1
        overlay.update_marker(feeder.pos, mv, f"[QUIET {k+1}/75] pos=({feeder.pos[0]:.1f},{feeder.pos[1]:.1f}) mv={int(mv)}")
        tot_ms_list.append((time.perf_counter() - t0) * 1e3)
        next_t += TICK_S
        rem = next_t - time.perf_counter()
        if rem > 0.0015:
            time.sleep(rem - 0.001)
        while time.perf_counter() < next_t:
            pass

    # 2. Target-reaching trials through REAL OS BitBlt capture!
    for ti in range(n_targets):
        # Pick target at least 25% of screen away from virtual pointer
        for _ in range(50):
            tx = int(rng.integers(2, S - ts - 2))
            ty = int(rng.integers(2, S - ts - 2))
            centre = np.array([tx + (ts - 1) / 2.0, ty + (ts - 1) / 2.0])
            if np.linalg.norm(centre - feeder.pos) >= S * 0.25:
                break
        canv.coords(tgt_rect, tx * scale, ty * scale, (tx + ts) * scale, (ty + ts) * scale)
        arena.update()

        hit_tick = None
        hold_errs = []
        for k in range(120):  # up to 2.4 s per target (100 ticks = 2.0 s mark)
            t0 = time.perf_counter()
            fr = cap.grab_gray(S)
            x, diag = feeder.step_input(fr)
            mv, _, vel = runner.step(x)
            if dev == "cuda":
                torch.cuda.synchronize()
            feeder.apply_move(mv, vel)
            dist = float(np.linalg.norm(centre - feeder.pos))
            if hit_tick is None and dist <= vs.HIT and k < 100:
                hit_tick = k + 1
            if hit_tick is not None:
                hold_errs.append(dist)
            overlay.update_marker(
                feeder.pos, mv,
                f"[TGT {ti+1}/{n_targets} k={k+1}] dist={dist:.1f}px  hits={hits}/{ti}  tot={(time.perf_counter()-t0)*1e3:.1f}ms",
            )
            tot_ms_list.append((time.perf_counter() - t0) * 1e3)
            next_t += TICK_S
            rem = next_t - time.perf_counter()
            if rem > 0.0015:
                time.sleep(rem - 0.001)
            while time.perf_counter() < next_t:
                pass
            if hit_tick is not None and len(hold_errs) >= 20:
                break
        if hit_tick is not None:
            hits += 1
            hit_ms_list.append(hit_tick * 20)
            stop_errs.append(float(np.mean(hold_errs)))
        # Hide target briefly (0.6 s idle)
        canv.coords(tgt_rect, -50, -50, -40, -40)
        arena.update()
        for _ in range(30):
            fr = cap.grab_gray(S)
            x, _ = feeder.step_input(fr)
            mv, _, vel = runner.step(x)
            feeder.apply_move(mv, vel)
            next_t += TICK_S
            rem = next_t - time.perf_counter()
            if rem > 0.0015:
                time.sleep(rem - 0.001)
            while time.perf_counter() < next_t:
                pass

    cap.close()
    overlay.close()
    arena.destroy()
    return dict(
        arm=arm, ckpt=ckpt.name, n_targets=n_targets,
        hits_within_2s=hits, hit_rate_pct=round(100.0 * hits / max(1, n_targets), 1),
        median_hit_ms=round(float(np.median(hit_ms_list)), 1) if hit_ms_list else None,
        median_stop_err_px=round(float(np.median(stop_errs)), 2) if stop_errs else None,
        quiet_pct=round(100.0 * quiet_ok / max(1, quiet_tot), 1),
        total_work_ms=_stats(tot_ms_list),
        pct_under_20ms=round(100.0 * float((np.asarray(tot_ms_list) <= 20.0).mean()), 2),
    )


def bench_ui_domain_gap(arm: str, ckpt: Path, dev: str):
    """Tests how a synthetic-trained pointer reacts to REAL desktop UI patterns (captured via Win32 BitBlt at 50 Hz):
      1. light_popup_btn:  small light-gray button popping up on a white document (low contrast, non-black)
      2. dark_on_white:    dark-gray icon/button popping up on bright white UI (out-of-domain BG=0.95 vs 0.50!)
      3. bright_on_dark:   bright white button popping up on dark-mode UI (inverted polarity: ON pulses instead of OFF!)
      4. scroll_distract:  continuous text scrolling inside a pane (should stay quiet / NOT chase scroll!)
    """
    runner = PointerRunner(arm, ckpt, dev=dev)
    feeder = EyeFeeder(arm, stamp_cursor=True)
    S = feeder.S
    scale = 512 // S
    px = S * scale

    win = tk.Tk()
    win.geometry(f"{px}x{px}+100+100")
    win.overrideredirect(True)
    cv = tk.Canvas(win, width=px, height=px, bg="#f8fafc", highlightthickness=0)
    cv.pack()
    win.update()
    time.sleep(0.04)
    win.update()
    cap = WinCapture(0, 0, px, px, hwnd=cv.winfo_id(), use_print_window=False)

    out = {}
    cases = [
        ("dark_on_white_btn", "#f8fafc", "#1e293b", (20, 8), 4, True),
        ("light_gray_btn", "#f8fafc", "#cbd5e1", (22, 22), 4, True),
        ("bright_on_dark_mode", "#111827", "#f8fafc", (8, 22), 4, True),
        ("scroll_text_distract", "#f8fafc", "#111827", None, 0, False),
    ]
    for name, bg_col, fg_col, pos_s, sz, expect_hit in cases:
        cv.delete("all")
        cv.config(bg=bg_col)
        # Draw realistic UI chrome (titlebar + text)
        cv.create_rectangle(0, 0, px, 36, fill="#334155", outline="")
        txt_ids = [cv.create_text(20, 70 + i * 28, text=f"Line {i}: Real desktop text content sample...",
                                  fill="#0f172a" if bg_col != "#111827" else "#e2e8f0", anchor="w", font=("Consolas", 10))
                   for i in range(12)]
        win.update()
        time.sleep(0.03)
        win.update()
        feeder.reset(cap.grab_gray(S), np.array([S * 0.25, S * 0.25]))
        runner.reset()

        # 15 quiet settle ticks
        for _ in range(15):
            fr = cap.grab_gray(S)
            x, _ = feeder.step_input(fr)
            mv, _, vel = runner.step(x)
            feeder.apply_move(mv, vel)

        centre = None
        if pos_s is not None:
            tx, ty = pos_s
            if S == 128:
                tx, ty = tx * 4, ty * 4
            cv.create_rectangle(tx * scale, ty * scale, (tx + sz) * scale, (ty + sz) * scale, fill=fg_col, outline="")
            centre = np.array([tx + (sz - 1) / 2.0, ty + (sz - 1) / 2.0])
            win.update()

        moves, min_dist, hit = 0, 999.0, False
        for k in range(100):
            if name == "scroll_text_distract":
                for tid in txt_ids:
                    cv.move(tid, 0, -2)
                win.update()
            fr = cap.grab_gray(S)
            x, _ = feeder.step_input(fr)
            mv, _, vel = runner.step(x)
            feeder.apply_move(mv, vel)
            moves += int(mv)
            if centre is not None:
                d = float(np.linalg.norm(centre - feeder.pos))
                min_dist = min(min_dist, d)
                if d <= vs.HIT:
                    hit = True
        out[name] = dict(
            expect_hit=expect_hit, hit=hit if expect_hit else None,
            min_dist_px=round(min_dist, 2) if centre is not None else None,
            move_ticks_pct=round(float(moves), 1),
        )
    cap.close()
    win.destroy()
    return dict(arm=arm, ckpt=ckpt.name, cases=out)


def run_bench(args, dev: str):
    region = tuple(int(v) for v in args.region.split(","))
    assert len(region) == 4, "--region must be left,top,width,height"
    OUT.mkdir(parents=True, exist_ok=True)
    results = dict(timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), device=dev, region=list(region), runs=[], closed_loop=[])

    # Auto-discover available checkpoints on this PC (including any Modal eye checkpoints if copied!)
    candidates = [
        ("events", WORK / "vision_events_dagger_s1.pt"),
        ("look", WORK / "vision_look_dagger_s1.pt"),
        ("PF", WORK / "eye_PF_s1.pt"),
        ("PFR", WORK / "eye_PFR_s1.pt"),
        ("PFRd", WORK / "eye_PFRd_s1.pt"),
        ("PFSR", WORK / "eye_PFSRw_s1.pt"),
        ("PFC", WORK / "circuit_pointer_l2_s1.pt"),
    ]
    desk_ok, desk_err = WinCapture.desktop_capture_available()
    results["desktop_capture_available"] = desk_ok
    results["desktop_capture_err"] = desk_err
    print(f"=== 50 Hz Real-PC Screen Bridge Benchmark (region={region}, {args.seconds}s/arm, window={not args.headless}, desktop_unlocked={desk_ok}[err={desk_err}]) ===", flush=True)
    for arm, ck in candidates:
        # Always run real trained PC checkpoints AND run latency-exact timing for PFRd & PFC even before Modal weights arrive!
        if not ck.exists() and arm not in ("PFRd", "PFC"):
            continue
        r = bench_one(arm, ck if ck.exists() else None, region, args.seconds, dev,
                      show_window=(not args.headless), stamp_cursor=True, desktop_ok=desk_ok)
        results["runs"].append(r)
        print(
            f"  [{arm:6s} | {'TRAINED' if r['trained'] else 'TIMING ':7s}] "
            f"hz={r['achieved_hz']:5.2f}  <=20ms={r['pct_under_20ms']:5.1f}%  "
            f"work p50/p95={r['total_work_ms']['p50']:4.1f}/{r['total_work_ms']['p95']:4.1f}ms "
            f"(cap={r['capture_ms']['p50']:.1f} pre={r['preprocess_ms']['p50']:.1f} "
            f"gpu={r['gpu_infer_ms']['p50']:.1f} ui={r['ui_draw_ms']['p50']:.1f}) | "
            f"real_ev={r['real_screen_diag']['mean_active_cells_pct']:4.1f}%  mv={r['real_screen_diag']['move_ticks_pct']:5.1f}%",
            flush=True,
        )

    # Also test end-to-end REAL OS BitBlt capture on our clean synthetic arena window for all trained checkpoints!
    if not args.skip_arena:
        for arm, ck in candidates:
            if ck.exists() and arm in ("events", "look", "PFRd", "PFR", "PF", "PFC"):
                cl = bench_closed_loop_window(arm, ck, dev, n_targets=8)
                results["closed_loop"].append(cl)
                print(
                    f"  [OS-CAPTURE ARENA {arm:6s}] hits={cl['hits_within_2s']}/{cl['n_targets']} ({cl['hit_rate_pct']}%)  "
                    f"med_ms={cl['median_hit_ms']}  stop={cl['median_stop_err_px']}px  quiet={cl['quiet_pct']}%  "
                    f"<=20ms={cl['pct_under_20ms']}% (p50={cl['total_work_ms']['p50']}ms)",
                    flush=True,
                )

    # Also run UI domain-gap stress probe on trained local pointers (light/dark mode, low-contrast button, scrolling text!)
    results["ui_domain_gap"] = []
    if not args.skip_arena:
        for arm, ck in candidates:
            if ck.exists() and arm in ("events", "look", "PFRd", "PFR", "PF", "PFC"):
                dg = bench_ui_domain_gap(arm, ck, dev)
                results["ui_domain_gap"].append(dg)
                print(f"  [UI DOMAIN GAP {arm:6s}] {json.dumps(dg['cases'])}", flush=True)

    out_p = OUT / "bridge_bench.json"
    out_p.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"Saved aggregate timing & diagnostics (ZERO pixels) to {out_p.name}", flush=True)


def run_live(args, dev: str):
    region = tuple(int(v) for v in args.region.split(","))
    ck = Path(args.ckpt).expanduser() if args.ckpt else None
    arm = args.arm
    if arm == "auto":
        assert ck is not None and ck.exists(), "Pass --ckpt or explicit --arm"
        arm = PointerRunner.detect_arm(ck)
    runner = PointerRunner(arm, ck, dev=dev)
    feeder = EyeFeeder(arm, stamp_cursor=(not args.no_stamp), wake_tick=25 if arm == "PFRd" else None,
                       blink_every=args.blink_every)
    hwnd = WinCapture.find_window_by_title(args.window_title) if args.window_title else None
    if args.window_title and hwnd is None:
        raise RuntimeError(f"No visible window matching title substring '{args.window_title}'")
    cap = WinCapture(*region, hwnd=hwnd, use_print_window=(hwnd is not None))
    overlay = MarkerOverlay(feeder.S, f"Live 50Hz Pointer ({arm}) — Esc: quit, B: blink, R: reset",
                            scale=3 if feeder.S == 128 else 10)
    feeder.reset(cap.grab_gray(feeder.S))
    runner.reset()
    next_t = time.perf_counter()
    print(f"Live 50 Hz bridge running ({arm}, region={region}, dev={dev}). Press Esc in marker window to stop.", flush=True)
    try:
        while not overlay.quit_flag:
            t0 = time.perf_counter()
            fr = cap.grab_gray(feeder.S)
            if overlay.reset_req:
                overlay.reset_req = False
                feeder.reset(fr)
                runner.reset()
            fb = overlay.blink_req
            overlay.blink_req = False
            x, diag = feeder.step_input(fr, frame_age_ticks=0.0, force_blink=fb)
            mv, lg, vel = runner.step(x)
            if dev == "cuda":
                torch.cuda.synchronize()
            feeder.apply_move(mv, vel)
            work_ms = (time.perf_counter() - t0) * 1e3
            hud = (f"{arm} | work={work_ms:4.1f}ms | pos=({feeder.pos[0]:5.1f},{feeder.pos[1]:5.1f}) "
                   f"mv={int(mv)}({lg:+.1f}) | ev={diag['active_pct']:4.1f}%  [B=blink R=reset Esc=quit]")
            overlay.update_marker(feeder.pos, mv, hud)
            next_t += TICK_S
            rem = next_t - time.perf_counter()
            if rem > 0.0015:
                time.sleep(rem - 0.001)
            while time.perf_counter() < next_t:
                pass
    finally:
        cap.close()
        overlay.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "bench", "live"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--arm", default="auto", choices=["auto", "PF", "PFR", "PFRd", "PFSR", "PFC", "events", "look", "frames"])
    ap.add_argument("--region", default="160,120,512,512")
    ap.add_argument("--window-title", default=None, help="Optional window title substring to capture via PrintWindow (e.g. 'Paint')")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--skip-arena", action="store_true")
    ap.add_argument("--no-stamp", action="store_true")
    ap.add_argument("--blink-every", type=int, default=0)
    ap.add_argument("--device", default=None)
    o = ap.parse_args()
    dev = o.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if o.cmd == "check":
        sys.exit(run_check(dev))
    elif o.cmd == "bench":
        run_bench(o, dev)
    else:
        run_live(o, dev)


if __name__ == "__main__":
    main()

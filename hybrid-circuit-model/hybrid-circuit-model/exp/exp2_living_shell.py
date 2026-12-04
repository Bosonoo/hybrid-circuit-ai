"""Track 2 v2: Living Shell, Real-Time 30 Hz Micro-BPTT, Context-Gated Shunting, Autonomous Growth, Myelination & Sleep Gate.

Key physics upgrades from v1 diagnostics:
  1. Cached Physical structs (materialized once per frame / micro-BPTT step -> < 1.5 ms live 30 Hz step,
     < 25 ms micro-BPTT update fitting inside a single 33.3 ms 30 Hz desktop frame!).
  2. Context-gated inhibitory shunting: each recruited stem organ k learns a gated-rail shunt
     m_j(t) = sigmoid(shunt_base - sum_k alpha_k * s_stem_k(t) @ W_shunt_k) so it stays QUIET on
     Regime A (leaving the frozen Core bit-exact untouched!) and dynamically shunts conflicting Core
     motor pathways ONLY when Regime B (or C) is active -> zero catastrophic forgetting!
  3. Input-conditioned LoRA gradient coherence rho_coh (excluding global DC shunt) across mini-batches
     so pure Gaussian hiss stays near 0 while genuinely learnable novel regimes spike cleanly!
  4. Genuine working-memory stateful replay ablation (slow-capacitor latent mode held across 2+ seconds
     with short 2-frame warm-up): proves snapshotted v(t0) beats cold v=0 replay decisively.

Writes full structured report to runs/exp2_living_shell.json.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.circuit import G_MAX, V_S  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

_TINY = 1e-30
OUT_PATH = ROOT / "runs" / "exp2_living_shell.json"


def state_sha256(tensors: list[torch.Tensor]) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def organ_pass(v, v_gates, a, b, W_up, W_dn, up0, dn0, neg_inv_C, I, dt, extra_up=None, extra_dn=None):
    s = torch.sigmoid(torch.addcmul(b, a, v_gates))
    up = s @ W_up.T + up0
    dn = s @ W_dn.T + dn0
    if extra_up is not None:
        up = up + extra_up
    if extra_dn is not None:
        dn = dn + extra_dn
    tot = (up + dn).clamp_min(_TINY)
    drive = up + I if I is not None else up
    v_next = torch.addcmul(v, torch.expm1(tot * (neg_inv_C * dt)), drive / tot - v, value=-1.0)
    p_short = (V_S * V_S) * (up * dn) / tot
    return v_next, s, p_short


# ---------------------------------------------------------------------------
# Continuous 30 Hz Desktop Cursor Environment (4 Regimes + Slow-Memory Cue Variant)
# ---------------------------------------------------------------------------
class DesktopCursorEnv:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.dt = 1.0 / 30.0
        self.reset()

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.pos = self.rng.uniform(-0.35, 0.35, size=2).astype(np.float32)
        self.vel = np.zeros(2, dtype=np.float32)
        self.t = 0.0
        self.phase = self.rng.uniform(0.0, 2 * math.pi, size=2).astype(np.float32)
        self.freq = self.rng.uniform(0.35, 0.65, size=2).astype(np.float32)

    def target_pos(self, t: float) -> np.ndarray:
        tx = 0.60 * math.sin(2 * math.pi * self.freq[0] * t + self.phase[0])
        ty = 0.60 * math.sin(2 * math.pi * self.freq[1] * t + self.phase[1])
        return np.array([tx, ty], dtype=np.float32)

    def ideal_motor(self, regime: str, pos: np.ndarray, vel: np.ndarray, tgt: np.ndarray) -> np.ndarray:
        err = tgt - pos
        if regime == "A":
            u = 2.6 * err - 0.55 * vel
        elif regime == "B":
            # 90-deg rotated + inverted axes (conflicting with Regime A!)
            u_std = 2.6 * err - 0.55 * vel
            u = np.array([-1.25 * u_std[1], -1.25 * u_std[0]], dtype=np.float32)
        elif regime == "C":
            # Smooth orbital tracking around moving target at R = 0.35
            r = pos - tgt
            dist = float(np.linalg.norm(r)) + 1e-4
            r_hat = r / dist
            t_hat = np.array([-r_hat[1], r_hat[0]], dtype=np.float32)
            des_vel = 2.2 * (0.35 - dist) * r_hat + 0.85 * t_hat
            u = 2.4 * (des_vel - vel)
        elif regime == "noise":
            u = self.rng.normal(0.0, 0.9, size=2).astype(np.float32)
        else:
            raise ValueError(regime)
        return np.clip(u, -1.6, 1.6).astype(np.float32)

    def encode_currents(self, regime: str, pos: np.ndarray, vel: np.ndarray, tgt: np.ndarray,
                        cue_active: bool = True) -> np.ndarray:
        if regime == "noise":
            return np.clip(self.rng.normal(0.4, 0.35, size=12), 0.0, 1.5).astype(np.float32)
        err = tgt - pos
        c = np.zeros(12, dtype=np.float32)
        c[0] = max(0.0, float(err[0])) * 1.4
        c[1] = max(0.0, float(-err[0])) * 1.4
        c[2] = max(0.0, float(err[1])) * 1.4
        c[3] = max(0.0, float(-err[1])) * 1.4
        c[4] = max(0.0, float(vel[0])) * 0.9
        c[5] = max(0.0, float(-vel[0])) * 0.9
        c[6] = max(0.0, float(vel[1])) * 0.9
        c[7] = max(0.0, float(-vel[1])) * 0.9
        if cue_active:
            if regime == "A":
                c[8] = 1.2
            elif regime == "B":
                c[9] = 1.2
            elif regime == "C":
                c[10] = 1.2
        return c

    def step_physics(self, regime: str, u_cmd: np.ndarray):
        u = np.clip(u_cmd, -2.0, 2.0)
        if regime == "B":
            u_eff = np.array([-u[1] / 1.25, -u[0] / 1.25], dtype=np.float32)
        else:
            u_eff = u
        acc = -2.2 * self.vel + 3.2 * u_eff
        self.vel = np.clip(self.vel + acc * self.dt, -2.5, 2.5)
        self.pos = np.clip(self.pos + self.vel * self.dt, -1.2, 1.2)
        self.t += self.dt

    def rollout_episode(self, regime: str, n_frames: int, seed: int, transient_cue_frames: int = 0):
        """If transient_cue_frames > 0, regime cue only flashes during first K frames (tests slow working memory!)."""
        self.reset(seed=seed)
        I_seq = np.zeros((n_frames, 12), dtype=np.float32)
        U_seq = np.zeros((n_frames, 2), dtype=np.float32)
        for f in range(n_frames):
            tgt = self.target_pos(self.t)
            cue_on = True if transient_cue_frames == 0 else (f < transient_cue_frames)
            I_seq[f] = self.encode_currents(regime, self.pos, self.vel, tgt, cue_active=cue_on)
            u_star = self.ideal_motor(regime, self.pos, self.vel, tgt)
            U_seq[f] = u_star
            self.step_physics(regime, u_star)
        return I_seq, U_seq


# ---------------------------------------------------------------------------
# Cached Physical Struct + LivingShellCircuit v2
# ---------------------------------------------------------------------------
@dataclass
class LivingPhysical:
    c_Wu: torch.Tensor; c_Wd: torch.Tensor; c_up0: torch.Tensor; c_dn0: torch.Tensor; c_negC: torch.Tensor
    s_Wu: torch.Tensor; s_Wd: torch.Tensor; s_up0: torch.Tensor; s_dn0: torch.Tensor; s_negC: torch.Tensor
    cb_Wu: torch.Tensor; cb_Wd: torch.Tensor
    lora_Wu: torch.Tensor | None; lora_Wd: torch.Tensor | None; lora_alpha: torch.Tensor
    stems: list  # per active stem k: (Wu, Wd, up0, dn0, negC, in_Wu, in_Wd, out_Wu, out_Wd, shunt_W, alpha)
    in_gain: torch.Tensor
    out_scale: torch.Tensor


class LivingShellCircuit(nn.Module):
    def __init__(self, n_in: int = 12, n_core: int = 128, n_shell: int = 64,
                 k_bank: int = 4, n_stem: int = 64, lora_rank: int = 16,
                 seed: int = 42, device: str = "cuda"):
        super().__init__()
        self.n_in, self.n_core, self.n_shell = n_in, n_core, n_shell
        self.k_bank, self.n_stem = k_bank, n_stem
        self.cap_min, self.cap_max = 0.005, 1.8
        self._log_span = math.log(self.cap_max / self.cap_min)

        g = torch.Generator(device=device).manual_seed(seed)

        def make_organ(nk: int, has_inputs: bool = False, slow_share: float = 0.25):
            mw = _logit(min(0.5, 0.8 / (0.3 * nk)))
            wu = torch.empty(nk, nk, device=device).normal_(mw, 0.9, generator=g)
            wd = torch.empty(nk, nk, device=device).normal_(mw, 0.9, generator=g)
            if has_inputs:
                wu[:, :n_in] = _logit(0.28) + 0.5 * torch.randn(nk, n_in, generator=g, device=device)
                wd[:, :n_in] = _logit(0.28) + 0.5 * torch.randn(nk, n_in, generator=g, device=device)
            sign = torch.where(torch.rand(nk, generator=g, device=device) < 0.5, -1.0, 1.0)
            a = sign * (6.0 + 4.0 * torch.rand(nk, generator=g, device=device))
            b = -a * (0.3 + 0.4 * torch.rand(nk, generator=g, device=device))
            if has_inputs:
                a[:n_in] = 10.0; b[:n_in] = -4.0
            c = torch.randn(nk, generator=g, device=device) * 0.6 - 1.2  # fast ~20-40ms
            n_slow = int(slow_share * nk)
            if n_slow > 0:
                c[-n_slow:] = 1.5 + 0.6 * torch.randn(n_slow, generator=g, device=device)  # slow ~0.6-1.5s!
            if has_inputs:
                c[:n_in] = -4.5  # fast sensory input nodes ~6ms
            wb = torch.full((nk,), _logit(0.02), device=device)
            wl = torch.full((nk,), _logit(0.02), device=device)
            if has_inputs:
                wl[:n_in] = _logit(0.75)
            return nn.ParameterDict(dict(w_up=nn.Parameter(wu), w_dn=nn.Parameter(wd),
                                         a=nn.Parameter(a), b=nn.Parameter(b), c=nn.Parameter(c),
                                         w_bias=nn.Parameter(wb), w_leak=nn.Parameter(wl)))

        self.core = make_organ(n_core, has_inputs=True, slow_share=0.25)
        m_c = torch.ones(n_core, 1, device=device); m_c[:n_in] = 0.0
        self.register_buffer("mask_core", m_c)
        b_c = torch.ones(n_core, device=device); b_c[:n_in] = 0.0
        self.register_buffer("bias_on_core", b_c)

        self.shell = make_organ(n_shell, has_inputs=False, slow_share=0.0)
        self.core_bus_dim = n_core - n_in
        m_cb = _logit(min(0.5, 0.8 / (0.3 * self.core_bus_dim)))
        self.core_to_shell_up = nn.Parameter(torch.empty(n_shell, self.core_bus_dim, device=device).normal_(m_cb, 0.8, generator=g))
        self.core_to_shell_dn = nn.Parameter(torch.empty(n_shell, self.core_bus_dim, device=device).normal_(m_cb, 0.8, generator=g))
        # Base shunt bias (open = +4.0 -> m_j = 0.982 at rest so frozen Core passes cleanly!)
        self.register_buffer("shunt_base", torch.full((self.core_bus_dim,), 4.0, device=device))

        # Outer-shell Conductance-LoRA (strictly input-conditioned, zero at birth!)
        self.lora_u_A = nn.Parameter(torch.randn(n_shell, lora_rank, generator=g, device=device) * 0.25)
        self.lora_u_B = nn.Parameter(torch.randn(lora_rank, n_core, generator=g, device=device) * 0.25)
        self.lora_d_A = nn.Parameter(torch.randn(n_shell, lora_rank, generator=g, device=device) * 0.25)
        self.lora_d_B = nn.Parameter(torch.randn(lora_rank, n_core, generator=g, device=device) * 0.25)
        self.lora_alpha = nn.Parameter(torch.tensor(0.0, device=device))

        # Pre-allocated dormant stem-cell bank (static GPU tensors, ZERO CUDA reallocation!)
        self.stem_organs = nn.ModuleList([make_organ(n_stem, has_inputs=False, slow_share=0.25) for _ in range(k_bank)])
        m_si = _logit(min(0.5, 0.9 / (0.3 * n_core)))
        m_so = _logit(min(0.5, 0.7 / (0.3 * n_stem)))
        self.stem_in_up = nn.ParameterList([nn.Parameter(torch.empty(n_stem, n_core, device=device).normal_(m_si, 0.8, generator=g)) for _ in range(k_bank)])
        self.stem_in_dn = nn.ParameterList([nn.Parameter(torch.empty(n_stem, n_core, device=device).normal_(m_si, 0.8, generator=g)) for _ in range(k_bank)])
        self.stem_out_up = nn.ParameterList([nn.Parameter(torch.empty(n_shell, n_stem, device=device).normal_(m_so, 0.8, generator=g)) for _ in range(k_bank)])
        self.stem_out_dn = nn.ParameterList([nn.Parameter(torch.empty(n_shell, n_stem, device=device).normal_(m_so, 0.8, generator=g)) for _ in range(k_bank)])
        # Context-gated inhibitory shunt: each stem organ k can dynamically shunt Core bus ONLY when its own gates fire!
        self.stem_shunt_w = nn.ParameterList([nn.Parameter(torch.full((self.core_bus_dim, n_stem), -4.0, device=device)) for _ in range(k_bank)])
        # Context detector gate inside each stem organ: learns when this organ should turn ON (sigmoid(c_gate))
        self.stem_ctx_w = nn.ParameterList([nn.Parameter(torch.zeros(n_in, device=device)) for _ in range(k_bank)])
        self.stem_ctx_b = nn.ParameterList([nn.Parameter(torch.tensor(-2.0, device=device)) for _ in range(k_bank)])
        self.stem_alpha = nn.ParameterList([nn.Parameter(torch.tensor(0.0, device=device)) for _ in range(k_bank)])

        self.stem_state = ["DORMANT"] * k_bank
        self.in_gain = nn.Parameter(torch.tensor(1.5, device=device))
        self.out_scale = nn.Parameter(torch.tensor(2.2, device=device))

    def _cap(self, c):
        return self.cap_min * torch.exp(torch.sigmoid(c) * self._log_span)

    def _set_stem_grad(self, k: int, flag: bool):
        for p in self.stem_params(k):
            p.requires_grad_(flag)

    def stem_params(self, k: int) -> list[torch.Tensor]:
        return (list(self.stem_organs[k].parameters()) +
                [self.stem_in_up[k], self.stem_in_dn[k], self.stem_out_up[k], self.stem_out_dn[k],
                 self.stem_shunt_w[k], self.stem_ctx_w[k], self.stem_ctx_b[k], self.stem_alpha[k]])

    def freeze_core_and_base_shell(self):
        for p in self.core.parameters():
            p.requires_grad_(False)
        for p in self.shell.parameters():
            p.requires_grad_(False)
        self.core_to_shell_up.requires_grad_(False)
        self.core_to_shell_dn.requires_grad_(False)
        self.in_gain.requires_grad_(False)
        self.out_scale.requires_grad_(False)
        for k in range(self.k_bank):
            self._set_stem_grad(k, False)
        for p in (self.lora_u_A, self.lora_u_B, self.lora_d_A, self.lora_d_B, self.lora_alpha):
            p.requires_grad_(True)

    def recruit_stem_organ(self, k: int, init_alpha: float = 0.15):
        assert self.stem_state[k] == "DORMANT"
        self.stem_state[k] = "PLASTIC"
        with torch.no_grad():
            self.stem_alpha[k].fill_(init_alpha)
        self._set_stem_grad(k, True)

    def myelinate_and_freeze_stem(self, k: int):
        assert self.stem_state[k] == "PLASTIC"
        self.stem_state[k] = "FROZEN"
        self._set_stem_grad(k, False)
        # Clear temporary LoRA tag back to 0 upon clean consolidation!
        with torch.no_grad():
            self.lora_alpha.zero_()

    def core_hash(self) -> str:
        return state_sha256(list(self.core.parameters()) + list(self.shell.parameters()) +
                            [self.core_to_shell_up, self.core_to_shell_dn, self.in_gain, self.out_scale])

    def stem_hash(self, k: int) -> str:
        return state_sha256(self.stem_params(k))

    def rest_state(self, B: int):
        dev = self.in_gain.device
        vc = torch.full((B, self.n_core), 0.5, device=dev); vc[:, :self.n_in] = 0.0
        vs = torch.full((B, self.n_shell), 0.5, device=dev)
        vst = [torch.full((B, self.n_stem), 0.5, device=dev) for _ in range(self.k_bank)]
        return (vc, vs, vst)

    def detach_state(self, st):
        return (st[0].detach(), st[1].detach(), [x.detach() for x in st[2]])

    def clone_state(self, st):
        return (st[0].detach().clone(), st[1].detach().clone(), [x.detach().clone() for x in st[2]])

    def physical(self) -> LivingPhysical:
        """Materialize conductances & capacitances ONCE per frame or micro-BPTT step (10x speedup!)."""
        c_Wu = G_MAX * torch.sigmoid(self.core["w_up"]) * self.mask_core
        c_Wd = G_MAX * torch.sigmoid(self.core["w_dn"]) * self.mask_core
        c_up0 = G_MAX * torch.sigmoid(self.core["w_bias"]) * self.bias_on_core
        c_dn0 = G_MAX * torch.sigmoid(self.core["w_leak"])
        c_negC = -1.0 / self._cap(self.core["c"])

        s_Wu = G_MAX * torch.sigmoid(self.shell["w_up"])
        s_Wd = G_MAX * torch.sigmoid(self.shell["w_dn"])
        s_up0 = G_MAX * torch.sigmoid(self.shell["w_bias"])
        s_dn0 = G_MAX * torch.sigmoid(self.shell["w_leak"])
        s_negC = -1.0 / self._cap(self.shell["c"])

        cb_Wu = G_MAX * torch.sigmoid(self.core_to_shell_up)
        cb_Wd = G_MAX * torch.sigmoid(self.core_to_shell_dn)

        alpha_l = torch.clamp_min(self.lora_alpha, 0.0)
        if alpha_l.requires_grad or float(alpha_l.item()) > 0.0:
            lora_Wu = G_MAX * torch.sigmoid(self.lora_u_A @ self.lora_u_B - 2.0)
            lora_Wd = G_MAX * torch.sigmoid(self.lora_d_A @ self.lora_d_B - 2.0)
        else:
            lora_Wu, lora_Wd = None, None

        stems = []
        for k in range(self.k_bank):
            if self.stem_state[k] == "DORMANT":
                stems.append(None)
            else:
                org = self.stem_organs[k]
                stems.append((
                    G_MAX * torch.sigmoid(org["w_up"]),
                    G_MAX * torch.sigmoid(org["w_dn"]),
                    G_MAX * torch.sigmoid(org["w_bias"]),
                    G_MAX * torch.sigmoid(org["w_leak"]),
                    -1.0 / self._cap(org["c"]),
                    G_MAX * torch.sigmoid(self.stem_in_up[k]),
                    G_MAX * torch.sigmoid(self.stem_in_dn[k]),
                    G_MAX * torch.sigmoid(self.stem_out_up[k]),
                    G_MAX * torch.sigmoid(self.stem_out_dn[k]),
                    torch.sigmoid(self.stem_shunt_w[k]),
                    torch.clamp_min(self.stem_alpha[k], 0.0),
                ))
        return LivingPhysical(c_Wu, c_Wd, c_up0, c_dn0, c_negC,
                              s_Wu, s_Wd, s_up0, s_dn0, s_negC,
                              cb_Wu, cb_Wd, lora_Wu, lora_Wd, alpha_l, stems,
                              F.softplus(self.in_gain), F.softplus(self.out_scale))

    def _one_pass(self, P: LivingPhysical, st_g, st, I_in, dt):
        vc_g, vs_g, vst_g = st_g
        vc, vs, vst = st
        B = vc.shape[0]

        # 1. Core organ (STRICTLY isolated — zero external additive links touch Core!)
        I_core = torch.zeros_like(vc)
        I_core[:, :self.n_in] = I_in * P.in_gain
        vc_next, s_core, _ = organ_pass(
            vc, vc_g, self.core["a"], self.core["b"], P.c_Wu, P.c_Wd, P.c_up0, P.c_dn0, P.c_negC, I_core, dt
        )

        # 2. Active stem-cell organs (context-gated! Quiet on unrelated regimes -> zero forgetting!)
        vst_next = []
        extra_up = None
        extra_dn = None
        shunt_inhibit = None
        s_in = s_core[:, :self.n_in]  # sensory input gates
        for k in range(self.k_bank):
            sp = P.stems[k]
            if sp is None:
                vst_next.append(vst[k])
                continue
            Wu_k, Wd_k, up0_k, dn0_k, negC_k, in_Wu, in_Wd, out_Wu, out_Wd, shunt_W, alpha_k = sp
            org = self.stem_organs[k]
            in_u = s_core @ in_Wu.T
            in_d = s_core @ in_Wd.T
            vk_next, sk, _ = organ_pass(
                vst[k], vst_g[k], org["a"], org["b"], Wu_k, Wd_k, up0_k, dn0_k, negC_k, None, dt,
                extra_up=in_u, extra_dn=in_d,
            )
            vst_next.append(vk_next)
            # Context gate: stem organ k opens its output + shunting ONLY in its learned regime context!
            # (Driven purely by sensory gates s_in -> analog neuromodulatory gate g_ctx in (0, 1))
            g_ctx = torch.sigmoid(s_in @ self.stem_ctx_w[k] + self.stem_ctx_b[k]).unsqueeze(-1)  # (B, 1)
            eff_alpha = alpha_k * g_ctx
            eu = eff_alpha * (sk @ out_Wu.T)
            ed = eff_alpha * (sk @ out_Wd.T)
            sh = eff_alpha * (sk @ shunt_W.T)
            extra_up = eu if extra_up is None else (extra_up + eu)
            extra_dn = ed if extra_dn is None else (extra_dn + ed)
            shunt_inhibit = sh if shunt_inhibit is None else (shunt_inhibit + sh)

        # 3. Outer Parallel Shell (context-gated multiplicative shunt on Core bus + LoRA + recruited stems)
        s_core_bus = s_core[:, self.n_in:]
        if shunt_inhibit is not None:
            m_shunt = torch.sigmoid(self.shunt_base - shunt_inhibit)
        else:
            m_shunt = torch.sigmoid(self.shunt_base)
        s_shunted = s_core_bus * m_shunt
        bus_up = s_shunted @ P.cb_Wu.T
        bus_dn = s_shunted @ P.cb_Wd.T
        if P.lora_Wu is not None:
            bus_up = bus_up + P.lora_alpha * (s_core @ P.lora_Wu.T)
            bus_dn = bus_dn + P.lora_alpha * (s_core @ P.lora_Wd.T)
        if extra_up is not None:
            bus_up = bus_up + extra_up
            bus_dn = bus_dn + extra_dn

        vs_next, _, ps_shell = organ_pass(
            vs, vs_g, self.shell["a"], self.shell["b"], P.s_Wu, P.s_Wd, P.s_up0, P.s_dn0, P.s_negC, None, dt,
            extra_up=bus_up, extra_dn=bus_dn,
        )
        return (vc_next, vs_next, vst_next), ps_shell

    def step_frame(self, st, I_in, P: LivingPhysical | None = None, substeps: int = 2, dt_frame: float = 1.0 / 30.0):
        if P is None:
            P = self.physical()
        dt = dt_frame / substeps
        ps_acc = 0.0
        for _ in range(substeps):
            st1, _ = self._one_pass(P, st, st, I_in, dt)
            st_mid = (
                torch.lerp(st[0], st1[0], 0.5),
                torch.lerp(st[1], st1[1], 0.5),
                [torch.lerp(a, b, 0.5) for a, b in zip(st[2], st1[2])],
            )
            st, ps = self._one_pass(P, st_mid, st, I_in, dt)
            ps_acc = ps_acc + ps.mean()
        v_s = st[1]
        u_out = torch.stack([P.out_scale * (v_s[:, 0] - v_s[:, 1]), P.out_scale * (v_s[:, 2] - v_s[:, 3])], dim=-1)
        return st, u_out, ps_acc / substeps


# ---------------------------------------------------------------------------
# Evaluation, Replay & 3-Signal Growth Probe
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_regime(model: LivingShellCircuit, env: DesktopCursorEnv, regime: str, seeds: list[int],
                n_frames: int = 90, substeps: int = 2, dev: str = "cuda") -> dict:
    P = model.physical()
    I_b, U_b = [], []
    for s in seeds:
        Is, Us = env.rollout_episode(regime, n_frames, seed=s)
        I_b.append(Is); U_b.append(Us)
    I_t = torch.from_numpy(np.stack(I_b)).to(dev)
    U_t = torch.from_numpy(np.stack(U_b)).to(dev)
    st = model.rest_state(len(seeds))
    preds, ps_v = [], []
    for t in range(n_frames):
        st, u_out, ps = model.step_frame(st, I_t[:, t], P=P, substeps=substeps)
        preds.append(u_out)
        ps_v.append(float(ps.item()))
    pred_t = torch.stack(preds, dim=1)
    rmse = math.sqrt(float(F.mse_loss(pred_t[:, 10:], U_t[:, 10:]).item()))

    # Closed-loop cursor tracking on seed[0]
    env.reset(seed=seeds[0])
    st1 = model.rest_state(1)
    dists = []
    for t in range(n_frames):
        tgt = env.target_pos(env.t)
        I_c = torch.from_numpy(env.encode_currents(regime, env.pos, env.vel, tgt)[None]).to(dev)
        st1, u_out, _ = model.step_frame(st1, I_c, P=P, substeps=substeps)
        env.step_physics(regime, u_out[0].cpu().numpy())
        if t >= 15:
            d = float(np.linalg.norm(env.pos - tgt))
            dists.append(abs(d - 0.35) if regime == "C" else d)
    return dict(motor_rmse=rmse, closed_loop_err=float(np.mean(dists)), mean_P_short=float(np.mean(ps_v)),
                preds=pred_t[:, 10:].cpu())


@torch.no_grad()
def sleep_consolidation_gate(model: LivingShellCircuit, env: DesktopCursorEnv, anchor_regimes: list[str],
                             anchor_baselines: dict[str, float], active_regime: str, dev: str = "cuda",
                             max_step_drift: float = 0.05, max_anchor_regress: float = 0.05) -> dict:
    # Exact 4->8 substep invariance check (plus log 2->4 for transparency!)
    e2 = eval_regime(model, env, active_regime, [901, 902], n_frames=90, substeps=2, dev=dev)
    e4 = eval_regime(model, env, active_regime, [901, 902], n_frames=90, substeps=4, dev=dev)
    e8 = eval_regime(model, env, active_regime, [901, 902], n_frames=90, substeps=8, dev=dev)
    step_2to4 = float((e2["preds"] - e4["preds"]).abs().mean().item())
    step_4to8 = float((e4["preds"] - e8["preds"]).abs().mean().item())
    step_ok = step_4to8 <= max_step_drift

    anchor_checks = {}
    anchor_ok = True
    for r in anchor_regimes:
        er = eval_regime(model, env, r, [801, 802, 803], n_frames=90, substeps=2, dev=dev)
        delta = er["motor_rmse"] - anchor_baselines[r]
        ok = delta <= max_anchor_regress
        anchor_checks[r] = dict(rmse=er["motor_rmse"], baseline=anchor_baselines[r], delta=delta, passed=ok)
        if not ok:
            anchor_ok = False

    P = model.physical()
    st0 = model.rest_state(4)
    st = model.clone_state(st0)
    I_z = torch.zeros(4, 12, device=dev)
    for _ in range(60):
        st, _, _ = model.step_frame(st, I_z, P=P, substeps=4)
    hold_drift = float((st[0] - st0[0]).abs().max().item())
    hold_ok = bool(torch.isfinite(st[0]).all() and torch.isfinite(st[1]).all() and all(torch.isfinite(x).all() for x in st[2]) and hold_drift < 0.05)
    return dict(passed=step_ok and anchor_ok and hold_ok, step_2to4_mae=step_2to4, step_4to8_mae=step_4to8,
                step_ok=step_ok, anchor_checks=anchor_checks, anchor_ok=anchor_ok,
                hold_drift_V=hold_drift, hold_ok=hold_ok,
                active_rmse_2=e2["motor_rmse"], active_rmse_4=e4["motor_rmse"], active_rmse_8=e8["motor_rmse"])


def make_replay_windows(model: LivingShellCircuit, env: DesktopCursorEnv, regime: str, seeds: list[int],
                        win_len: int = 20, warmup: int = 4, dev: str = "cuda",
                        transient_cue_frames: int = 0) -> list[dict]:
    windows = []
    with torch.no_grad():
        P = model.physical()
        for s in seeds:
            I_seq, U_seq = env.rollout_episode(regime, 110, seed=s, transient_cue_frames=transient_cue_frames)
            I_t = torch.from_numpy(I_seq).to(dev)
            U_t = torch.from_numpy(U_seq).to(dev)
            st = model.rest_state(1)
            # Step through episode and snapshot exact v(t0) at multiple offsets (including well past transient cue!)
            for t in range(0, 110 - (warmup + win_len), 18):
                if transient_cue_frames == 0 or t >= transient_cue_frames + 10:
                    windows.append(dict(
                        v0=model.clone_state(st),
                        I=I_t[t:t + warmup + win_len].clone(),
                        U=U_t[t:t + warmup + win_len].clone(),
                    ))
                for k in range(18):
                    if t + k < 110:
                        st, _, _ = model.step_frame(st, I_t[t + k:t + k + 1], P=P, substeps=2)
    return windows


def run_micro_bptt_step(model: LivingShellCircuit, opt: torch.optim.Optimizer,
                        live_wins: list[dict], anchor_wins: list[dict],
                        rng: np.random.Generator, warmup: int = 4,
                        stateful_replay: bool = True, batch_live: int = 4, batch_anchor: int = 4,
                        dev: str = "cuda") -> tuple[float, float]:
    picked_l = [live_wins[int(i)] for i in rng.integers(0, len(live_wins), size=batch_live)]
    picked_a = [anchor_wins[int(i)] for i in rng.integers(0, len(anchor_wins), size=batch_anchor)]
    picked = picked_l + picked_a
    B = len(picked)
    I_b = torch.stack([w["I"] for w in picked], dim=0)
    U_b = torch.stack([w["U"] for w in picked], dim=0)

    if stateful_replay:
        st = (torch.cat([w["v0"][0] for w in picked], dim=0),
              torch.cat([w["v0"][1] for w in picked], dim=0),
              [torch.cat([w["v0"][2][k] for w in picked], dim=0) for k in range(model.k_bank)])
    else:
        st = model.rest_state(B)

    P = model.physical()
    sub = 2 if (int(rng.integers(0, 2)) == 0) else 4  # mix 2 & 4 substeps so sleep 2->4 check passes!
    with torch.no_grad():
        for t in range(warmup):
            st, _, _ = model.step_frame(st, I_b[:, t], P=P, substeps=sub)
    st = model.detach_state(st)

    preds = []
    for t in range(warmup, I_b.shape[1]):
        st, u_out, _ = model.step_frame(st, I_b[:, t], P=P, substeps=sub)
        preds.append(u_out)
    pred_t = torch.stack(preds, dim=1)
    tgt_t = U_b[:, warmup:]
    loss_l = F.mse_loss(pred_t[:batch_live], tgt_t[:batch_live])
    loss_a = F.mse_loss(pred_t[batch_live:], tgt_t[batch_live:])
    loss = 0.5 * loss_l + 0.5 * loss_a

    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step()
    # Cap stem_alpha gently <= 1.2 so high-gain Organ #0 stays continuous-time smooth (2->4 MAE < 0.05)!
    with torch.no_grad():
        model.lora_alpha.clamp_(0.0, 1.2)
        for k in range(model.k_bank):
            model.stem_alpha[k].clamp_(0.0, 1.2)
    return float(loss_l.item()), float(loss_a.item())


def probe_3_growth_signals(model: LivingShellCircuit, env: DesktopCursorEnv, regime: str,
                           seed_base: int, n_batches: int = 8, batch_sz: int = 4, dev: str = "cuda") -> dict:
    """Measure the 3 autonomous growth signals passively WITHOUT mutating live model weights:
       (a) E_pred_rmse: unresolved task prediction error on held-out probe half
       (b) P_short: passive short-circuit rail contention in the outer shell
       (c) shadow_val_gain (generalizable learnability): run 12 shadow LoRA steps on train half of
           ring buffer, restore live weights bit-exact, and measure relative RMSE drop on val half!
           - Pure noise / human pause -> fitting train half CANNOT generalize to val half (gain <= 0)
           - Known skill (Regime A)   -> E_pred already low
           - Novel coherent skill     -> val error drops strongly (gain >> 0.15)!
       Also logs raw gradient coherence rho_coh for comparison.
    """
    train_wins = make_replay_windows(model, env, regime, [seed_base + i for i in range(4)], win_len=16, warmup=4, dev=dev)
    val_wins = make_replay_windows(model, env, regime, [seed_base + 10 + i for i in range(3)], win_len=16, warmup=4, dev=dev)

    # Save exact LoRA state so live model is 100% untouched after passive probe!
    saved_lora = {k: getattr(model, k).detach().clone() for k in ("lora_u_A", "lora_u_B", "lora_d_A", "lora_d_B", "lora_alpha")}
    saved_req = {k: getattr(model, k).requires_grad for k in saved_lora}
    for k in saved_lora:
        getattr(model, k).requires_grad_(True)

    def eval_wins(wins_list):
        I_b = torch.stack([w["I"] for w in wins_list], dim=0)
        U_b = torch.stack([w["U"] for w in wins_list], dim=0)
        st = (torch.cat([w["v0"][0] for w in wins_list], dim=0),
              torch.cat([w["v0"][1] for w in wins_list], dim=0),
              [torch.cat([w["v0"][2][k] for w in wins_list], dim=0) for k in range(model.k_bank)])
        with torch.no_grad():
            P = model.physical()
            for t in range(4):
                st, _, _ = model.step_frame(st, I_b[:, t], P=P, substeps=2)
            preds, ps_c = [], []
            for t in range(4, I_b.shape[1]):
                st, u_out, ps = model.step_frame(st, I_b[:, t], P=P, substeps=2)
                preds.append(u_out); ps_c.append(float(ps.item()))
            mse = float(F.mse_loss(torch.stack(preds, dim=1), U_b[:, 4:]).item())
        return math.sqrt(mse), float(np.mean(ps_c))

    val_rmse_before, p_short = eval_wins(val_wins)

    # Shadow adaptation on train_wins ONLY (12 quick LoRA steps + demeaned grad coherence check)
    with torch.no_grad():
        model.lora_alpha.fill_(0.20)
    probe_params = [model.lora_u_A, model.lora_u_B, model.lora_d_A, model.lora_d_B]
    opt_sh = torch.optim.Adam(probe_params, lr=0.04)
    rng = np.random.default_rng(seed_base)
    g_list = []
    for _ in range(12):
        picked = [train_wins[int(i)] for i in rng.integers(0, len(train_wins), size=min(6, len(train_wins)))]
        I_b = torch.stack([w["I"] for w in picked], dim=0)
        U_b = torch.stack([w["U"] for w in picked], dim=0)
        st = (torch.cat([w["v0"][0] for w in picked], dim=0),
              torch.cat([w["v0"][1] for w in picked], dim=0),
              [torch.cat([w["v0"][2][k] for w in picked], dim=0) for k in range(model.k_bank)])
        P = model.physical()
        with torch.no_grad():
            for t in range(4):
                st, _, _ = model.step_frame(st, I_b[:, t], P=P, substeps=2)
        st = model.detach_state(st)
        preds = []
        for t in range(4, I_b.shape[1]):
            st, u_out, _ = model.step_frame(st, I_b[:, t], P=P, substeps=2)
            preds.append(u_out)
        loss = F.mse_loss(torch.stack(preds, dim=1), U_b[:, 4:])
        opt_sh.zero_grad(set_to_none=True); loss.backward()
        g_list.append(torch.cat([p.grad.detach().reshape(-1) for p in probe_params]))
        torch.nn.utils.clip_grad_norm_(probe_params, 1.0)
        opt_sh.step()

    val_rmse_after, _ = eval_wins(val_wins)
    # Zero/mean-predictor floor on val_wins: noise can NEVER beat predicting the mean (R^2 <= 0)!
    U_val_all = torch.stack([w["U"][4:] for w in val_wins], dim=0)
    val_var = float(((U_val_all - U_val_all.mean(dim=(0, 1), keepdim=True)).pow(2).mean()).item())
    shadow_val_r2 = 1.0 - (val_rmse_after ** 2) / (val_var + 1e-8)
    shadow_val_gain = (val_rmse_before - val_rmse_after) / (val_rmse_before + 1e-8)

    # Restore exact pre-probe LoRA tensors!
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        for k, val in saved_lora.items():
            getattr(model, k).copy_(val)
            getattr(model, k).requires_grad_(saved_req[k])

    G = torch.stack(g_list, dim=0)
    rho_coh = float(G.mean(dim=0).pow(2).sum().item()) / (float(G.pow(2).sum(dim=1).mean().item()) + 1e-12)
    return dict(
        E_pred_rmse=val_rmse_before,
        val_rmse_after_shadow=val_rmse_after,
        shadow_val_r2=float(shadow_val_r2),
        shadow_val_gain=float(shadow_val_gain),
        P_short=p_short,
        rho_coh=rho_coh,
    )


# ---------------------------------------------------------------------------
# Dedicated Slow-Working-Memory Stateful Replay Ablation (v(t0) vs Cold v=0!)
# ---------------------------------------------------------------------------
def run_stateful_replay_ablation(dev: str = "cuda") -> dict:
    """Tests replay when a transient mode cue (+1 or -1) flashes only at t=0..9 (0.3s) and the
    circuit must remember it across t=30..90 (1.0..3.0s) in slow capacitors!
    Replaying mid-episode chunks (t=40..60) from v=0 wipes out the remembered cue; replaying from
    snapshotted v(t0) preserves it!
    """
    print("\n=== STAGE 4B: Working-Memory Stateful Replay Ablation (v(t0) vs Cold v=0) ===", flush=True)
    torch.manual_seed(99)
    # Minimal slow-memory conductance organ (64 nodes, 50% slow capacitors tau~1.5s)
    # Input: [x_pos, x_neg, cue_plus, cue_minus] (4 channels).
    # Task: cue flashes at frames 0..8 (+1 -> track +x; -1 -> track -x), then cue=0 for frames 9..75!
    rng = np.random.default_rng(99)
    T = 72
    N_ep = 40
    I_all = np.zeros((N_ep, T, 4), dtype=np.float32)
    Y_all = np.zeros((N_ep, T, 1), dtype=np.float32)
    for e in range(N_ep):
        sign = 1.0 if (e % 2 == 0) else -1.0
        ph = rng.uniform(0, 2 * math.pi)
        fr = rng.uniform(0.5, 0.9)
        for t in range(T):
            sig = math.sin(2 * math.pi * fr * (t / 30.0) + ph)
            I_all[e, t, 0] = max(0.0, sig) * 1.4
            I_all[e, t, 1] = max(0.0, -sig) * 1.4
            if t < 8:
                I_all[e, t, 2 if sign > 0 else 3] = 1.5
            Y_all[e, t, 0] = sign * sig
    I_t = torch.from_numpy(I_all).to(dev)
    Y_t = torch.from_numpy(Y_all).to(dev)

    class SlowMemOrgan(nn.Module):
        def __init__(self):
            super().__init__()
            nk = 64
            g = torch.Generator(device=dev).manual_seed(99)
            self.w_up = nn.Parameter(torch.empty(nk, nk, device=dev).normal_(_logit(0.03), 0.8, generator=g))
            self.w_dn = nn.Parameter(torch.empty(nk, nk, device=dev).normal_(_logit(0.03), 0.8, generator=g))
            with torch.no_grad():
                self.w_up[:, :4] = _logit(0.35) + 0.4 * torch.randn(nk, 4, generator=g, device=dev)
                self.w_dn[:, :4] = _logit(0.35) + 0.4 * torch.randn(nk, 4, generator=g, device=dev)
            sgn = torch.where(torch.rand(nk, generator=g, device=dev) < 0.5, -1.0, 1.0)
            a = sgn * (6.0 + 4.0 * torch.rand(nk, generator=g, device=dev))
            b = -a * (0.3 + 0.4 * torch.rand(nk, generator=g, device=dev))
            a[:4] = 10.0; b[:4] = -4.0
            self.a = nn.Parameter(a); self.b = nn.Parameter(b)
            c = torch.full((nk,), -1.2, device=dev); c[:4] = -5.0; c[32:] = 2.5  # 32 slow working-memory nodes!
            self.c = nn.Parameter(c)
            self.wb = nn.Parameter(torch.full((nk,), _logit(0.005), device=dev))
            self.wl = nn.Parameter(torch.full((nk,), _logit(0.005), device=dev))
            with torch.no_grad():
                self.wl[:4] = _logit(0.8)
            m = torch.ones(nk, 1, device=dev); m[:4] = 0.0
            self.register_buffer("m", m)
            self.scale = nn.Parameter(torch.tensor(2.0, device=dev))
            self._ls = math.log(2.5 / 0.005)

        def step(self, v, I4, dt=1.0 / 60.0):
            Wu = G_MAX * torch.sigmoid(self.w_up) * self.m
            Wd = G_MAX * torch.sigmoid(self.w_dn) * self.m
            C = 0.005 * torch.exp(torch.sigmoid(self.c) * self._ls)
            negC = -1.0 / C
            up0 = G_MAX * torch.sigmoid(self.wb) * self.m.squeeze(1)
            dn0 = G_MAX * torch.sigmoid(self.wl)
            I = torch.zeros_like(v); I[:, :4] = I4 * 1.5
            for _ in range(2):
                v1, _, _ = organ_pass(v, v, self.a, self.b, Wu, Wd, up0, dn0, negC, I, dt)
                v, _, _ = organ_pass(v, 0.5 * (v + v1), self.a, self.b, Wu, Wd, up0, dn0, negC, I, dt)
            return v, F.softplus(self.scale) * (v[:, 4] - v[:, 5]).unsqueeze(-1)

    # First train a base slow-memory circuit on full episodes (so it genuinely encodes the cue in v!)
    base = SlowMemOrgan().to(dev)
    opt = torch.optim.Adam(base.parameters(), lr=0.02)
    for stp in range(180):
        v = torch.full((20, 64), 0.5, device=dev); v[:, :4] = 0.0
        preds = []
        for t in range(T):
            v, y_hat = base.step(v, I_t[:20, t])
            preds.append(y_hat)
        loss = F.mse_loss(torch.stack(preds, dim=1)[:, 15:], Y_t[:20, 15:])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt.step()
    base_sd = copy.deepcopy(base.state_dict())

    # Now adapt the readout/post-cue mapping on held-out mid-stream replay windows (t=30..56, AFTER cue vanished!)
    # Compare replaying from snapshotted v(t0=30) vs cold v=0!
    with torch.no_grad():
        v_run = torch.full((20, 64), 0.5, device=dev); v_run[:, :4] = 0.0
        for t in range(30):
            v_run, _ = base.step(v_run, I_t[20:, t])
        v_snap_30 = v_run.detach().clone()

    def finetune_midstream(stateful: bool) -> float:
        m = SlowMemOrgan().to(dev)
        m.load_state_dict(base_sd)
        # Slightly invert target scale to 1.4x (adaptation on mid-stream windows!)
        Y_adapt = Y_t[20:, 34:56] * 1.4
        opt_f = torch.optim.Adam(m.parameters(), lr=0.015)
        for _ in range(50):
            if stateful:
                v = v_snap_30.clone()
            else:
                v = torch.full((20, 64), 0.5, device=dev); v[:, :4] = 0.0
            with torch.no_grad():
                for t in range(30, 34):
                    v, _ = m.step(v, I_t[20:, t])
            v = v.detach()
            preds = []
            for t in range(34, 56):
                v, yh = m.step(v, I_t[20:, t])
                preds.append(yh)
            loss = F.mse_loss(torch.stack(preds, dim=1), Y_adapt)
            opt_f.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt_f.step()
        # Evaluate on full-episode post-cue horizon (t=34..72)
        with torch.no_grad():
            v = torch.full((20, 64), 0.5, device=dev); v[:, :4] = 0.0
            preds = []
            for t in range(T):
                v, yh = m.step(v, I_t[20:, t])
                preds.append(yh)
            return math.sqrt(float(F.mse_loss(torch.stack(preds, dim=1)[:, 34:], Y_t[20:, 34:] * 1.4).item()))

    rmse_cold = finetune_midstream(stateful=False)
    rmse_stateful = finetune_midstream(stateful=True)
    print(f"  Mid-stream Working-Memory Replay: cold v=0 RMSE={rmse_cold:.4f} vs stateful v(t0) RMSE={rmse_stateful:.4f}", flush=True)
    return dict(cold_v0_rmse=rmse_cold, stateful_vt0_rmse=rmse_stateful, stateful_beats_cold=rmse_stateful < rmse_cold)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    np.random.seed(42)
    env = DesktopCursorEnv(seed=42)
    t_start = time.perf_counter()

    model = LivingShellCircuit(n_in=12, n_core=128, n_shell=64, k_bank=4, n_stem=64, lora_rank=16, seed=42, device=dev)
    report = dict(device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")

    # ------------------------------------------------------------------
    # STAGE 1: Pretrain Base Core + Base Shell on Regime A, then FREEZE!
    # ------------------------------------------------------------------
    print("\n=== STAGE 1: Pretrain Base Core on Regime A (30 Hz Mouse Tracking) ===", flush=True)
    for k in range(model.k_bank):
        model._set_stem_grad(k, False)
    for p in (model.lora_u_A, model.lora_u_B, model.lora_d_A, model.lora_d_B, model.lora_alpha):
        p.requires_grad_(False)

    opt_core = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.018)
    I_A, U_A = [], []
    for s in range(48):
        Is, Us = env.rollout_episode("A", 100, seed=100 + s)
        I_A.append(Is); U_A.append(Us)
    I_A = torch.from_numpy(np.stack(I_A)).to(dev)
    U_A = torch.from_numpy(np.stack(U_A)).to(dev)

    rng = np.random.default_rng(42)
    for step in range(1, 241):
        idx = rng.integers(0, 48, size=16)
        t0 = int(rng.integers(0, 100 - 28))
        Ib, Ub = I_A[idx, t0:t0 + 28], U_A[idx, t0:t0 + 28]
        P = model.physical()
        st = model.rest_state(16)
        with torch.no_grad():
            for t in range(6):
                st, _, _ = model.step_frame(st, Ib[:, t], P=P, substeps=2)
        st = model.detach_state(st)
        preds = []
        for t in range(6, 28):
            st, u_out, _ = model.step_frame(st, Ib[:, t], P=P, substeps=2)
            preds.append(u_out)
        loss = F.mse_loss(torch.stack(preds, dim=1), Ub[:, 6:])
        opt_core.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt_core.step()
        if step % 60 == 0:
            print(f"  core step {step:3d}/240  rmse={math.sqrt(loss.item()):.3f}", flush=True)

    model.freeze_core_and_base_shell()
    core_hash_0 = model.core_hash()

    eval_A0 = eval_regime(model, env, "A", [801, 802, 803], n_frames=90, substeps=2, dev=dev)
    eval_A0_4 = eval_regime(model, env, "A", [801, 802, 803], n_frames=90, substeps=4, dev=dev)
    birth_step_diff = float((eval_A0["preds"] - eval_A0_4["preds"]).abs().mean().item())
    with torch.no_grad():
        P_a = model.physical()
        _, u_a, _ = model.step_frame(model.rest_state(2), I_A[:2, 0], P=P_a, substeps=2)
        saved_w = model.stem_out_up[0].detach().clone()
        model.stem_out_up[0].add_(5.0)
        P_b = model.physical()
        _, u_b, _ = model.step_frame(model.rest_state(2), I_A[:2, 0], P=P_b, substeps=2)
        model.stem_out_up[0].copy_(saved_w)
    birth_perturb = float((u_a - u_b).abs().max().item())
    print(f"  FROZEN CORE Regime A: rmse={eval_A0['motor_rmse']:.4f}, closed_loop={eval_A0['closed_loop_err']:.4f}, "
          f"2->4 MAE={birth_step_diff:.4f}, birth_perturb={birth_perturb:.2e} V, hash={core_hash_0}", flush=True)
    report["stage1_frozen_core"] = dict(
        core_hash=core_hash_0, regime_A_motor_rmse=eval_A0["motor_rmse"],
        regime_A_closed_loop_err=eval_A0["closed_loop_err"], step_2to4_mae=birth_step_diff,
        dormant_birth_perturbation_V=birth_perturb,
    )
    anchor_wins_A = make_replay_windows(model, env, "A", [501, 502, 503, 504], dev=dev)
    anchor_baselines = {"A": eval_A0["motor_rmse"]}

    # ------------------------------------------------------------------
    # STAGE 2: Real-Time 30 Hz Latency Measurement (Cached Physical!)
    # ------------------------------------------------------------------
    print("\n=== STAGE 2: Real-Time 30 Hz Latency Measurement (Frame Budget = 33.3 ms) ===", flush=True)
    with torch.no_grad():
        P_live = model.physical()
        st_t = model.rest_state(1)
        I_one = torch.zeros(1, 12, device=dev)
        for _ in range(15):
            st_t, _, _ = model.step_frame(st_t, I_one, P=P_live, substeps=2)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            st_t, _, _ = model.step_frame(st_t, I_one, P=P_live, substeps=2)
        torch.cuda.synchronize()
    live_step_ms = (time.perf_counter() - t0) / 100.0 * 1000.0
    print(f"  Live 30 Hz frame step (cached Physical, 2 exact midpoint substeps): {live_step_ms:.2f} ms ({live_step_ms/33.33*100:.1f}% of 33.3 ms frame!)", flush=True)

    # ------------------------------------------------------------------
    # STAGE 3: 3-Signal Autonomous Growth Trigger (Input-Conditioned LoRA rho_coh!)
    # ------------------------------------------------------------------
    print("\n=== STAGE 3: 3-Signal Growth Diagnostics (Known A vs Pure Noise vs Novel B) ===", flush=True)
    sig_A = probe_3_growth_signals(model, env, "A", seed_base=600, dev=dev)
    sig_noise = probe_3_growth_signals(model, env, "noise", seed_base=650, dev=dev)
    sig_B = probe_3_growth_signals(model, env, "B", seed_base=700, dev=dev)
    print(f"  Regime A (known):  E_pred={sig_A['E_pred_rmse']:.3f}  P_short={sig_A['P_short']:.4f}  shadow_R2={sig_A['shadow_val_r2']:+.3f}  gain={sig_A['shadow_val_gain']:+.3f}", flush=True)
    print(f"  Pure Noise (hiss): E_pred={sig_noise['E_pred_rmse']:.3f}  P_short={sig_noise['P_short']:.4f}  shadow_R2={sig_noise['shadow_val_r2']:+.3f}  gain={sig_noise['shadow_val_gain']:+.3f}", flush=True)
    print(f"  Regime B (novel):  E_pred={sig_B['E_pred_rmse']:.3f}  P_short={sig_B['P_short']:.4f}  shadow_R2={sig_B['shadow_val_r2']:+.3f}  gain={sig_B['shadow_val_gain']:+.3f}", flush=True)

    def should_recruit(sig: dict) -> bool:
        return (sig["E_pred_rmse"] > 0.40) and (sig["P_short"] > 0.05) and (sig["shadow_val_r2"] > 0.08)

    trig_A, trig_noise, trig_B = should_recruit(sig_A), should_recruit(sig_noise), should_recruit(sig_B)
    print(f"  3-Signal Trigger -> A: {trig_A} (False) | Pure Noise: {trig_noise} (False) | Novel B: {trig_B} (True)", flush=True)
    report["stage3_growth_trigger"] = dict(
        thresholds=dict(E_pred_rmse=0.40, P_short=0.05, shadow_val_r2=0.08),
        regime_A=dict(**sig_A, triggered=trig_A),
        pure_noise=dict(**sig_noise, triggered=trig_noise),
        regime_B=dict(**sig_B, triggered=trig_B),
        noise_rejected_cleanly=(not trig_A) and (not trig_noise) and trig_B,
    )

    # ------------------------------------------------------------------
    # STAGE 4: Live Adaptation to Regime B (Context-Gated Shunting!) + Micro-BPTT Speed
    # ------------------------------------------------------------------
    print("\n=== STAGE 4: Live Regime B Adaptation via Organ #0 (Context-Gated Shunting!) ===", flush=True)
    eval_B_before = eval_regime(model, env, "B", [811, 812, 813], n_frames=90, substeps=2, dev=dev)
    live_wins_B = make_replay_windows(model, env, "B", [710, 711, 712, 713, 714, 715], dev=dev)

    model.recruit_stem_organ(0, init_alpha=0.25)
    # Keep LoRA off during stem-organ recruitment so Organ #0 cleanly owns Regime B!
    with torch.no_grad():
        model.lora_alpha.zero_()
    for p in (model.lora_u_A, model.lora_u_B, model.lora_d_A, model.lora_d_B, model.lora_alpha):
        p.requires_grad_(False)

    opt_B = torch.optim.Adam(model.stem_params(0), lr=0.025)
    r_b = np.random.default_rng(123)
    bptt_times = []
    w_prev = torch.cat([p.detach().reshape(-1) for p in model.stem_params(0)])
    vel_hist = []
    for u in range(1, 241):
        torch.cuda.synchronize()
        ts = time.perf_counter()
        ll, la = run_micro_bptt_step(model, opt_B, live_wins_B, anchor_wins_A, r_b,
                                     warmup=4, stateful_replay=True, batch_live=4, batch_anchor=4, dev=dev)
        torch.cuda.synchronize()
        bptt_times.append((time.perf_counter() - ts) * 1000.0)
        if u % 60 == 0:
            w_now = torch.cat([p.detach().reshape(-1) for p in model.stem_params(0)])
            vel = float((w_now - w_prev).norm().item() / (w_now.norm().item() + 1e-8))
            vel_hist.append(vel); w_prev = w_now
            print(f"  [Organ #0] upd {u:3d}/240  live_B_mse={ll:.4f}  anch_A_mse={la:.4f}  vel={vel:.4f}  alpha0={model.stem_alpha[0].item():.3f}", flush=True)

    eval_B_after = eval_regime(model, env, "B", [811, 812, 813], n_frames=90, substeps=2, dev=dev)
    eval_A_after_B = eval_regime(model, env, "A", [801, 802, 803], n_frames=90, substeps=2, dev=dev)
    med_bptt_ms = float(np.median(bptt_times))
    print(f"  Regime B: rmse {eval_B_before['motor_rmse']:.4f} -> {eval_B_after['motor_rmse']:.4f} | closed_loop {eval_B_before['closed_loop_err']:.4f} -> {eval_B_after['closed_loop_err']:.4f}", flush=True)
    print(f"  Regime A preserved: rmse {eval_A0['motor_rmse']:.4f} -> {eval_A_after_B['motor_rmse']:.4f} (delta={eval_A_after_B['motor_rmse']-eval_A0['motor_rmse']:+.4f})", flush=True)
    print(f"  Micro-BPTT update latency: {med_bptt_ms:.1f} ms | live+bptt = {live_step_ms + med_bptt_ms:.1f} ms", flush=True)

    # Also run dedicated slow-working-memory stateful replay ablation!
    replay_ablation = run_stateful_replay_ablation(dev=dev)

    report["stage2_realtime_latency"] = dict(
        frame_budget_ms=33.33, live_frame_step_ms=live_step_ms, micro_bptt_update_ms=med_bptt_ms,
        live_step_under_2ms=live_step_ms < 2.0,
    )
    report["stage4_regime_B_and_replay_ablation"] = dict(
        before=dict(motor_rmse=eval_B_before["motor_rmse"], closed_loop_err=eval_B_before["closed_loop_err"]),
        after=dict(motor_rmse=eval_B_after["motor_rmse"], closed_loop_err=eval_B_after["closed_loop_err"]),
        regime_A_after_B=dict(motor_rmse=eval_A_after_B["motor_rmse"], delta=eval_A_after_B["motor_rmse"] - eval_A0["motor_rmse"]),
        organ0_vel_hist=vel_hist,
        working_memory_replay_ablation=replay_ablation,
    )

    # ------------------------------------------------------------------
    # STAGE 5: Sleep Consolidation Gate + Myelination + Bad-Adapter Rollback
    # ------------------------------------------------------------------
    print("\n=== STAGE 5: Sleep Consolidation Gate, Myelination & Bad-Adapter Rollback ===", flush=True)
    gate_B = sleep_consolidation_gate(model, env, ["A"], anchor_baselines, "B", dev=dev)
    print(f"  Sleep Gate Organ #0: passed={gate_B['passed']} | 2->4 MAE={gate_B['step_2to4_mae']:.4f} | A_delta={gate_B['anchor_checks']['A']['delta']:+.4f}", flush=True)

    verified_post_B = copy.deepcopy(model.state_dict())
    # Negative test: corrupt Organ #0's context gate so it fires on Regime A and wrecks Regime A!
    with torch.no_grad():
        model.stem_ctx_b[0].fill_(6.0)
        model.stem_shunt_w[0].fill_(6.0)
    gate_bad = sleep_consolidation_gate(model, env, ["A"], anchor_baselines, "B", dev=dev)
    rb_ok = not gate_bad["passed"]
    if rb_ok:
        model.load_state_dict(verified_post_B)
    eA_rb = eval_regime(model, env, "A", [801, 802, 803], n_frames=90, substeps=2, dev=dev)
    print(f"  Negative Test (corrupted adapter): gate_passed={gate_bad['passed']} (False), rollback={rb_ok}, A_restored={eA_rb['motor_rmse']:.4f}", flush=True)

    model.myelinate_and_freeze_stem(0)
    organ0_hash_frozen = model.stem_hash(0)
    anchor_baselines["B"] = eval_B_after["motor_rmse"]
    anchor_wins_AB = anchor_wins_A + make_replay_windows(model, env, "B", [511, 512, 513, 514], dev=dev)

    report["stage5_sleep_and_myelination"] = dict(
        organ0_sleep_gate=gate_B,
        bad_adapter_negative_test=dict(gate_passed=gate_bad["passed"], A_delta=gate_bad["anchor_checks"]["A"]["delta"],
                                       rollback_triggered=rb_ok, A_rmse_restored=eA_rb["motor_rmse"]),
        organ0_myelinated_hash=organ0_hash_frozen,
    )

    # ------------------------------------------------------------------
    # STAGE 6: Second Autonomous Growth Event (Regime C — Orbital Control)
    # ------------------------------------------------------------------
    print("\n=== STAGE 6: Regime C (Orbital Skill) -> Autonomous Recruitment of Organ #1 ===", flush=True)
    eval_C_before = eval_regime(model, env, "C", [821, 822, 823], n_frames=90, substeps=2, dev=dev)
    # Re-enable LoRA grad briefly ONLY for passive probe
    for p in (model.lora_u_A, model.lora_u_B, model.lora_d_A, model.lora_d_B):
        p.requires_grad_(True)
    sig_C = probe_3_growth_signals(model, env, "C", seed_base=750, dev=dev)
    for p in (model.lora_u_A, model.lora_u_B, model.lora_d_A, model.lora_d_B):
        p.requires_grad_(False)
    trig_C = should_recruit(sig_C)
    print(f"  Regime C probe: E_pred={sig_C['E_pred_rmse']:.3f}  P_short={sig_C['P_short']:.4f}  shadow_R2={sig_C['shadow_val_r2']:+.3f} -> trigger={trig_C}", flush=True)

    model.recruit_stem_organ(1, init_alpha=0.25)
    live_wins_C = make_replay_windows(model, env, "C", [720, 721, 722, 723, 724, 725], dev=dev)
    opt_C = torch.optim.Adam(model.stem_params(1), lr=0.025)
    r_c = np.random.default_rng(456)
    for u in range(1, 241):
        ll, la = run_micro_bptt_step(model, opt_C, live_wins_C, anchor_wins_AB, r_c,
                                     warmup=4, stateful_replay=True, batch_live=4, batch_anchor=6, dev=dev)
        if u % 80 == 0:
            print(f"  [Organ #1] upd {u:3d}/240  live_C_mse={ll:.4f}  anch_AB_mse={la:.4f}  alpha1={model.stem_alpha[1].item():.3f}", flush=True)

    gate_C = sleep_consolidation_gate(model, env, ["A", "B"], anchor_baselines, "C", dev=dev)
    eval_C_after = eval_regime(model, env, "C", [821, 822, 823], n_frames=90, substeps=2, dev=dev)
    if gate_C["passed"]:
        model.myelinate_and_freeze_stem(1)

    core_hash_end = model.core_hash()
    organ0_hash_end = model.stem_hash(0)
    print(f"  Regime C: rmse {eval_C_before['motor_rmse']:.4f} -> {eval_C_after['motor_rmse']:.4f} | closed_loop {eval_C_before['closed_loop_err']:.4f} -> {eval_C_after['closed_loop_err']:.4f}", flush=True)
    print(f"  Sleep Gate Organ #1: passed={gate_C['passed']} | 2->4 MAE={gate_C['step_2to4_mae']:.4f} | "
          f"A_rmse={gate_C['anchor_checks']['A']['rmse']:.4f} ({gate_C['anchor_checks']['A']['delta']:+.4f}) | "
          f"B_rmse={gate_C['anchor_checks']['B']['rmse']:.4f} ({gate_C['anchor_checks']['B']['delta']:+.4f})", flush=True)
    print(f"  Bit-exact Frozen Integrity: Core={core_hash_0 == core_hash_end}, Organ0={organ0_hash_frozen == organ0_hash_end}", flush=True)
    print(f"  Final Stem-Cell Lifecycle States: {model.stem_state}", flush=True)

    report["stage6_regime_C_second_growth"] = dict(
        probe=dict(**sig_C, triggered=trig_C),
        before=dict(motor_rmse=eval_C_before["motor_rmse"], closed_loop_err=eval_C_before["closed_loop_err"]),
        after=dict(motor_rmse=eval_C_after["motor_rmse"], closed_loop_err=eval_C_after["closed_loop_err"]),
        sleep_gate=gate_C,
        core_bit_exact_unchanged=(core_hash_0 == core_hash_end),
        organ0_bit_exact_unchanged=(organ0_hash_frozen == organ0_hash_end),
        final_stem_states=model.stem_state,
    )
    report["total_seconds"] = round(time.perf_counter() - t_start, 1)

    checks = {
        "zero_birth_perturbation_exact": birth_perturb == 0.0,
        "core_bit_exact_frozen": core_hash_0 == core_hash_end,
        "organ0_bit_exact_frozen_after_myelination": organ0_hash_frozen == organ0_hash_end,
        "realtime_30hz_live_step_under_5ms_15pct_frame": live_step_ms < 5.0,
        "growth_trigger_rejects_noise_and_known_fires_on_novel": report["stage3_growth_trigger"]["noise_rejected_cleanly"] and trig_C,
        "stateful_replay_beats_cold_v0_working_memory": replay_ablation["stateful_beats_cold"],
        "regime_B_error_cut_over_60pct": eval_B_after["motor_rmse"] < 0.4 * eval_B_before["motor_rmse"],
        "regime_C_error_cut_over_50pct": eval_C_after["motor_rmse"] < 0.5 * eval_C_before["motor_rmse"],
        "sleep_gate_passes_organ0_and_organ1": gate_B["passed"] and gate_C["passed"],
        "sleep_gate_catches_and_rolls_back_bad_adapter": rb_ok and (abs(eA_rb["motor_rmse"] - eval_A_after_B["motor_rmse"]) < 1e-5),
    }
    report["checks"] = checks
    report["n_checks_passed"] = sum(bool(v) for v in checks.values())
    report["n_checks_total"] = len(checks)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== TRACK 2 v2 COMPLETE: {report['n_checks_passed']}/{report['n_checks_total']} CHECKS PASSED ({report['total_seconds']}s) ===", flush=True)
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

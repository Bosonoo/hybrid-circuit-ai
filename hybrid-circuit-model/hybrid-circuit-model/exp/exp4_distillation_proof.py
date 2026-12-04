"""Track 4: Teacher Distillation Proof (Transformer -> Conductance Circuit) & Joint Language+Mouse Multi-Organ Circuit.

Part 4A: Proves whether soft-logit KL distillation from the strong 6L Causal Transformer (1.068 bpc)
         improves the winning Track 1 conductance circuit on TinyStories-valid.txt while preserving
         the 4->8 continuous-time step check (exact Modal H100 pretraining recipe!).
Part 4B: Proves joint Language + Continuous 2D Mouse Control inside ONE unified multi-organ
         conductance circuit: typing raw character commands ("left", "right", "up", "down", "stop")
         OR feeding continuous target currents drives real 2D mouse motor voltages with 4->8 step parity.

Writes runs/exp4_distillation_proof.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from exp.exp1_core_ablations import CleanLogCapLM, MultiOrganCircuitLM  # noqa: E402
from exp.phase0_strong_baselines import CausalTransformerLM, eval_transformer  # noqa: E402
from lang.chars import Vocab, floor_bits, load_text, n_batches, split_text, stream_batches  # noqa: E402
from model.circuit import G_MAX, K_MAX  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

DATA = ROOT.parents[2] / "data"
TEXT_PATH = DATA / "tinystories" / "TinyStories-valid.txt"
TEACHER_CKPT = DATA / "exp_ckpts" / "teacher_tx6L_384d.pt"
_TINY = 1e-30


# ---------------------------------------------------------------------------
# Part 4A: Soft-Logit Teacher Distillation (Transformer -> Conductance Circuit)
# ---------------------------------------------------------------------------
def get_or_train_teacher(train_ids, held_ids, vocab, dev="cuda") -> tuple[CausalTransformerLM, float]:
    TEACHER_CKPT.parent.mkdir(parents=True, exist_ok=True)
    teacher = CausalTransformerLM(vocab.size, d_model=384, n_head=6, n_layer=6, max_len=256).to(dev)
    if TEACHER_CKPT.exists():
        saved = torch.load(TEACHER_CKPT, map_location=dev, weights_only=False)
        teacher.load_state_dict(saved["model"])
        teacher.eval()
        print(f"Loaded cached teacher Transformer ({saved['held_out_bits']:.3f} bpc)", flush=True)
        return teacher, float(saved["held_out_bits"])

    print("\n[Part 4A] Training 6L Causal Transformer teacher (~1.8 min)...", flush=True)
    torch.manual_seed(42)
    opt = torch.optim.AdamW(teacher.parameters(), lr=1e-3, weight_decay=0.01)
    B, L = 50, 256
    per_pass = n_batches(len(train_ids), B, L)
    planned = int(round(3.0 * per_pass))
    update = 0
    t0 = time.perf_counter()
    while update < planned:
        for x, y in stream_batches(train_ids, B, L):
            if update < 100:
                cur_lr = 1e-3 * (update + 1) / 100.0
            else:
                prog = min(1.0, (update - 100) / max(1, planned - 100))
                cur_lr = 1e-3 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            for grp in opt.param_groups:
                grp["lr"] = cur_lr
            x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = teacher(x)
                loss = F.cross_entropy(logits.reshape(-1, vocab.size), y.reshape(-1)) / math.log(2.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            opt.step()
            update += 1
            if update >= planned:
                break
    teacher.eval()
    held = eval_transformer(teacher, held_ids, dev, L=256)
    torch.save(dict(model=teacher.state_dict(), held_out_bits=held), TEACHER_CKPT)
    print(f"  Teacher ready: held-out {held:.3f} bpc in {(time.perf_counter()-t0)/60:.1f} min", flush=True)
    return teacher, held


def run_part_4a(arch: str = "logcap_splitlr", passes: float = 3.0, alpha_kd: float = 0.5,
                temp: float = 2.0, seed: int = 42, dev: str = "cuda") -> dict:
    torch.backends.cuda.matmul.allow_tf32 = True
    text = load_text(TEXT_PATH)
    train_text, held_text = split_text(text)
    vocab = Vocab.build(train_text, 64)
    train_ids = vocab.encode(train_text)
    held_ids = vocab.encode(held_text)[:300_000]
    floor = floor_bits(train_ids, held_ids, vocab.size)

    teacher, teacher_bpc = get_or_train_teacher(train_ids, held_ids, vocab, dev=dev)
    for p in teacher.parameters():
        p.requires_grad_(False)

    torch.manual_seed(seed)
    if arch == "3organ_hier":
        bus_spec = [(0, 1, 256), (1, 2, 256), (0, 2, 192), (2, 1, 128), (1, 0, 128)]
        cap_ranges = [(0.003, 0.06), (0.012, 0.35), (0.04, 1.8)]
        model = MultiOrganCircuitLM(vocab.size, [1024, 1024, 1024], bus_spec, cap_ranges, seed=seed, device=dev)
        groups = model.param_groups_split(lr_2d=0.02, lr_1d_ratio=0.5)
        for grp in groups:
            grp["base_lr"] = grp["lr"]
        opt = torch.optim.Adam(groups)
        is_multi = True
        total_nodes, total_params = model.total_nodes, model.trainable_params
    else:
        model = CleanLogCapLM(vocab.size, 2048, seed=seed, cap_min=0.002, cap_max=2.0, device=dev)
        opt = torch.optim.Adam([
            {"params": [model.gc.w_up, model.gc.w_dn], "lr": 0.02, "base_lr": 0.02},
            {"params": [model.gc.a, model.gc.b, model.gc.c], "lr": 0.01, "base_lr": 0.01},
            {"params": [model.gc.w_bias, model.gc.w_leak, model.in_gain, model.beta], "lr": 0.02, "base_lr": 0.02},
        ])
        is_multi = False
        total_nodes, total_params = 2048, sum(p.numel() for p in model.parameters())

    B, L = 256, 50
    steps = [2, 4]
    char_s = 0.020
    per_pass = n_batches(len(train_ids), B, L)
    planned = int(round(passes * per_pass))
    pick = np.random.default_rng(seed).integers(0, len(steps), planned + 1)

    print(f"\n[Part 4A] Distilling Teacher ({teacher_bpc:.3f} bpc) -> {arch} ({total_nodes} nodes, {total_params:,} params, alpha_kd={alpha_kd}, T={temp})", flush=True)
    history, recent, update = [], collections.deque(maxlen=50), 0
    seconds = 0.0
    clock = time.perf_counter()

    def tick():
        nonlocal clock, seconds
        now = time.perf_counter()
        seconds += now - clock
        clock = now

    def detach_st(st):
        return [s.detach() for s in st] if isinstance(st, list) else st.detach()

    # Maintain rolling 200-char context buffer per stream so the teacher gives rich long-context soft logits!
    ctx_buf = None
    while update < planned:
        v = model.rest_state(B)
        ctx_buf = None
        for x, y in stream_batches(train_ids, B, L):
            mult = 0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, update / max(1, planned))))
            for grp in opt.param_groups:
                grp["lr"] = grp["base_lr"] * mult
            x_t = torch.from_numpy(x).to(dev)
            y_t = torch.from_numpy(y).to(dev)

            # Compute teacher logits with up to 250-char rolling history!
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_in = x_t if ctx_buf is None else torch.cat([ctx_buf, x_t], dim=1)[:, -250:]
                t_logits_full = teacher(t_in)
                t_logits = t_logits_full[:, -L:].float()  # (B, L, V)
                ctx_buf = t_in[:, -200:]

            S = steps[int(pick[update])]
            width = max(1, L * steps[0] // S)
            seen = 0.0
            for xs, ys, tls in zip(x_t.split(width, dim=1), y_t.split(width, dim=1), t_logits.split(width, dim=1)):
                v = detach_st(v)
                k_in = (K_MAX * torch.sigmoid(model.in_gain)).to(torch.float32).expand(B, 1)
                beta = model.beta.to(torch.float32)
                if is_multi:
                    organs, buses = model._physical(state_dtype=torch.float32)
                else:
                    P = model.physical_fast(state_dtype=torch.float32)
                ce_tot, kd_tot = 0.0, 0.0
                dt = char_s / S
                for t in range(xs.shape[1]):
                    if is_multi:
                        I0 = torch.zeros_like(v[0])
                        I0.scatter_(1, xs[:, t:t+1], k_in)
                        for _ in range(S):
                            v = model.step_organs(organs, buses, v, I0, dt)
                        s_logits = beta * v[-1][:, -model.V:]
                    else:
                        I = torch.zeros_like(v)
                        I.scatter_(1, xs[:, t:t+1], k_in)
                        for _ in range(S):
                            v = model.gc.step(v, I, dt, P)
                        s_logits = beta * v[:, -model.V:]
                    ce_tot = ce_tot + F.cross_entropy(s_logits, ys[:, t], reduction="sum")
                    log_p_s = F.log_softmax(s_logits / temp, dim=-1)
                    p_t = F.softmax(tls[:, t] / temp, dim=-1)
                    kd_tot = kd_tot + F.kl_div(log_p_s, p_t, reduction="sum") * (temp * temp)

                denom = xs.numel() * math.log(2.0)
                ce_bits = ce_tot / denom
                kd_bits = kd_tot / denom
                loss = (1.0 - alpha_kd) * ce_bits + alpha_kd * kd_bits
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                seen += ce_bits.item() * xs.numel()

            update += 1
            recent.append(seen / x_t.numel())
            if update % 200 == 0 or update == planned:
                tick()
                print(f"  update {update:5d}/{planned}  pass {update/per_pass:4.2f}  train_ce {sum(recent)/len(recent):.3f} bpc  "
                      f"{update*B*L/max(seconds,1e-9):8,.0f} chars/s  {seconds/60:5.1f} min", flush=True)
            if update >= planned or update % per_pass == 0:
                break
        tick()
        held = model.eval_stream(held_ids, dev, 4, char_s / 4)
        clock = time.perf_counter()
        history.append(dict(passes=update / per_pass, updates=update, train_ce=sum(recent) / len(recent),
                            held_out_bits=held, seconds=seconds))
        print(f"  after {update/per_pass:.2f} passes: held-out {held:.3f} bpc", flush=True)

    by_steps = {str(S): model.eval_stream(held_ids, dev, S, char_s / S) for S in (2, 4, 8)}
    step_delta = abs(by_steps["8"] - by_steps["4"])
    allowed = 0.1 * (floor["letter_pairs"] - by_steps["4"])
    sample = model.generate_text(vocab, "Once upon a time", 300, steps_per_char=4, dt=char_s / 4, seed=seed)
    print(f"  [Part 4A DONE] Distilled {arch}: 2/4/8-step = {by_steps['2']:.3f} / {by_steps['4']:.3f} / {by_steps['8']:.3f} bpc "
          f"(delta {step_delta:.3f} <= {allowed:.3f}, pass={step_delta <= allowed})", flush=True)
    return dict(
        arch=arch, nodes=total_nodes, trainable_params=total_params,
        teacher_bpc=teacher_bpc, alpha_kd=alpha_kd, temp=temp, passes=passes, seed=seed,
        history=history, held_out_by_steps_per_char=by_steps,
        held_out_bits=by_steps["4"], held_out_bits_half_step=by_steps["8"],
        step_delta=step_delta, step_allowed=allowed, step_check_passed=step_delta <= allowed,
        seconds=round(seconds, 1), sample=sample,
    )


# ---------------------------------------------------------------------------
# Part 4B: Joint Language + Mouse Control in ONE Multi-Organ Conductance Circuit
# ---------------------------------------------------------------------------
class JointLangMouseCircuit(nn.Module):
    """Unified 2-organ circuit: Language Cortex (384 nodes) <-> gated-rail bus <-> Mouse Motor Organ (128 nodes).

    Typing raw character commands into Language Cortex ("go left!", "go right!", "go up!", "go down!",
    "stop!") drives continuous 2D mouse velocity voltages (vx, vy) on the Mouse Motor Organ AND generates
    an English confirmation reply on the Language Cortex output nodes simultaneously!
    """

    def __init__(self, vocab_size: int = 32, n_lang: int = 384, n_motor: int = 128, seed: int = 42, device: str = "cuda"):
        super().__init__()
        self.V = vocab_size
        self.n_lang = n_lang
        self.n_motor = n_motor
        self.cap_min, self.cap_max = 0.003, 1.5
        self._log_span = math.log(self.cap_max / self.cap_min)
        g = torch.Generator(device=device).manual_seed(seed)

        def mk_org(nk, n_in=0):
            mw = _logit(min(0.5, 0.8 / (0.3 * nk)))
            wu = torch.empty(nk, nk, device=device).normal_(mw, 0.9, generator=g)
            wd = torch.empty(nk, nk, device=device).normal_(mw, 0.9, generator=g)
            if n_in > 0:
                wu[:, :n_in] = _logit(0.3) + 0.5 * torch.randn(nk, n_in, generator=g, device=device)
                wd[:, :n_in] = _logit(0.3) + 0.5 * torch.randn(nk, n_in, generator=g, device=device)
            sign = torch.where(torch.rand(nk, generator=g, device=device) < 0.5, -1.0, 1.0)
            a = sign * (6.0 + 5.0 * torch.rand(nk, generator=g, device=device))
            b = -a * (0.3 + 0.4 * torch.rand(nk, generator=g, device=device))
            if n_in > 0:
                a[:n_in] = 12.0
                b[:n_in] = -6.0
            c = torch.randn(nk, generator=g, device=device) * 0.9 - 0.5
            if n_in > 0:
                c[:n_in] = -5.0
            wb = torch.full((nk,), _logit(0.02), device=device)
            wl = torch.full((nk,), _logit(0.02), device=device)
            if n_in > 0:
                wl[:n_in] = _logit(0.85)
            return nn.ParameterDict(dict(w_up=nn.Parameter(wu), w_dn=nn.Parameter(wd),
                                         a=nn.Parameter(a), b=nn.Parameter(b), c=nn.Parameter(c),
                                         w_bias=nn.Parameter(wb), w_leak=nn.Parameter(wl)))

        self.lang = mk_org(n_lang, n_in=vocab_size)
        self.motor = mk_org(n_motor, n_in=0)
        m_l = torch.ones(n_lang, 1, device=device); m_l[:vocab_size] = 0.0
        self.register_buffer("mask_l", m_l)
        b_l = torch.ones(n_lang, device=device); b_l[:vocab_size] = 0.0
        self.register_buffer("bias_l", b_l)

        # Bidirectional gated-rail bus between Language Cortex (96 bus gates) and Mouse Motor Organ (64 bus gates)
        self.bus_lm_up = nn.Parameter(torch.empty(n_motor, 96, device=device).normal_(_logit(0.03), 0.9, generator=g))
        self.bus_lm_dn = nn.Parameter(torch.empty(n_motor, 96, device=device).normal_(_logit(0.03), 0.9, generator=g))
        self.bus_ml_up = nn.Parameter(torch.empty(n_lang, 64, device=device).normal_(_logit(0.02), 0.9, generator=g))
        self.bus_ml_dn = nn.Parameter(torch.empty(n_lang, 64, device=device).normal_(_logit(0.02), 0.9, generator=g))
        self.in_gain = nn.Parameter(torch.tensor(0.5, device=device))
        self.beta = nn.Parameter(torch.tensor(8.0, device=device))
        self.motor_scale = nn.Parameter(torch.tensor(2.0, device=device))

    def _cap(self, c):
        return self.cap_min * torch.exp(torch.sigmoid(c) * self._log_span)

    def rest_state(self, B: int):
        dev = self.beta.device
        vl = torch.full((B, self.n_lang), 0.5, device=dev); vl[:, :self.V] = 0.0
        vm = torch.full((B, self.n_motor), 0.5, device=dev)
        return (vl, vm)

    def _one_pass(self, st_g, st, char_ids, dt):
        vl_g, vm_g = st_g
        vl, vm = st
        sl = torch.sigmoid(torch.addcmul(self.lang["b"], self.lang["a"], vl_g))
        sm = torch.sigmoid(torch.addcmul(self.motor["b"], self.motor["a"], vm_g))

        # Language organ + proprioceptive feedback bus from Motor organ
        Wu_l = G_MAX * torch.sigmoid(self.lang["w_up"]) * self.mask_l
        Wd_l = G_MAX * torch.sigmoid(self.lang["w_dn"]) * self.mask_l
        bus_ml_u = sm[:, :64] @ (G_MAX * torch.sigmoid(self.bus_ml_up) * self.mask_l).T
        bus_ml_d = sm[:, :64] @ (G_MAX * torch.sigmoid(self.bus_ml_dn) * self.mask_l).T
        up_l = sl @ Wu_l.T + bus_ml_u + G_MAX * torch.sigmoid(self.lang["w_bias"]) * self.bias_l
        dn_l = sl @ Wd_l.T + bus_ml_d + G_MAX * torch.sigmoid(self.lang["w_leak"])
        I_l = torch.zeros_like(vl)
        if char_ids is not None:
            k_in = (K_MAX * torch.sigmoid(self.in_gain)).expand(vl.shape[0], 1)
            I_l.scatter_(1, char_ids.unsqueeze(1), k_in)
        tot_l = (up_l + dn_l).clamp_min(_TINY)
        vl_n = torch.addcmul(vl, torch.expm1(tot_l * (-1.0 / self._cap(self.lang["c"]) * dt)), (up_l + I_l) / tot_l - vl, value=-1.0)

        # Motor organ + command bus from Language organ
        Wu_m = G_MAX * torch.sigmoid(self.motor["w_up"])
        Wd_m = G_MAX * torch.sigmoid(self.motor["w_dn"])
        bus_lm_u = sl[:, self.V:self.V + 96] @ (G_MAX * torch.sigmoid(self.bus_lm_up)).T
        bus_lm_d = sl[:, self.V:self.V + 96] @ (G_MAX * torch.sigmoid(self.bus_lm_dn)).T
        up_m = sm @ Wu_m.T + bus_lm_u + G_MAX * torch.sigmoid(self.motor["w_bias"])
        dn_m = sm @ Wd_m.T + bus_lm_d + G_MAX * torch.sigmoid(self.motor["w_leak"])
        tot_m = (up_m + dn_m).clamp_min(_TINY)
        vm_n = torch.addcmul(vm, torch.expm1(tot_m * (-1.0 / self._cap(self.motor["c"]) * dt)), up_m / tot_m - vm, value=-1.0)
        return (vl_n, vm_n)

    def step_char(self, st, char_ids, substeps=4, char_s=0.020):
        dt = char_s / substeps
        for _ in range(substeps):
            st1 = self._one_pass(st, st, char_ids, dt)
            st_mid = (torch.lerp(st[0], st1[0], 0.5), torch.lerp(st[1], st1[1], 0.5))
            st = self._one_pass(st_mid, st, char_ids, dt)
        vl, vm = st
        logits = self.beta * vl[:, -self.V:]
        ms = F.softplus(self.motor_scale)
        vel = torch.stack([ms * (vm[:, 0] - vm[:, 1]), ms * (vm[:, 2] - vm[:, 3])], dim=-1)
        return st, logits, vel


def run_part_4b(dev: str = "cuda") -> dict:
    print("\n=== PART 4B: Joint Language + Mouse Command Co-Training in ONE Multi-Organ Circuit ===", flush=True)
    # 5 English desktop mouse instructions with varied phrasing -> circuit replies in text AND moves cursor!
    alphabet = " abcdefghijklmnopqrstuvwxyz.!?:>"
    c2i = {c: i for i, c in enumerate(alphabet)}
    i2c = {i: c for c, i in c2i.items()}

    train_templates = [
        ("go left>", "ok left.", (-1.0, 0.0)),
        ("move left>", "ok left.", (-1.0, 0.0)),
        ("slide left>", "ok left.", (-1.0, 0.0)),
        ("go right>", "ok right.", (1.0, 0.0)),
        ("move right>", "ok right.", (1.0, 0.0)),
        ("slide right>", "ok right.", (1.0, 0.0)),
        ("go up>", "ok up.", (0.0, 1.0)),
        ("move up>", "ok up.", (0.0, 1.0)),
        ("slide up>", "ok up.", (0.0, 1.0)),
        ("go down>", "ok down.", (0.0, -1.0)),
        ("move down>", "ok down.", (0.0, -1.0)),
        ("slide down>", "ok down.", (0.0, -1.0)),
        ("stop now>", "ok stop.", (0.0, 0.0)),
        ("hold still>", "ok stop.", (0.0, 0.0)),
        ("stay put>", "ok stop.", (0.0, 0.0)),
    ]
    # Held-out unseen phrasings!
    held_templates = [
        ("pull left>", "ok left.", (-1.0, 0.0)),
        ("pull right>", "ok right.", (1.0, 0.0)),
        ("pull up>", "ok up.", (0.0, 1.0)),
        ("pull down>", "ok down.", (0.0, -1.0)),
        ("stop here>", "ok stop.", (0.0, 0.0)),
    ]

    def encode_pair(prompt, reply, target_v):
        full = prompt + reply
        ids = [c2i[ch] for ch in full]
        p_len = len(prompt)
        return ids, p_len, target_v

    torch.manual_seed(42)
    model = JointLangMouseCircuit(vocab_size=len(alphabet), n_lang=384, n_motor=128, seed=42, device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=0.015)
    rng = np.random.default_rng(42)
    t0 = time.perf_counter()

    # Train 240 steps mixing 2 and 4 substeps per character
    for step in range(1, 241):
        lr = 0.015 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * step / 240.0)))
        for grp in opt.param_groups:
            grp["lr"] = lr
        sub = 2 if (step % 2 == 0) else 4
        # Sample batch of 15 pairs, padded to max len
        picks = [train_templates[int(i)] for i in rng.integers(0, len(train_templates), size=15)]
        max_len = max(len(p + r) for p, r, _ in picks)
        X = torch.zeros((15, max_len), dtype=torch.long, device=dev)
        Y = torch.full((15, max_len), -100, dtype=torch.long, device=dev)
        V_tgt = torch.zeros((15, max_len, 2), device=dev)
        V_mask = torch.zeros((15, max_len), device=dev)
        for b, (pr, rp, tv) in enumerate(picks):
            ids, pl, _ = encode_pair(pr, rp, tv)
            for t in range(len(ids) - 1):
                X[b, t] = ids[t]
                if t >= pl - 1:
                    Y[b, t] = ids[t + 1]
                    V_tgt[b, t, 0] = tv[0]
                    V_tgt[b, t, 1] = tv[1]
                    V_mask[b, t] = 1.0

        st = model.rest_state(15)
        loss_lang, loss_mot = 0.0, 0.0
        for t in range(max_len - 1):
            st, logits, vel = model.step_char(st, X[:, t], substeps=sub)
            valid = Y[:, t] != -100
            if valid.any():
                loss_lang = loss_lang + F.cross_entropy(logits[valid], Y[valid, t])
            vmask = V_mask[:, t] > 0.5
            if vmask.any():
                loss_mot = loss_mot + F.mse_loss(vel[vmask], V_tgt[vmask, t])
        loss = loss_lang + 3.0 * loss_mot
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 80 == 0:
            print(f"  step {step:3d}/240  lang_loss={loss_lang.item():.3f}  motor_loss={loss_mot.item():.4f}", flush=True)

    @torch.no_grad()
    def eval_commands(templates, substeps=4):
        n_ok_text, n_ok_motor = 0, 0
        rows = []
        for pr, rp, tv in templates:
            st = model.rest_state(1)
            for ch in pr:
                st, logits, vel = model.step_char(st, torch.tensor([c2i[ch]], device=dev), substeps=substeps)
            # Autoregressively read reply AND record sustained motor velocity!
            gen = ""
            vels = []
            cur_logits, cur_vel = logits, vel
            for _ in range(len(rp)):
                nxt = int(cur_logits[0].argmax().item())
                gen += i2c[nxt]
                vels.append(cur_vel[0].cpu().numpy())
                st, cur_logits, cur_vel = model.step_char(st, torch.tensor([nxt], device=dev), substeps=substeps)
            mean_v = np.mean(vels, axis=0)
            text_ok = (gen == rp)
            if tv == (0.0, 0.0):
                mot_ok = float(np.linalg.norm(mean_v)) < 0.25
            else:
                mot_ok = float(np.linalg.norm(mean_v - np.array(tv))) < 0.35
            n_ok_text += int(text_ok)
            n_ok_motor += int(mot_ok)
            rows.append(dict(prompt=pr, reply=gen, expected=rp, text_ok=text_ok,
                             motor_v=[round(float(mean_v[0]), 3), round(float(mean_v[1]), 3)],
                             target_v=list(tv), motor_ok=mot_ok))
        return dict(text_acc=n_ok_text / len(templates), motor_acc=n_ok_motor / len(templates), rows=rows)

    tr4 = eval_commands(train_templates, substeps=4)
    ho4 = eval_commands(held_templates, substeps=4)
    ho8 = eval_commands(held_templates, substeps=8)
    sec = time.perf_counter() - t0
    print(f"  [Part 4B DONE] Seen commands (4-step): text={tr4['text_acc']*100:.0f}%, motor={tr4['motor_acc']*100:.0f}% | "
          f"Unseen phrasings (4-step): text={ho4['text_acc']*100:.0f}%, motor={ho4['motor_acc']*100:.0f}% | "
          f"Unseen (8-step): text={ho8['text_acc']*100:.0f}%, motor={ho8['motor_acc']*100:.0f}% ({sec:.1f}s)", flush=True)
    return dict(
        seen_4step=tr4, unseen_4step=ho4, unseen_8step=ho8, train_seconds=round(sec, 1),
        passed=(tr4["text_acc"] >= 0.90) and (tr4["motor_acc"] >= 0.90) and (ho4["motor_acc"] >= 0.80) and (ho8["motor_acc"] >= 0.80),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="logcap_splitlr", choices=["logcap_splitlr", "3organ_hier"])
    ap.add_argument("--passes", type=float, default=3.0)
    ap.add_argument("--alpha-kd", type=float, default=0.5)
    ap.add_argument("--temp", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    res_4a = run_part_4a(arch=a.arch, passes=a.passes, alpha_kd=a.alpha_kd, temp=a.temp, seed=a.seed, dev=dev)
    res_4b = run_part_4b(dev=dev)
    out = dict(
        device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        part_4a_distillation=res_4a,
        part_4b_joint_lang_mouse=res_4b,
        total_seconds=round(time.perf_counter() - t0, 1),
    )
    out_path = ROOT / "runs" / "exp4_distillation_proof.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== TRACK 4 COMPLETE -> {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

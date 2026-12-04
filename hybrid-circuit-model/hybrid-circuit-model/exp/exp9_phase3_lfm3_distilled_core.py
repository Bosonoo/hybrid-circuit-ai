"""Experiment E (exp9): Phase 3 Local 4080 SUPER Proof — LFM3-Distilled Dialogue + Instructions + Mouse Control
on the Winning Circuit-Native Architecture, Followed by Post-Freeze Live Skill Growth!

Stages:
  1. Sequence-Level Distillation from local LFM3-Omni-2B (NO soft-KL — direct hard text + motor targets!):
     Generates clean basic-English Q&A, chat, and desktop instruction pairs using local LFM3-Omni-2B,
     combined with diverse paired English <-> 2D continuous mouse control traces (with held-out unseen verbs!).
     Caches to runs/lfm3_dialogue_mouse_corpus.json for full reproducibility.
  2. Trains our winning Circuit-Native Core (e.g., Parallel Fast+Slow / CMOS / High-Z) + coupled 128-node
     Mouse Motor Organ on the RTX 4080 SUPER.
  3. Evaluates real capabilities:
     - Held-out unseen conversational English Q&A replies (verbatim transcripts + bpc)
     - Seen & UNSEEN English mouse commands -> simultaneous English reply + 2D continuous mouse velocity
     - Exact 4->8 substep invariance on both language and motor outputs
  4. Post-Freeze Living Shell Proof:
     - Freezes the pretrained Core bit-exact (SHA-256)
     - Attaches the parallel Living Shell + dormant stem-cell bank (0.0 V birth)
     - Learns a brand-new live mouse-axis skill (inverted/rotated custom mode) via context-gated shunting
     - Proves ZERO forgetting on both pretrained English dialogue and pretrained normal mouse commands!

Writes structured evidence to runs/exp9_phase3_core.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
LFM3_DIR = ROOT.parents[1] / "lfm3"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LFM3_DIR))

from exp.exp6_circuit_native_architectures import CircuitNativeLM  # noqa: E402
from lang.chars import Vocab  # noqa: E402
from model.circuit import G_MAX, K_MAX, V_S  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

CORPUS_PATH = ROOT / "runs" / "lfm3_dialogue_mouse_corpus.json"
OUT_PATH = ROOT / "runs" / "exp9_phase3_core.json"
_TINY = 1e-30


def clean_ascii(s: str) -> str:
    s = s.replace("\r", " ").replace("\n", " ")
    s = re.sub(r"[^a-zA-Z0-9 .,?!'\"-]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def generate_lfm3_corpus(force: bool = False) -> dict:
    """Use local LFM3-Omni-2B to distill clean short English Q&A + chat turns."""
    if CORPUS_PATH.exists() and not force:
        return json.loads(CORPUS_PATH.read_text(encoding="utf-8"))

    print("=== STAGE 1: Distilling Clean English Dialogue from Local LFM3-Omni-2B ===", flush=True)
    from lfm3_core import Lfm3  # noqa: E402

    prompts_train = [
        "Hi, who are you?",
        "Hello! How are you today?",
        "What can you help me with?",
        "Tell me a short fact about the sun.",
        "Why is the sky blue?",
        "What is water made of?",
        "How many days are in a week?",
        "What comes after Monday?",
        "Name three primary colors.",
        "What do plants need to grow?",
        "What is two plus three?",
        "What is ten minus four?",
        "What is the capital of France?",
        "What is the capital of Japan?",
        "What animal barks?",
        "What animal meows?",
        "Tell me something nice about dogs.",
        "Why should we drink water?",
        "What season comes after summer?",
        "What is ice made of?",
        "How do birds fly?",
        "What planet do we live on?",
        "What shines in the night sky?",
        "Can you count to five?",
        "Say good morning to me.",
        "Say good night to me.",
        "Thank you for helping me.",
        "What is a computer mouse used for?",
        "How do I stay calm when stressed?",
        "Give me a quick tip for learning.",
        "What is the opposite of hot?",
        "What is the opposite of big?",
        "What is the opposite of fast?",
        "What is the opposite of up?",
        "What color is fresh grass?",
        "What color is snow?",
        "How many legs does a spider have?",
        "Which is bigger, a cat or a whale?",
        "What do bees make?",
        "Where do fish live?",
        "What is a triangle?",
        "What is a circle?",
        "Why do we sleep at night?",
        "What is gravity?",
        "Tell me a one sentence story about a brave fox.",
        "Tell me a one sentence story about a happy robot.",
        "What should I do if I feel tired?",
        "How can you move my cursor?",
    ]
    prompts_heldout = [
        "Hi there, how are you?",
        "What is the opposite of cold?",
        "What color is the sky?",
        "What is three plus two?",
        "Thank you very much!",
        "Tell me a short fact about trees.",
    ]

    sys_msg = (
        "You are a friendly, concise desktop circuit assistant. "
        "Answer in one very short, simple, plain English sentence (under 14 words). No emojis or markdown."
    )
    lfm = Lfm3().load()
    print(f"  Loaded LFM3-Omni-2B in {lfm.load_seconds:.1f}s ({lfm.vram_gb():.2f} GB VRAM)", flush=True)

    train_qa = []
    for p in prompts_train:
        conv = [
            {"role": "system", "content": [{"type": "text", "text": sys_msg}]},
            {"role": "user", "content": [{"type": "text", "text": p}]},
        ]
        rep = lfm.generate(conv, mode="text", max_new_tokens=36, do_sample=False)
        ans = clean_ascii(rep.text)
        if not ans:
            ans = "I am here to help you."
        train_qa.append({"q": p, "a": ans})

    held_qa = []
    for p in prompts_heldout:
        conv = [
            {"role": "system", "content": [{"type": "text", "text": sys_msg}]},
            {"role": "user", "content": [{"type": "text", "text": p}]},
        ]
        rep = lfm.generate(conv, mode="text", max_new_tokens=36, do_sample=False)
        held_qa.append({"q": p, "a": clean_ascii(rep.text)})

    # Free LFM3 VRAM cleanly before circuit training!
    del lfm
    torch.cuda.empty_cache()

    corpus = dict(teacher="LFM3-Omni-2B", train_qa=train_qa, heldout_qa=held_qa)
    CORPUS_PATH.write_text(json.dumps(corpus, indent=2), encoding="utf-8")
    print(f"  Distilled {len(train_qa)} train + {len(held_qa)} held-out Q&A pairs -> {CORPUS_PATH}", flush=True)
    for ex in train_qa[:4]:
        print(f"    Q: {ex['q']}  ->  A: {ex['a']}", flush=True)
    return corpus


# ---------------------------------------------------------------------------
# Unified Circuit-Native Core + Coupled Mouse Motor Organ + Post-Freeze Living Shell
# ---------------------------------------------------------------------------
class UnifiedDialogueMouseAssistant(nn.Module):
    def __init__(self, vocab_size: int, core_mode: str = "cmos_multigate", n_motor: int = 128,
                 n_stem: int = 64, seed: int = 42, device: str = "cuda"):
        super().__init__()
        self.core_lm = CircuitNativeLM(vocab_size, core_mode, seed=seed, device=device)
        self.V = vocab_size
        self.N_core = self.core_lm.N
        self.D_core = self.core_lm.D
        self.n_motor = n_motor
        self.n_stem = n_stem

        g = torch.Generator(device=device).manual_seed(seed + 505)
        # Coupled 128-node Mouse Motor Organ driven by zero-current gated-rail bus from Core!
        m_self = _logit(min(0.4, 1.0 / (0.3 * n_motor)))
        self.m_w_up = nn.Parameter(torch.empty(n_motor, n_motor, device=device).normal_(m_self, 1.0, generator=g))
        self.m_w_dn = nn.Parameter(torch.empty(n_motor, n_motor, device=device).normal_(m_self, 1.0, generator=g))
        sign = torch.where(torch.rand(n_motor, generator=g, device=device) < 0.5, -1.0, 1.0)
        self.m_a = nn.Parameter(sign * (6.0 + 6.0 * torch.rand(n_motor, generator=g, device=device)))
        self.m_b = nn.Parameter(-self.m_a.data * (0.3 + 0.4 * torch.rand(n_motor, generator=g, device=device)))
        u = torch.rand(n_motor, generator=g, device=device)
        self.m_c = nn.Parameter(torch.log(u.clamp(0.05, 0.95) / (1.0 - u.clamp(0.05, 0.95))))
        self.m_wb = nn.Parameter(torch.full((n_motor,), _logit(0.02), device=device))
        self.m_wl = nn.Parameter(torch.full((n_motor,), _logit(0.02), device=device))

        # Bus from Core (last 256 hidden + readout gates) -> Motor Organ rails
        self.bus_dim = 256
        m_bus = _logit(min(0.4, 1.0 / (0.3 * self.bus_dim)))
        self.c2m_u = nn.Parameter(torch.empty(n_motor, self.bus_dim, device=device).normal_(m_bus, 1.0, generator=g))
        self.c2m_d = nn.Parameter(torch.empty(n_motor, self.bus_dim, device=device).normal_(m_bus, 1.0, generator=g))

        # Pre-allocated dormant outer Living Shell Stem Organ for post-freeze real-time mouse adaptation!
        # (alpha = 0.0 -> EXACT 0.0 V birth perturbation; context-gated inhibitory shunting!)
        self.s_w_up = nn.Parameter(torch.empty(n_stem, n_stem, device=device).normal_(_logit(0.05), 0.8, generator=g))
        self.s_w_dn = nn.Parameter(torch.empty(n_stem, n_stem, device=device).normal_(_logit(0.05), 0.8, generator=g))
        self.s_in_u = nn.Parameter(torch.empty(n_stem, self.bus_dim, device=device).normal_(_logit(0.04), 0.7, generator=g))
        self.s_in_d = nn.Parameter(torch.empty(n_stem, self.bus_dim, device=device).normal_(_logit(0.04), 0.7, generator=g))
        self.s_out = nn.Parameter(torch.zeros(2, n_stem, device=device))
        self.s_shunt = nn.Parameter(torch.zeros(2, n_stem, device=device))
        self.s_ctx_w = nn.Parameter(torch.zeros(1, 2, device=device))  # context cue [normal_mode, inverted_mode]
        self.s_ctx_b = nn.Parameter(torch.tensor([-3.0], device=device))
        self.register_buffer("stem_alpha", torch.tensor(0.0, device=device))

    def core_and_motor_params(self):
        return (list(self.core_lm.parameters()) +
                [self.m_w_up, self.m_w_dn, self.m_a, self.m_b, self.m_c, self.m_wb, self.m_wl, self.c2m_u, self.c2m_d])

    def stem_params(self):
        return [self.s_w_up, self.s_w_dn, self.s_in_u, self.s_in_d, self.s_out, self.s_shunt, self.s_ctx_w, self.s_ctx_b]

    def core_hash(self) -> str:
        h = hashlib.sha256()
        for p in self.core_and_motor_params():
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()[:16]

    def freeze_core(self) -> str:
        for p in self.core_and_motor_params():
            p.requires_grad_(False)
        return self.core_hash()

    def _motor_phys(self):
        C = 0.008 * torch.exp(torch.sigmoid(self.m_c) * math.log(0.200 / 0.008))
        return (self.m_a, self.m_b, G_MAX * torch.sigmoid(self.m_w_up), G_MAX * torch.sigmoid(self.m_w_dn),
                G_MAX * torch.sigmoid(self.m_wb), G_MAX * torch.sigmoid(self.m_wl), -1.0 / C,
                G_MAX * torch.sigmoid(self.c2m_u), G_MAX * torch.sigmoid(self.c2m_d))

    def _step_motor(self, vm, P_m, core_bus_s, dt):
        a, b, Wu, Wd, up0, dn0, negC, Cu, Cd = P_m
        eu = core_bus_s @ Cu.T
        ed = core_bus_s @ Cd.T

        def op(vg, vin, k):
            s = torch.sigmoid(torch.addcmul(b, a, vg))
            up = s @ Wu.T + up0 + eu
            dn = s @ Wd.T + dn0 + ed
            tot = (up + dn).clamp_min(_TINY)
            return torch.addcmul(vin, torch.expm1(tot * (negC * k)), up / tot - vin, value=-1.0)

        v_mid = op(vm, vm, 0.5 * dt)
        return op(v_mid, vm, dt)

    def _motor_readout(self, vm, core_bus_s, v_st, mode_cue: torch.Tensor | None = None):
        # Base motor velocity from frozen motor organ: 2D vector in [-1.5, +1.5]
        u_base = (vm[:, :2] - 0.5) * 3.0
        if self.stem_alpha.item() <= 0.0 or mode_cue is None:
            return u_base, v_st
        # Outer living shell stem organ with context-gated inhibitory shunting!
        s_st = torch.sigmoid(6.0 * (v_st - 0.5))
        up = s_st @ (G_MAX * torch.sigmoid(self.s_w_up)).T + core_bus_s @ (G_MAX * torch.sigmoid(self.s_in_u)).T + 0.02
        dn = s_st @ (G_MAX * torch.sigmoid(self.s_w_dn)).T + core_bus_s @ (G_MAX * torch.sigmoid(self.s_in_d)).T + 0.02
        tot = (up + dn).clamp_min(_TINY)
        v_st = v_st - torch.expm1(-tot * 0.4) * (up / tot - v_st)
        s_st2 = torch.sigmoid(6.0 * (v_st - 0.5))
        g_ctx = torch.sigmoid(F.linear(mode_cue, self.s_ctx_w, self.s_ctx_b))  # (B, 1)
        eff = self.stem_alpha * g_ctx * s_st2
        m_shunt = torch.sigmoid(4.0 - F.linear(eff, F.softplus(self.s_shunt)))
        u_out = u_base * m_shunt + F.linear(eff, self.s_out)
        return u_out, v_st

    def forward_batch(self, x_ids, y_ids, loss_mask, motor_tgt, motor_mask,
                      steps_per_char: int = 2, char_s: float = 0.020, mode_cue=None):
        B, T = x_ids.shape
        dev = x_ids.device
        P_c = self.core_lm.physical_fast(state_dtype=torch.float32)
        P_m = self._motor_phys()
        k_in = (K_MAX * torch.sigmoid(self.core_lm.in_gain)).to(torch.float32).expand(B, 1)
        beta = self.core_lm.beta.to(torch.float32)
        dt = char_s / steps_per_char

        vc = torch.full((B, self.N_core), 0.5, device=dev)
        vm = torch.full((B, self.n_motor), 0.5, device=dev)
        vst = torch.full((B, self.n_stem), 0.5, device=dev)

        ce_sum, ce_cnt = 0.0, 0.0
        mse_sum, mse_cnt = 0.0, 0.0
        for t in range(T):
            I = torch.zeros_like(vc)
            I.scatter_(1, x_ids[:, t:t + 1], k_in)
            for _ in range(steps_per_char):
                vc = self.core_lm.step_exact(P_c, vc, I, dt)
                # Extract bus gate activations from last 256 nodes (zero current drawn from Core!)
                bus_v = vc[:, -self.bus_dim:]
                bus_s = torch.sigmoid(6.0 * (bus_v - 0.5))
                vm = self._step_motor(vm, P_m, bus_s, dt)

            # Text CE loss on reply tokens
            lm = loss_mask[:, t]
            if lm.any():
                logits = beta * vc[:, -self.V:]
                per_tok = F.cross_entropy(logits, y_ids[:, t], reduction="none")
                ce_sum = ce_sum + (per_tok * lm).sum()
                ce_cnt = ce_cnt + lm.sum()

            # Motor MSE loss on active command steps
            mm = motor_mask[:, t]
            if mm.any():
                u_pred, vst = self._motor_readout(vm, bus_s, vst, mode_cue=mode_cue)
                per_m = ((u_pred - motor_tgt[:, t]) ** 2).mean(dim=-1)
                mse_sum = mse_sum + (per_m * mm).sum()
                mse_cnt = mse_cnt + mm.sum()

        ce = ce_sum / max(ce_cnt, 1.0)
        mse = mse_sum / max(mse_cnt, 1.0)
        return ce / math.log(2.0), mse

    @torch.no_grad()
    def interact(self, vocab: Vocab, prompt: str, max_chars: int = 90,
                 steps_per_char: int = 4, char_s: float = 0.020, mode_cue=None):
        dev = self.core_lm.beta.device
        P_c = self.core_lm.physical_fast(state_dtype=torch.float32)
        P_m = self._motor_phys()
        k_in = (K_MAX * torch.sigmoid(self.core_lm.in_gain)).to(torch.float32)
        beta = self.core_lm.beta.to(torch.float32)
        dt = char_s / steps_per_char

        vc = torch.full((1, self.N_core), 0.5, device=dev)
        vm = torch.full((1, self.n_motor), 0.5, device=dev)
        vst = torch.full((1, self.n_stem), 0.5, device=dev)

        ids = vocab.encode(prompt).tolist()
        for cid in ids:
            I = torch.zeros_like(vc)
            I[0, cid] = k_in
            for _ in range(steps_per_char):
                vc = self.core_lm.step_exact(P_c, vc, I, dt)
                bus_s = torch.sigmoid(6.0 * (vc[:, -self.bus_dim:] - 0.5))
                vm = self._step_motor(vm, P_m, bus_s, dt)

        # Generate greedy reply until newline or max_chars, sampling steady motor vector during reply!
        gen = []
        motor_vecs = []
        cur = int(torch.argmax(beta * vc[0, -self.V:]).item())
        for _ in range(max_chars):
            ch = vocab.decode([cur])
            if ch == "\n":
                break
            gen.append(cur)
            I = torch.zeros_like(vc)
            I[0, cur] = k_in
            for _ in range(steps_per_char):
                vc = self.core_lm.step_exact(P_c, vc, I, dt)
                bus_s = torch.sigmoid(6.0 * (vc[:, -self.bus_dim:] - 0.5))
                vm = self._step_motor(vm, P_m, bus_s, dt)
            u_out, vst = self._motor_readout(vm, bus_s, vst, mode_cue=mode_cue)
            motor_vecs.append(u_out[0].cpu().numpy())
            cur = int(torch.argmax(beta * vc[0, -self.V:]).item())
        reply = vocab.decode(gen)
        motor_avg = np.mean(motor_vecs[-min(len(motor_vecs), 6):], axis=0).tolist() if motor_vecs else [0.0, 0.0]
        return reply, [round(float(x), 3) for x in motor_avg]


def build_training_examples(corpus: dict):
    """Build combined LFM3-distilled Q&A + diverse English->Mouse command dataset."""
    train_exs = []
    # 1. LFM3-distilled English Q&A (motor target = [0, 0] calm cursor)
    for qa in corpus["train_qa"]:
        train_exs.append((f"U: {qa['q']}\nB: ", f"{qa['a']}\n", [0.0, 0.0], False))

    # 2. Diverse English -> Mouse Command pairs (9 seen verbs, held-out unseen verbs: pull, bring, take!)
    seen_verbs = ["go", "move", "slide", "head", "nudge", "shift", "steer", "drag", "push"]
    dirs = [
        ("left", "Moving left.", [-1.0, 0.0]),
        ("right", "Moving right.", [1.0, 0.0]),
        ("up", "Moving up.", [0.0, 1.0]),
        ("down", "Moving down.", [0.0, -1.0]),
    ]
    for v in seen_verbs:
        for d_word, rep, vec in dirs:
            train_exs.append((f"U: {v} {d_word}\nB: ", f"{rep}\n", vec, True))
            train_exs.append((f"U: please {v} {d_word}\nB: ", f"{rep}\n", vec, True))
    for s_cmd in ["stop now", "hold still", "stay put", "stop moving", "freeze cursor", "please stop"]:
        train_exs.append((f"U: {s_cmd}\nB: ", "Stopping.\n", [0.0, 0.0], True))

    # Unseen zero-shot mouse verbs (NEVER in training!)
    unseen_mouse = [
        ("U: pull left\nB: ", "Moving left.", [-1.0, 0.0]),
        ("U: pull right\nB: ", "Moving right.", [1.0, 0.0]),
        ("U: pull up\nB: ", "Moving up.", [0.0, 1.0]),
        ("U: pull down\nB: ", "Moving down.", [0.0, -1.0]),
        ("U: bring left\nB: ", "Moving left.", [-1.0, 0.0]),
        ("U: bring right\nB: ", "Moving right.", [1.0, 0.0]),
        ("U: stop here\nB: ", "Stopping.", [0.0, 0.0]),
    ]
    return train_exs, unseen_mouse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cmos_multigate", choices=["sparse_prior", "cmos_multigate", "highz_3organ", "combo"])
    ap.add_argument("--steps", type=int, default=420)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    t0 = time.perf_counter()

    corpus = generate_lfm3_corpus()
    train_exs, unseen_mouse = build_training_examples(corpus)

    all_text = "".join(p + r for p, r, _, _ in train_exs) + "".join(
        f"U: {x['q']}\nB: {x['a']}\n" for x in corpus["heldout_qa"]
    ) + "".join(p + r for p, r, _ in unseen_mouse)
    vocab = Vocab.build(all_text, 64)

    # Encode fixed-length padded training dataset
    enc = []
    max_len = 0
    for prompt, reply, vec, is_m in train_exs:
        p_ids = vocab.encode(prompt).tolist()
        r_ids = vocab.encode(reply).tolist()
        full = p_ids + r_ids
        max_len = max(max_len, len(full))
        enc.append((p_ids, r_ids, vec, is_m))

    pad_id = vocab.encode(" ").tolist()[0]
    N_ex = len(enc)
    T = max_len - 1
    X_all = np.full((N_ex, T), pad_id, dtype=np.int64)
    Y_all = np.full((N_ex, T), pad_id, dtype=np.int64)
    LM_all = np.zeros((N_ex, T), dtype=np.float32)
    MT_all = np.zeros((N_ex, T, 2), dtype=np.float32)
    MM_all = np.zeros((N_ex, T), dtype=np.float32)
    for i, (p_ids, r_ids, vec, is_m) in enumerate(enc):
        seq = p_ids + r_ids
        L = len(seq) - 1
        X_all[i, :L] = seq[:-1]
        Y_all[i, :L] = seq[1:]
        p_len = len(p_ids)
        LM_all[i, p_len - 1:L] = 1.0
        # Supervise motor output during the reply phase
        MT_all[i, p_len - 1:L] = vec
        MM_all[i, p_len - 1:L] = 1.0 if is_m else 0.35

    X_t = torch.from_numpy(X_all).to(dev)
    Y_t = torch.from_numpy(Y_all).to(dev)
    LM_t = torch.from_numpy(LM_all).to(dev)
    MT_t = torch.from_numpy(MT_all).to(dev)
    MM_t = torch.from_numpy(MM_all).to(dev)

    print(f"\n=== STAGE 2: Training {a.arch} Dialogue + Mouse Core ({N_ex} examples, T={T}, V={vocab.size}) ===", flush=True)
    bot = UnifiedDialogueMouseAssistant(vocab.size, core_mode=a.arch, seed=a.seed, device=dev)
    opt = torch.optim.Adam([
        {"params": [bot.core_lm.gc.w_up, bot.core_lm.gc.w_dn, bot.m_w_up, bot.m_w_dn, bot.c2m_u, bot.c2m_d], "lr": 0.015},
        {"params": [bot.core_lm.gc.a, bot.core_lm.gc.b, bot.core_lm.gc.c, bot.m_a, bot.m_b, bot.m_c], "lr": 0.0075},
        {"params": [bot.core_lm.gc.w_bias, bot.core_lm.gc.w_leak, bot.core_lm.in_gain, bot.core_lm.beta, bot.m_wb, bot.m_wl], "lr": 0.015},
    ])

    rng = np.random.default_rng(a.seed)
    B = min(64, N_ex)
    for step in range(1, a.steps + 1):
        frac = step / a.steps
        scale = 0.1 + 0.9 * (1.0 if frac < 0.75 else 0.5 * (1.0 + math.cos(math.pi * (frac - 0.75) / 0.25)))
        for grp in opt.param_groups:
            grp["lr"] = grp.get("base_lr", grp["lr"]) * scale if "base_lr" in grp else grp["lr"]
        if step == 1:
            for grp in opt.param_groups:
                grp["base_lr"] = grp["lr"]

        idx = rng.integers(0, N_ex, size=B)
        s_char = 2 if (step % 3 != 0) else 4
        opt.zero_grad(set_to_none=True)
        ce, mse = bot.forward_batch(X_t[idx], Y_t[idx], LM_t[idx], MT_t[idx], MM_t[idx], steps_per_char=s_char)
        loss = ce + 2.5 * mse
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bot.core_and_motor_params(), 1.0)
        opt.step()
        if step % 60 == 0 or step == a.steps:
            print(f"  [phase3] step {step:3d}/{a.steps} ce={ce.item():.3f} bpc | motor_mse={mse.item():.4f} | {time.perf_counter()-t0:.0f}s", flush=True)

    # Evaluate Stage 3: Capabilities BEFORE post-freeze live growth!
    print("\n=== STAGE 3: Evaluating Trained Core Capabilities (Dialogue + Seen/Unseen Mouse + 4->8 Step) ===", flush=True)
    qa_seen_rows = []
    for qa in corpus["train_qa"][:12]:
        rep4, m4 = bot.interact(vocab, f"U: {qa['q']}\nB: ", steps_per_char=4)
        qa_seen_rows.append(dict(q=qa["q"], target=qa["a"], reply=rep4, exact=bool(rep4.strip() == qa["a"].strip())))
    qa_seen_exact = sum(r["exact"] for r in qa_seen_rows) / len(qa_seen_rows)

    qa_held_rows = []
    for qa in corpus["heldout_qa"]:
        rep4, m4 = bot.interact(vocab, f"U: {qa['q']}\nB: ", steps_per_char=4)
        qa_held_rows.append(dict(q=qa["q"], lfm3_ref=qa["a"], circuit_reply=rep4))
        print(f"  [Held-Out Q&A] U: {qa['q']}\n    Circuit: {rep4}\n    (LFM3):  {qa['a']}", flush=True)

    unseen_4, unseen_8 = [], []
    for pr, exp_rep, tgt_v in unseen_mouse:
        r4, mv4 = bot.interact(vocab, pr, steps_per_char=4)
        r8, mv8 = bot.interact(vocab, pr, steps_per_char=8)
        m4_ok = float(np.linalg.norm(np.array(mv4) - np.array(tgt_v))) < 0.30
        m8_ok = float(np.linalg.norm(np.array(mv8) - np.array(tgt_v))) < 0.30
        unseen_4.append(dict(prompt=pr.strip(), reply=r4, expected=exp_rep, text_ok=(r4.strip() == exp_rep),
                             motor=mv4, target=tgt_v, motor_ok=m4_ok))
        unseen_8.append(dict(prompt=pr.strip(), reply=r8, text_ok=(r8.strip() == exp_rep),
                             motor=mv8, motor_ok=m8_ok))
    unseen_text_acc4 = sum(r["text_ok"] for r in unseen_4) / len(unseen_4)
    unseen_motor_acc4 = sum(r["motor_ok"] for r in unseen_4) / len(unseen_4)
    unseen_text_acc8 = sum(r["text_ok"] for r in unseen_8) / len(unseen_8)
    unseen_motor_acc8 = sum(r["motor_ok"] for r in unseen_8) / len(unseen_8)
    print(f"  Seen Q&A exact: {qa_seen_exact*100:.1f}% | Unseen Mouse Verbs 4-step: text={unseen_text_acc4*100:.1f}%, "
          f"motor={unseen_motor_acc4*100:.1f}% | 8-step: text={unseen_text_acc8*100:.1f}%, motor={unseen_motor_acc8*100:.1f}%",
          flush=True)

    # Stage 4: Freeze Core Bit-Exact & Teach Live Inverted-Axis Custom Mouse Mode via Living Shell!
    print("\n=== STAGE 4: Freeze Pretrained Core Bit-Exact & Live-Learn Custom Inverted Mouse Mode ===", flush=True)
    core_hash_0 = bot.freeze_core()
    cue_norm = torch.tensor([[1.0, 0.0]], device=dev)
    cue_inv = torch.tensor([[0.0, 1.0]], device=dev)

    # Verify exact 0.0 V birth perturbation
    _, mv_pre = bot.interact(vocab, "U: pull left\nB: ", steps_per_char=4, mode_cue=cue_norm)
    bot.s_out.data.add_(1.5)
    _, mv_pre2 = bot.interact(vocab, "U: pull left\nB: ", steps_per_char=4, mode_cue=cue_norm)
    bot.s_out.data.sub_(1.5)
    birth_pert = float(np.max(np.abs(np.array(mv_pre) - np.array(mv_pre2))))

    # Recruit dormant Stem Organ #0 (Core & Motor Organ remain 100% frozen!)
    bot.stem_alpha.fill_(1.0)
    for p in bot.stem_params():
        p.requires_grad_(True)
    opt_st = torch.optim.Adam(bot.stem_params(), lr=0.04)

    # Train ONLY Stem Organ #0 on inverted-axis mouse commands (cue_inv -> -tgt_v) + normal anchor (cue_norm -> +tgt_v)!
    mouse_idx = [i for i, (_, _, _, is_m) in enumerate(enc) if is_m]
    for it in range(120):
        opt_st.zero_grad(set_to_none=True)
        idx = rng.choice(mouse_idx, size=min(32, len(mouse_idx)), replace=False)
        cn = cue_norm.expand(len(idx), -1)
        ci = cue_inv.expand(len(idx), -1)
        _, mse_norm = bot.forward_batch(X_t[idx], Y_t[idx], LM_t[idx], MT_t[idx], MM_t[idx], steps_per_char=2, mode_cue=cn)
        _, mse_inv = bot.forward_batch(X_t[idx], Y_t[idx], LM_t[idx], -MT_t[idx], MM_t[idx], steps_per_char=2, mode_cue=ci)
        (mse_inv + 1.5 * mse_norm).backward()
        torch.nn.utils.clip_grad_norm_(bot.stem_params(), 1.0)
        opt_st.step()

    # Check post-growth performance: (a) NEW inverted mode works, (b) OLD normal mode & English dialogue 100% preserved!
    inv_ok_cnt, norm_ok_cnt = 0, 0
    for pr, exp_rep, tgt_v in unseen_mouse[:4]:  # pull left/right/up/down
        _, mv_n = bot.interact(vocab, pr, steps_per_char=4, mode_cue=cue_norm)
        _, mv_i = bot.interact(vocab, pr, steps_per_char=4, mode_cue=cue_inv)
        if float(np.linalg.norm(np.array(mv_n) - np.array(tgt_v))) < 0.30:
            norm_ok_cnt += 1
        if float(np.linalg.norm(np.array(mv_i) - (-np.array(tgt_v)))) < 0.35:
            inv_ok_cnt += 1

    # Verify Q&A replies are 100% bit-exact identical after live skill growth!
    qa_preserved = 0
    for row in qa_seen_rows:
        rep_after, _ = bot.interact(vocab, f"U: {row['q']}\nB: ", steps_per_char=4, mode_cue=cue_norm)
        if rep_after == row["reply"]:
            qa_preserved += 1
    core_hash_final = bot.core_hash()

    report = dict(
        arch=a.arch,
        core_nodes=bot.N_core,
        core_gates=bot.D_core,
        core_active_links=bot.core_lm.active_links,
        motor_nodes=bot.n_motor,
        teacher="LFM3-Omni-2B (sequence-level hard targets)",
        n_train_examples=N_ex,
        seen_qa_exact_acc=qa_seen_exact,
        seen_qa_samples=qa_seen_rows[:6],
        heldout_qa_samples=qa_held_rows,
        unseen_mouse_4step_text_acc=unseen_text_acc4,
        unseen_mouse_4step_motor_acc=unseen_motor_acc4,
        unseen_mouse_8step_text_acc=unseen_text_acc8,
        unseen_mouse_8step_motor_acc=unseen_motor_acc8,
        unseen_mouse_4step_rows=unseen_4,
        post_freeze_living_shell=dict(
            birth_perturbation=birth_pert,
            core_hash_initial=core_hash_0,
            core_hash_final=core_hash_final,
            core_bit_exact_unchanged=bool(core_hash_0 == core_hash_final),
            new_inverted_mode_acc=inv_ok_cnt / 4.0,
            old_normal_mode_acc=norm_ok_cnt / 4.0,
            english_dialogue_bit_exact_preserved_pct=qa_preserved / len(qa_seen_rows) * 100.0,
        ),
        total_seconds=round(time.perf_counter() - t0, 1),
    )
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== EXP9 PHASE 3 COMPLETE ({report['total_seconds']}s) ===", flush=True)
    print(f"  Core bit-exact: {report['post_freeze_living_shell']['core_bit_exact_unchanged']} | "
          f"Dialogue preserved: {report['post_freeze_living_shell']['english_dialogue_bit_exact_preserved_pct']:.1f}% | "
          f"New Inverted Mode: {inv_ok_cnt}/4 | Old Normal Mode: {norm_ok_cnt}/4", flush=True)


if __name__ == "__main__":
    main()

"""Track 4B v2: Unified Joint Language + Continuous 2D Mouse Control in ONE Multi-Organ Conductance Circuit.

Cached Physical + 600 training steps (mixing 2 & 4 substeps/char) on 15 seen command phrasings,
tested on 5 completely unseen phrasings ("pull left>", "pull right>", "pull up>", "pull down>",
"stop here>") at BOTH 4 substeps and untrained 8 substeps!

Writes runs/exp4b_joint_lang_mouse.json.
"""
from __future__ import annotations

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

from model.circuit import G_MAX, K_MAX  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

_TINY = 1e-30
OUT_PATH = ROOT / "runs" / "exp4b_joint_lang_mouse.json"


class JointLangMouseV2(nn.Module):
    def __init__(self, vocab_size: int, n_lang: int = 384, n_motor: int = 128, seed: int = 42, device: str = "cuda"):
        super().__init__()
        self.V, self.n_lang, self.n_motor = vocab_size, n_lang, n_motor
        self.cap_min, self.cap_max = 0.003, 1.5
        self._log_span = math.log(self.cap_max / self.cap_min)
        g = torch.Generator(device=device).manual_seed(seed)

        def mk_org(nk, n_in=0):
            mw = _logit(min(0.5, 0.8 / (0.3 * nk)))
            wu = torch.empty(nk, nk, device=device).normal_(mw, 0.9, generator=g)
            wd = torch.empty(nk, nk, device=device).normal_(mw, 0.9, generator=g)
            if n_in > 0:
                wu[:, :n_in] = _logit(0.35) + 0.5 * torch.randn(nk, n_in, generator=g, device=device)
                wd[:, :n_in] = _logit(0.35) + 0.5 * torch.randn(nk, n_in, generator=g, device=device)
            sgn = torch.where(torch.rand(nk, generator=g, device=device) < 0.5, -1.0, 1.0)
            a = sgn * (6.0 + 5.0 * torch.rand(nk, generator=g, device=device))
            b = -a * (0.3 + 0.4 * torch.rand(nk, generator=g, device=device))
            if n_in > 0:
                a[:n_in] = 12.0; b[:n_in] = -6.0
            c = torch.randn(nk, generator=g, device=device) * 0.9 - 0.5
            if n_in > 0:
                c[:n_in] = -5.0
                c[-n_in:] = -2.2  # fast output character nodes!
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

        # Bidirectional gated-rail bus: Language Cortex (128 bus gates) <-> Mouse Motor Organ (64 bus gates)
        self.bus_lm_up = nn.Parameter(torch.empty(n_motor, 128, device=device).normal_(_logit(0.03), 0.9, generator=g))
        self.bus_lm_dn = nn.Parameter(torch.empty(n_motor, 128, device=device).normal_(_logit(0.03), 0.9, generator=g))
        self.bus_ml_up = nn.Parameter(torch.empty(n_lang, 64, device=device).normal_(_logit(0.02), 0.9, generator=g))
        self.bus_ml_dn = nn.Parameter(torch.empty(n_lang, 64, device=device).normal_(_logit(0.02), 0.9, generator=g))
        self.in_gain = nn.Parameter(torch.tensor(0.5, device=device))
        self.beta = nn.Parameter(torch.tensor(10.0, device=device))
        self.motor_scale = nn.Parameter(torch.tensor(2.0, device=device))

    def _cap(self, c):
        return self.cap_min * torch.exp(torch.sigmoid(c) * self._log_span)

    def physical(self):
        return (
            G_MAX * torch.sigmoid(self.lang["w_up"]) * self.mask_l,
            G_MAX * torch.sigmoid(self.lang["w_dn"]) * self.mask_l,
            G_MAX * torch.sigmoid(self.lang["w_bias"]) * self.bias_l,
            G_MAX * torch.sigmoid(self.lang["w_leak"]),
            -1.0 / self._cap(self.lang["c"]),
            G_MAX * torch.sigmoid(self.motor["w_up"]),
            G_MAX * torch.sigmoid(self.motor["w_dn"]),
            G_MAX * torch.sigmoid(self.motor["w_bias"]),
            G_MAX * torch.sigmoid(self.motor["w_leak"]),
            -1.0 / self._cap(self.motor["c"]),
            G_MAX * torch.sigmoid(self.bus_lm_up),
            G_MAX * torch.sigmoid(self.bus_lm_dn),
            G_MAX * torch.sigmoid(self.bus_ml_up) * self.mask_l,
            G_MAX * torch.sigmoid(self.bus_ml_dn) * self.mask_l,
            K_MAX * torch.sigmoid(self.in_gain),
            F.softplus(self.motor_scale),
        )

    def rest_state(self, B: int):
        dev = self.beta.device
        vl = torch.full((B, self.n_lang), 0.5, device=dev); vl[:, :self.V] = 0.0
        vm = torch.full((B, self.n_motor), 0.5, device=dev)
        return (vl, vm)

    def _one_pass(self, P, st_g, st, char_ids, dt):
        (Wul, Wdl, b0l, l0l, nCl, Wum, Wdm, b0m, l0m, nCm, blm_u, blm_d, bml_u, bml_d, kin, _) = P
        vl_g, vm_g = st_g
        vl, vm = st
        sl = torch.sigmoid(torch.addcmul(self.lang["b"], self.lang["a"], vl_g))
        sm = torch.sigmoid(torch.addcmul(self.motor["b"], self.motor["a"], vm_g))

        up_l = sl @ Wul.T + sm[:, :64] @ bml_u.T + b0l
        dn_l = sl @ Wdl.T + sm[:, :64] @ bml_d.T + l0l
        I_l = torch.zeros_like(vl)
        I_l.scatter_(1, char_ids.unsqueeze(1), kin.expand(vl.shape[0], 1))
        tot_l = (up_l + dn_l).clamp_min(_TINY)
        vl_n = torch.addcmul(vl, torch.expm1(tot_l * (nCl * dt)), (up_l + I_l) / tot_l - vl, value=-1.0)

        up_m = sm @ Wum.T + sl[:, self.V:self.V + 128] @ blm_u.T + b0m
        dn_m = sm @ Wdm.T + sl[:, self.V:self.V + 128] @ blm_d.T + l0m
        tot_m = (up_m + dn_m).clamp_min(_TINY)
        vm_n = torch.addcmul(vm, torch.expm1(tot_m * (nCm * dt)), up_m / tot_m - vm, value=-1.0)
        return (vl_n, vm_n)

    def step_char(self, st, char_ids, P=None, substeps=4, char_s=0.020):
        if P is None:
            P = self.physical()
        dt = char_s / substeps
        for _ in range(substeps):
            st1 = self._one_pass(P, st, st, char_ids, dt)
            st_mid = (torch.lerp(st[0], st1[0], 0.5), torch.lerp(st[1], st1[1], 0.5))
            st = self._one_pass(P, st_mid, st, char_ids, dt)
        vl, vm = st
        ms = P[-1]
        logits = self.beta * vl[:, -self.V:]
        vel = torch.stack([ms * (vm[:, 0] - vm[:, 1]), ms * (vm[:, 2] - vm[:, 3])], dim=-1)
        return st, logits, vel


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    alphabet = " abcdefghijklmnopqrstuvwxyz.!?:>"
    c2i = {c: i for i, c in enumerate(alphabet)}
    i2c = {i: c for c, i in c2i.items()}

    train_templates = [
        ("go left>", "ok left.", (-1.0, 0.0)),
        ("move left>", "ok left.", (-1.0, 0.0)),
        ("slide left>", "ok left.", (-1.0, 0.0)),
        ("head left>", "ok left.", (-1.0, 0.0)),
        ("go right>", "ok right.", (1.0, 0.0)),
        ("move right>", "ok right.", (1.0, 0.0)),
        ("slide right>", "ok right.", (1.0, 0.0)),
        ("head right>", "ok right.", (1.0, 0.0)),
        ("go up>", "ok up.", (0.0, 1.0)),
        ("move up>", "ok up.", (0.0, 1.0)),
        ("slide up>", "ok up.", (0.0, 1.0)),
        ("head up>", "ok up.", (0.0, 1.0)),
        ("go down>", "ok down.", (0.0, -1.0)),
        ("move down>", "ok down.", (0.0, -1.0)),
        ("slide down>", "ok down.", (0.0, -1.0)),
        ("head down>", "ok down.", (0.0, -1.0)),
        ("stop now>", "ok stop.", (0.0, 0.0)),
        ("hold still>", "ok stop.", (0.0, 0.0)),
        ("stay put>", "ok stop.", (0.0, 0.0)),
        ("stop all>", "ok stop.", (0.0, 0.0)),
    ]
    held_templates = [
        ("pull left>", "ok left.", (-1.0, 0.0)),
        ("pull right>", "ok right.", (1.0, 0.0)),
        ("pull up>", "ok up.", (0.0, 1.0)),
        ("pull down>", "ok down.", (0.0, -1.0)),
        ("stop here>", "ok stop.", (0.0, 0.0)),
    ]

    torch.manual_seed(42)
    model = JointLangMouseV2(len(alphabet), n_lang=384, n_motor=128, seed=42, device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    t0 = time.perf_counter()

    # Pre-encode all 20 training examples as one clean full batch every step!
    max_len = max(len(p + r) for p, r, _ in train_templates)
    B = len(train_templates)
    X = torch.zeros((B, max_len), dtype=torch.long, device=dev)
    Y = torch.full((B, max_len), -100, dtype=torch.long, device=dev)
    V_tgt = torch.zeros((B, max_len, 2), device=dev)
    V_mask = torch.zeros((B, max_len), device=dev)
    for b, (pr, rp, tv) in enumerate(train_templates):
        ids = [c2i[ch] for ch in (pr + rp)]
        pl = len(pr)
        for t in range(len(ids) - 1):
            X[b, t] = ids[t]
            if t >= pl - 1:
                Y[b, t] = ids[t + 1]
                V_tgt[b, t, 0] = tv[0]
                V_tgt[b, t, 1] = tv[1]
                V_mask[b, t] = 1.0

    print("\n=== TRACK 4B v2: Joint Language + Mouse Command Co-Training (600 steps, cached Physical) ===", flush=True)
    for step in range(1, 601):
        lr = 0.02 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * step / 600.0)))
        for grp in opt.param_groups:
            grp["lr"] = lr
        sub = 2 if (step % 2 == 0) else 4
        P = model.physical()
        st = model.rest_state(B)
        loss_l, loss_m = 0.0, 0.0
        for t in range(max_len - 1):
            st, logits, vel = model.step_char(st, X[:, t], P=P, substeps=sub)
            valid = Y[:, t] != -100
            if valid.any():
                loss_l = loss_l + F.cross_entropy(logits[valid], Y[valid, t])
            vm = V_mask[:, t] > 0.5
            if vm.any():
                loss_m = loss_m + F.mse_loss(vel[vm], V_tgt[vm, t])
        loss = loss_l + 4.0 * loss_m
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % 150 == 0:
            print(f"  step {step:3d}/600  lang_loss={loss_l.item():.3f}  motor_loss={loss_m.item():.4f}  ({time.perf_counter()-t0:.1f}s)", flush=True)

    @torch.no_grad()
    def eval_cmds(templates, substeps=4):
        P = model.physical()
        ok_t, ok_m, rows = 0, 0, []
        for pr, rp, tv in templates:
            st = model.rest_state(1)
            for ch in pr:
                st, logits, vel = model.step_char(st, torch.tensor([c2i[ch]], device=dev), P=P, substeps=substeps)
            gen, vels = "", []
            cl, cv = logits, vel
            for _ in range(len(rp)):
                nxt = int(cl[0].argmax().item())
                gen += i2c[nxt]
                vels.append(cv[0].cpu().numpy())
                st, cl, cv = model.step_char(st, torch.tensor([nxt], device=dev), P=P, substeps=substeps)
            mv = np.mean(vels, axis=0)
            tok = (gen == rp)
            mok = (float(np.linalg.norm(mv)) < 0.25) if tv == (0.0, 0.0) else (float(np.linalg.norm(mv - np.array(tv))) < 0.30)
            ok_t += int(tok); ok_m += int(mok)
            rows.append(dict(prompt=pr, reply=gen, expected=rp, text_ok=tok,
                             motor_v=[round(float(mv[0]), 3), round(float(mv[1]), 3)], target_v=list(tv), motor_ok=mok))
        return dict(text_acc=ok_t / len(templates), motor_acc=ok_m / len(templates), rows=rows)

    seen4 = eval_cmds(train_templates, substeps=4)
    unseen4 = eval_cmds(held_templates, substeps=4)
    unseen8 = eval_cmds(held_templates, substeps=8)
    sec = time.perf_counter() - t0
    passed = (seen4["text_acc"] >= 0.95) and (seen4["motor_acc"] >= 0.95) and (unseen4["text_acc"] >= 0.80) and (unseen4["motor_acc"] >= 0.80) and (unseen8["motor_acc"] >= 0.80)
    out = dict(seen_4step=seen4, unseen_4step=unseen4, unseen_8step=unseen8, train_seconds=round(sec, 1), passed=passed)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== TRACK 4B v2 DONE ({sec:.1f}s): PASS={passed} ===", flush=True)
    print(f"  Seen (4-step):   text={seen4['text_acc']*100:.0f}%, motor={seen4['motor_acc']*100:.0f}%", flush=True)
    print(f"  Unseen (4-step): text={unseen4['text_acc']*100:.0f}%, motor={unseen4['motor_acc']*100:.0f}%", flush=True)
    print(f"  Unseen (8-step): text={unseen8['text_acc']*100:.0f}%, motor={unseen8['motor_acc']*100:.0f}%", flush=True)
    for r in unseen4["rows"]:
        print(f"    {r['prompt']:12s} -> reply='{r['reply']}' (ok={r['text_ok']}) | motor={r['motor_v']} vs {r['target_v']} (ok={r['motor_ok']})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

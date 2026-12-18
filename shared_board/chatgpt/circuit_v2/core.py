"""The 404-wide v1.1 CFB with an explicit text strobe and two sensory ports.

Signals are held for four 5 ms internal steps. This version exposes all
state and never detaches it between ticks. Physical matrices of frozen
parameters can be fused once. Use refresh after changing those weights.
"""
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F

import release

WIDTH = 404
S = 4
DT = .005
VOCAB = 65


class Charge(NamedTuple):
    v_in: torch.Tensor
    v1: torch.Tensor
    v2: torch.Tensor
    v3: torch.Tensor
    v4: torch.Tensor
    vo: torch.Tensor
    links: torch.Tensor
    lkey: torch.Tensor
    lread: torch.Tensor


def scan(a, b, v):
    if a.shape[1] == S:
        # Explicit four-step recurrence for low-latency interactive use.
        seq = [v]
        for p, q in zip(a.unbind(1), b.unbind(1)):
            seq.append(p * seq[-1] + q)
        return torch.stack(seq, dim=1)
    return release.legacy().c3.ly.parallel_scan(a, b, v)


class Core(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.cfb = release.load(seed)
        self.seed = seed
        # A rail-ratio adjustment of zero leaves the old conductances intact.
        self.mix = nn.Linear(160, 2 * WIDTH, bias=False)
        nn.init.zeros_(self.mix.weight)
        self.refresh()

    def initial(self, n):
        return Charge(**self.cfb.start(n))

    def refresh(self):
        for i, layer in enumerate(self.cfb.layers(), 1):
            w, bias, leak, cap = layer.physical(torch.float32)
            w = torch.cat((w[:, :layer.d_in], w[:, layer.d_in + VOCAB:]), dim=-1)
            for k, value in (("w", w), ("base", torch.cat((bias, leak))), ("step", DT / cap)):
                self.register_buffer(f"{k}{i}", value.contiguous(), persistent=False)
        for j, gate in enumerate([*self.cfb.banks, self.cfb]):
            a, b = (gate.a, gate.b) if j < 5 else (gate.c_a, gate.c_b)
            self.register_buffer(f"a{j}", a.float(), persistent=False)
            self.register_buffer(f"b{j}", b.float(), persistent=False)

    def gates(self, y, i):
        v = (y[:, :-1] + y[:, 1:]) * .5 if i != 5 else y
        a = getattr(self, f"a{i}")
        b = getattr(self, f"b{i}")
        p = torch.sigmoid(torch.cat((v, v), -1) * a + b)
        return p.chunk(2, -1)

    def layer(self, i, sources, last, modulation=None, strobe=None):
        # Same columns as c3._layer, grouped into one product.
        h = torch.cat([x[0] for x in sources] + [x[1] for x in sources[1:]], -1)
        adm = F.linear(h, getattr(self, f"w{i}"), getattr(self, f"base{i}"))
        up, down = adm.chunk(2, -1)
        if modulation is not None:
            ratio = (2. * torch.tanh(.5 * modulation)).exp().repeat_interleave(S, dim=1)
            up, down = up * ratio, down / ratio
        tot = (up + down).clamp_min(1.e-12)
        log_a = -tot * getattr(self, f"step{i}")
        if strobe is not None:
            log_a = log_a * strobe
        return scan(log_a.exp(), (-torch.expm1(log_a)) * up / tot, last)

    def memory(self, v1, v2, st, text=None, valid=None, *, observe=None):
        bank = self.cfb.links
        f = (torch.cat((v1[:, :-1:S], v2[:, :-1:S]), -1) - .5) @ bank.feat
        n, t = f.shape[:2]
        G = st.links.reshape(n, 4, 64, 24)
        kp = st.lkey.reshape(n, 4, 64)
        prev = st.lread
        cut = bank.null.exp()[None, :, None]
        sharp = bank.temp.clamp(-4., 6.).exp()[:, None]
        kd, ud = f @ bank.k_f + bank.k_b, f @ bank.l_f + bank.l_b
        silent = text is None
        if not silent:
            assert valid is not None and text.shape == valid.shape == (n, t)
            enable = valid.unsqueeze(-1)
            # An invalid character supplies no character current.
            kd = kd + bank.k_x[text] * enable
            ud = ud + bank.l_x[text] * enable
            vd = bank.v_x[text] + f @ bank.v_f + bank.v_b
            wd = bank.w_x[text] + f @ bank.w_f + bank.w_b
            rd = f @ bank.r_f + bank.r_b
        read = []
        for j in range(t):
            loop = torch.tanh(ud[:, j] + (prev - .5) @ bank.l_o) @ bank.l_out
            k = ((kd[:, j] + loop[:, :256]).reshape(n, 4, 64) * sharp).softmax(-1)
            o = (k.unsqueeze(2) @ G).squeeze(2)
            prev = ((o + .5 * cut) / (1. + cut)).flatten(1)
            if not silent:
                on = valid[:, j, None]
                val = (vd[:, j] + loop[:, 256:348]).reshape(n, 4, 23).sigmoid()
                val = F.pad(val, (0, 1), value=1.)
                alpha = (wd[:, j] + loop[:, 348:352]).sigmoid() * on
                G = G + (alpha[..., None] * kp).unsqueeze(-1) * (val.unsqueeze(2) - G)
                rho = (8. * (rd[:, j] + loop[:, 352:])).sigmoid() * (on & text[:, j, None].eq(0))
                G = G + rho[:, :, None, None] * (.5 - G)
                if observe is not None:
                    # Offline measurement only. Never expose writable state,
                    # and do not consume any signal from the examiner.
                    observe((alpha[..., None] * kp).detach().clone(), rho.detach().clone())
                kp = torch.where(on[:, :, None], k, kp)
            read.append(prev)
        return torch.stack(read, 1), G.flatten(1), kp.flatten(1), prev

    def forward(self, sense, st, text=None, valid=None):
        n, t = sense.shape[:2]
        net = self.cfb
        eye2, eye4 = self.mix(sense).chunk(2, -1)
        if text is None:
            current = sense.new_zeros(n, t * S, VOCAB)
        else:
            current = F.one_hot(text, VOCAB).float() * valid.unsqueeze(-1)
            current = (current * (2. * net.in_gain.sigmoid()).float()).repeat_interleave(S, 1)
        leak = net.in_leak.float().sigmoid()
        cap = .002 + .498 * net.in_c.float().sigmoid()
        e = torch.exp(-(leak / cap) * DT)
        # V2QR. Only the input and layer one are exclusively textual.
        # Open-circuit these capacitors between valid language strobes.
        if text is None:
            v = st.v_in[:, None].expand(n, t*S+1, -1)
            l1 = st.v1[:, None].expand(n, t*S+1, -1)
            g0 = self.gates(v, 0)
        else:
            strobe = valid.unsqueeze(-1).repeat_interleave(S, 1)
            alpha = torch.where(strobe, e, 1.)
            v = scan(alpha, (1.-alpha) * (current / leak.clamp_min(1.e-12)), st.v_in)
            g0 = self.gates(v, 0)
            l1 = self.layer(1, [g0], st.v1, strobe=strobe)
        g1 = self.gates(l1, 1)
        l2 = self.layer(2, [g0, g1], st.v2, eye2)
        g2 = self.gates(l2, 2)
        o, links, key, last = self.memory(l1, l2, st, text, valid)
        gc = self.gates(o.repeat_interleave(S, 1), 5)
        l3 = self.layer(3, [g0, g1, g2, gc], st.v3)
        g3 = self.gates(l3, 3)
        l4 = self.layer(4, [g0, g1, g2, gc, g3], st.v4, eye4)
        g4 = self.gates(l4, 4)
        out = self.layer(5, [g0, g1, g2, gc, g3, g4], st.vo)
        after = Charge(v[:, -1], l1[:, -1], l2[:, -1], l3[:, -1], l4[:, -1],
                       out[:, -1], links, key, last)
        return after, out[:, S::S] * net.beta.float(), l4[:, S::S]

"""The existing CFB with an additional differentiable voltage input path.

Same equations and parameter names as core.Core. Internal straight-through
one-hot current replaces integer row indexing on the visual symbol route.
Valid masks and word edges come from the circuit. Nothing in this file has
a concept of a question, answer, key name or desktop.
"""
import torch
import torch.nn.functional as F
from core import Core,Charge,S,DT,VOCAB,scan


class RailCore(Core):
    def memory(self, v1, v2, st, text=None, valid=None):
        if text is None or text.ndim==2:
            return super().memory(v1,v2,st,text,valid)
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
            assert text.shape==(n,t,VOCAB) and valid.shape==(n,t)
            enable = valid.unsqueeze(-1)
            # An invalid character supplies no character current.
            kd = kd + (text @ bank.k_x) * enable
            ud = ud + (text @ bank.l_x) * enable
            vd = (text @ bank.v_x) + f @ bank.v_f + bank.v_b
            wd = (text @ bank.w_x) + f @ bank.w_f + bank.w_b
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
                rho = (8. * (rd[:, j] + loop[:, 352:])).sigmoid() * (on * text[:, j, :1])
                G = G + rho[:, :, None, None] * (.5 - G)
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
            current = (text if text.ndim==3 else F.one_hot(text,VOCAB).float()) * valid.unsqueeze(-1)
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

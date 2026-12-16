"""R3QR. One 64 by 24 working set per head. The other six use packed bytes."""
from pathlib import Path
import argparse
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stream_cfb import Player, CFB, weights
from row_sharing import load_competition, Scoped, decision, run_panels, settings, save

OPTIONS = {"B": (8, 4), "D": (16, 4), "E": (16, 8)}


def encode(x, bits):
    if bits == 16:
        return x.half()
    if bits == 32:
        return x
    last = 2**(bits - 1) - 1
    y = 2 * x - 1
    level = (last + y.sign() * (last * y.abs().sqrt()).round()).byte()
    if bits == 4:
        return level[..., 0::2] + (level[..., 1::2] << 4)
    return level


def decode(x, bits):
    if bits in (16, 32):
        return x.float()
    if bits == 4:
        x = torch.stack((x & 15, x >> 4), -1).flatten(-2)
    last = 2**(bits - 1) - 1
    y = x.float() / last - 1
    return 0.5 + 0.5 * y * y.abs()


def movement():
    """For any requested move, index each new quiet row in old quiet + written."""
    current, reorder = [], []
    for past in range(7):
        before = [i for i in range(7) if i != past] + [past]
        for future in range(7):
            current.append(before.index(future))
            reorder.append([before.index(i) for i in range(7) if i != future])
    return current, reorder


class Packed(CFB):
    """Selectors 0..6 are possible. No state kept in this object."""
    def __init__(self, base, dev, router, mode):
        super().__init__(base, dev)
        self.router = router
        self.active, self.quiet = OPTIONS[mode] if mode != "oracle" else (32, 32)
        self.current, self.reorder = [torch.tensor(z, device=dev) for z in movement()]
        self.width = 1536 * self.quiet // 8 if self.quiet != 32 else 1536
        self.byte = torch.arange(256, device=dev, dtype=torch.uint8)

    def initial(self, b):
        state = super().initial(b)
        high = encode(state[6], self.active)
        low = encode(state[6].view(b, 1, 4, 1536).expand(-1, 6, -1, -1), self.quiet).contiguous()
        slot = torch.zeros(b, dtype=torch.long, device=self.dev)
        return (*state[:6], high, *state[7:], slot, slot.clone(), slot.bool(), low)

    def message(self, state, indices, ids):
        rank = self.router(ids).argmax(-1)
        state[9].index_copy_(0, indices, rank)
        return rank

    def step(self, x, state, extras=None):
        logits, future, record = super().step(x, state[:9], state[9:])
        return logits, (*future, state[9], state[9], x.eq(0), record[-1]), record[:-1]

    def clear_quiet(self, data, rate):
        """Per-head reset. A map over all possible single bytes is exact."""
        if self.quiet == 32:
            return torch.addcmul(data, rate[:, None, :, None], 0.5 - data)
        byte_value = decode(self.byte, self.quiet)
        voltage = torch.addcmul(byte_value, rate[:, :, None], 0.5 - byte_value)
        table = encode(voltage.clamp(0, 1), self.quiet)
        # Reuse the table for all 6 quiet contexts. The table is ephemeral.
        query = data.transpose(1, 2).flatten(2).long()
        return table.gather(2, query).view(len(data), 4, 6, -1).transpose(1, 2).contiguous()

    def bank(self, x, state, extras):
        now, last, newline, low = extras
        before = decode(state[6], self.active)
        perm = last * 7 + now
        contact = self.current.index_select(0, perm).clamp(max=5)
        access = contact + torch.arange(len(x), device=self.dev) * 6
        alt = low.flatten(0, 1).index_select(0, access)
        same = (now == last)[:, None]
        active = torch.where(same, before, decode(alt, self.quiet).flatten(1))
        live = (*state[:6], active, *state[7:])
        future, tape = super().bank(x, live, before)
        after = torch.where(same, future[0], active).view(-1, 4, 1536)
        reset = tape[3]
        after = after + reset.unsqueeze(-1) * (0.5 - after)
        fresh = encode(future[0].view(-1, 1, 4, 1536), self.quiet)
        rows = torch.cat([low, fresh], 1)
        slots = self.reorder.index_select(0, perm)
        quiet = rows.gather(1, slots[:, :, None, None].expand(-1, -1, 4, self.width))
        quiet = self.clear_quiet(quiet, reset * newline[:, None])
        return (encode(after.flatten(1), self.active), *future[1:]), (*tape, quiet)

    def write(self, prev, kp, eta, value, reset, extras):
        moved = extras.view_as(prev)
        alpha = kp * eta[:, :, None]
        return moved + alpha.unsqueeze(-1) * (value.unsqueeze(2) - moved)


def bytes_used(state):
    return sum(state[i].numel() * state[i].element_size() for i in [6, 12]) // len(state[0])


@torch.inference_mode()
def smoke(dev):
    gen = torch.Generator().manual_seed(293757)
    b = 4
    base = weights(1)
    audit = {}
    for mode, n in zip(OPTIONS, (24576, 30720, 49152)):
        net = Packed(base, dev, None, mode)
        st = net.initial(b)
        assert bytes_used(st) == n
        for bits in OPTIONS[mode]:
            data = torch.rand(4, 2304, generator=gen).to(dev)
            packed = encode(data, bits)
            assert torch.equal(encode(decode(packed, bits), bits), packed)
            assert (decode(encode(data * 0 + 0.5, bits), bits) == 0.5).all()
        audit[mode] = n

    # At full precision, a moving active block should be exactly equivalent
    # to the wider reference, including delayed writes and the global clear.
    a, t = Scoped(base, dev, None), Packed(base, dev, None, "oracle")
    s, r = a.initial(b), t.initial(b)
    for i in range(100):
        x = torch.randint(65, (b,), generator=gen).to(dev)
        addr = torch.randint(7, (b,), generator=gen).to(dev)
        if i % 13 in (0, 1):
            x.fill_(0)
        for st in (s, r):
            st[9].copy_(addr)
        va, s, _ = a.step(x, s)
        vt, r, _ = t.step(x, r)
        s = tuple(v.clone() for v in s)
        r = tuple(v.clone() for v in r)
        assert torch.equal(va, vt)
        indices = torch.arange(7, device=dev)[None].expand(b, -1)
        q = indices[indices != addr[:, None]].view(b, 6)
        prior = s[6].view(b, 8, 6144)
        assert torch.equal(prior.gather(1, q[:, :, None].expand(-1, -1, 6144)), r[12].flatten(2))
        assert torch.equal(prior[torch.arange(b), addr], r[6])
    return dict(payload_bytes=audit, full_precision_steps=100, batch=b)


@torch.inference_mode()
def experiment(seed, dev):
    base = weights(seed)
    panels, meta = settings((519113, 185459, 930301))
    doc = dict(seed=seed, meta=meta, format=OPTIONS)
    doc["A"] = run_panels(CFB(base, dev), panels, baseline=True)
    for family in "CG":
        router = load_competition(seed, family, dev)
        for mode in "XBDE":
            net = Scoped(base, dev, router) if mode == "X" else Packed(base, dev, router, mode)
            row = run_panels(net, panels)
            doc[family + mode] = row
            row["grades"] = decision(row, doc["A"], doc[family+"X"])
            save(f"results/R3QR/test_{seed}.json", doc)
            print("saved", family, mode, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["smoke", "test"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, nargs="+", default=[1, 2, 3])
    a = parser.parse_args()
    torch.set_num_threads(1)
    if a.action == "smoke":
        save("results/R3QR/checks.json", smoke(a.device))
        print("precision checks passed")
    else:
        for s in a.seed:
            experiment(s, a.device)

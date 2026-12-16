"""Independent one-character inference for the public run3 CFB design.

Reference semantics at 48fda5ce, lane_bench/{layered,circuit_lang3,
circuit_lang6,circuit_lang7,circuit_v1_long}. Uses a private read-only
archive. No saved conversation, network access or training is needed.
"""
import hashlib
import io
import math
import os
from pathlib import Path
import string
import tarfile

import torch

ALPHABET = "\n " + string.ascii_letters + ".,?!':6842" + "\ufffd"
assert len(ALPHABET) == 65
ABC = {c: i for i, c in enumerate(ALPHABET)}
DEPTHS = (65, 404, 404, 404, 404, 65, 6144, 256, 96)
ARCHIVE = "be0c9bca202a243dc32ed1fe5fcd3eb6"


def weights(seed, source=None):
    archive = Path(source or os.environ["CIRCUIT_NETS"])
    with archive.open("rb") as f:
        if not hashlib.file_digest(f, "sha256").hexdigest().startswith(ARCHIVE):
            raise ValueError("Expected the original run3 archive")
        f.seek(0)
        with tarfile.open(fileobj=f, mode="r:") as pack:
            item = pack.getmember(f"v1_run3_CFB_s{seed}.pt")
            if not item.isfile() or item.size > 48_000_000:
                raise ValueError("Unexpected member")
            buf = io.BytesIO(pack.extractfile(item).read())
    return torch.load(buf, weights_only=True, map_location="cpu")


def start(batch, device):
    return tuple(torch.full((batch, n), 0. if i in (0, 7) else 0.5,
                            device=device) for i, n in enumerate(DEPTHS))


class CFB:
    """Keep the full physical state in the nine tensors returned by step.

    The four 5 ms substeps use the same link read. A layer sees the
    middle voltage of each preceding layer across this substep.
    """

    def __init__(self, source, device):
        self.dev = device
        f = lambda name: source[name].to(device, torch.float32)
        self.beta = f("beta")
        self.sig = torch.eye(65, device=device) * (2 * source["in_gain"].sigmoid()).to(device, torch.float32)
        leak = f("in_leak").sigmoid()
        cap = 0.002 + 0.498 * f("in_c").sigmoid()
        self.keep = (-0.005 * leak / cap).exp()
        self.signal = (1 - self.keep) * (self.sig / leak)
        self.gates = [(f(f"banks.{i}.a"), f(f"banks.{i}.b")) for i in range(5)]
        self.cg = f("c_a"), f("c_b")
        self.layers = []
        for i in ("L1", "L2", "L3", "L4", "Lout"):
            g = lambda tag: f(i + "." + tag)
            mat = torch.cat((g("w_up").sigmoid(), g("w_dn").sigmoid())) * g("mask").repeat(2, 1)
            gain = 0.005 / (0.002 * (g("c").sigmoid() * math.log(250.)).exp())
            self.layers.append((mat.contiguous(), g("w_bias").sigmoid(),
                                g("w_leak").sigmoid(), gain))
        self.w = {k[6:]: f(k) for k in source if k.startswith("links.")}
        self.sharp = self.w["temp"].clamp(-4., 6.).exp().view(1, 4, 1)
        self.null = self.w["null"].exp().view(1, 4, 1)
        self.feature = torch.cat([self.w[k + "_f"] for k in "kvwrl"], 1)
        zero = torch.zeros(65, 4, device=device)
        self.letter = torch.cat([(self.w.get(k + "_x", zero) + self.w[k + "_b"]) for k in "kvwrl"], 1)

    @staticmethod
    def gates_at(v, params):
        a, b = params
        return torch.sigmoid(v.repeat(1, 2) * a + b).chunk(2, -1)

    def initial(self, batch):
        return start(batch, self.dev)

    def address(self, key, extras):
        return key

    def read(self, key, prev):
        return (key.unsqueeze(2) @ prev).squeeze(2)

    def input_current(self, x):
        return self.signal.index_select(0, x)

    def key_current(self, x):
        return self.letter.index_select(0, x)

    def bank(self, x, state, extras=None):
        b = len(x)
        prev, kp, prevout = state[-3:]
        prev = prev.view(b, 4, -1, 24)
        kp = kp.view(b, 4, -1)
        feat = (torch.cat(state[1:3], 1) - 0.5) @ self.w["feat"]
        direct, update = (self.key_current(x) + feat @ self.feature).split((356, 48), 1)
        update = torch.tanh(update + (prevout - 0.5) @ self.w["l_o"])
        drive = direct + update @ self.w["l_out"]
        kd, vd, wd, rd = drive.split((256, 92, 4, 4), 1)
        key = torch.softmax(kd.reshape(b, 4, 64) * self.sharp, -1)
        key = self.address(key, extras)
        read = self.read(key, prev)
        out = (read + 0.5 * self.null) / (1 + self.null)
        value = torch.cat((vd.sigmoid().reshape(b, 4, 23), torch.ones_like(key[:, :, :1])), 2)
        eta = wd.sigmoid()
        reset = (8 * rd).sigmoid() * x.eq(0).unsqueeze(-1)
        nxt = self.write(prev, kp, eta, value, reset, extras)
        return (nxt.flatten(1), key.flatten(1), out.flatten(1)), (key, value, eta, reset, read)

    def write(self, prev, kp, eta, value, reset, extras):
        alpha = kp * eta[:, :, None]
        moved = prev + alpha.unsqueeze(-1) * (value.unsqueeze(2) - prev)
        return moved + reset[:, :, None, None] * (0.5 - moved)

    def control_gates(self, x):
        return self.gates

    def step(self, x, state, extras=None):
        gates = self.control_gates(x)
        memory, record = self.bank(x, state, extras)
        pair = self.gates_at(memory[-1], self.cg)
        source = self.input_current(x)
        cells = list(state[:6])
        for _ in range(4):
            v = cells[0] * self.keep + source
            sources = [self.gates_at((v + cells[0]) * 0.5, gates[0])]
            cells[0] = v
            for i, (mat, bias, leak, rate) in enumerate(self.layers, 1):
                if i == 3:
                    sources.append(pair)
                pos, neg = zip(*sources)
                a, b = (torch.cat((*pos, *neg), 1) @ mat.T).chunk(2, 1)
                a = a + bias
                total = a + (b + leak)
                coeff = -total * rate
                v = coeff.exp() * cells[i] - coeff.expm1() * a / total
                if i < 5:
                    sources.append(self.gates_at((v + cells[i]) * 0.5, gates[i]))
                cells[i] = v
        return self.beta * cells[5], tuple(cells) + memory, record


class Player:
    """A replayable CUDA launch for a fixed batch, with a CPU fallback."""

    def __init__(self, net, batch, extras=None, capture=True):
        self.net = net
        self.b = batch
        self.x = torch.zeros(batch, dtype=torch.long, device=net.dev)
        self.extras = extras
        self.state = net.initial(batch)
        self.graph = None
        if self.x.is_cuda and capture:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self._next()
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._next()
            self.reset()

    def reset(self):
        for dst, src in zip(self.state, self.net.initial(self.b)):
            dst.copy_(src)

    def _next(self):
        self.logits, future, self.record = self.net.step(self.x, self.state, self.extras)
        self.choice = self.logits.argmax(-1)
        for dst, src in zip(self.state, future):
            dst.copy_(src)

    def __call__(self, letters):
        self.x.copy_(letters)
        if self.graph is None:
            self._next()
        else:
            self.graph.replay()
        return self.choice

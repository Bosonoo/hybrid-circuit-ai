"""Local, bounded v1.1 conversation. Its only persistent input is one state.

Save a typed binary image of the voltages. The application's text and
pen display are observers. Neither is fed back to the circuit on restore.
"""
from datetime import datetime
import os
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from local_session import DEFAULT, TAGS, digest, clean, trace, HOME
from stream_cfb import Player, weights, ARCHIVE, ALPHABET
from long_visit import prompt
from topic import checksum
from topic_release import factory as earlier
from spelling_train import factory as current

MAGIC = b"HCA.SPEECH.1\n"
PATHS = {"YR": earlier, "Z": current}


def private_folder(layer):
    path = HOME / "sessions" / ("names-" + layer)
    if path.resolve().is_relative_to(HERE.parents[2].resolve()):
        raise ValueError("Choose a private data folder.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def standard(text):
    q = clean(text)
    import re
    pieces = re.findall(r"[A-Za-z]+", q)
    if len(pieces) > 16 or any(len(t) > 12 for t in pieces):
        raise ValueError("Use up to 16 words, at most 12 letters each. Apostrophes split a word.")
    return q


def check_value(i, t):
    if t.is_floating_point():
        lower = -1.0001 if i == 12 else -.0001
        upper = 500.0 if i == 0 else 1.0001
        if not torch.isfinite(t).all() or t.min() < lower or t.max() > upper:
            raise ValueError("Invalid voltage.")
        if i in (13, 17, 18) and t.sum(-1).max() > 1.0001:
            raise ValueError("Invalid charge.")
    elif i in (9, 10) and (t.min() < 0 or t.max() > 6):
        raise ValueError("Invalid context.")
    elif i == 15 and (t.min() < 0 or t.max() > 87):
        raise ValueError("Invalid tick.")


class Session:
    @torch.inference_mode()
    def __init__(self, tag=DEFAULT, batch=1, layer="Z", dev="cpu"):
        if tag not in TAGS or layer not in PATHS or not 1 <= batch <= 128:
            raise ValueError("Unknown circuit or session size.")
        self.tag, self.batch, self.layer, self.dev = tag, batch, layer, dev
        base = weights(int(tag[1]), Path(os.environ.get(
            "CIRCUIT_NETS", Path.home() / "Downloads/v1_run3_nets.tar")))
        self.model = PATHS[layer](tag, dev, source=base)
        self.stream = Player(self.model, batch)
        checks = [ARCHIVE, tag, str(batch), layer, checksum(self.model.router), checksum(self.model.ear)]
        if hasattr(self.model, "bridge"):
            checks.append(checksum(self.model.bridge))
        self.identity = digest(".".join(checks).encode())
        self.clear()
        self.size = sum(x.nbytes for x in self.state)

    @property
    def state(self):
        return self.stream.state

    @torch.inference_mode()
    def clear(self):
        self.stream.reset()

    def dump(self):
        payload = b"".join(x.cpu().contiguous().numpy().tobytes() for x in self.state)
        assert len(payload) == self.size
        return MAGIC + self.identity + digest(self.identity + payload) + payload

    @torch.inference_mode()
    def restore(self, data):
        marker = len(MAGIC)
        if (len(data) != marker + 32 + self.size or data[:marker] != MAGIC
                or data[marker:marker+16] != self.identity):
            raise ValueError("This state is incompatible with the current circuit.")
        if digest(self.identity + data[marker+32:]) != data[marker+16:marker+32]:
            raise ValueError("The saved state has changed or is damaged.")
        recovered = []
        payload = bytearray(data[marker+32:])
        offset = 0
        for i, ref in enumerate(self.state):
            block = payload[offset:offset+ref.nbytes]
            if ref.dtype == torch.bool and max(block) > 1:
                raise ValueError("Invalid bit.")
            t = torch.frombuffer(block, dtype=ref.dtype).view_as(ref)
            check_value(i, t)
            recovered.append(t)
            offset += ref.nbytes
        assert offset == self.size
        for dest, t in zip(self.state, recovered, strict=True):
            dest.copy_(t)

    def save(self):
        if self.batch != 1:
            raise ValueError("Use a single-user session for Save.")
        when = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path = private_folder(self.layer) / f"{self.tag}-{when}.cstate"
        with path.open("xb") as handle:
            handle.write(self.dump())
        return path

    def latest(self):
        if self.batch != 1:
            raise ValueError("Use a single-user session for Resume.")
        files = [p for p in private_folder(self.layer).glob(self.tag+"-*.cstate")
                 if p.is_file() and not p.is_symlink()]
        if not files:
            raise ValueError("No saved state yet. Use Save first.")
        path = max(files, key=lambda p: p.name)
        with path.open("rb") as handle:
            self.restore(handle.read(self.size+128))
        return path

    def reply(self, text):
        answers, caps, heard = self.respond([text])
        return answers[0], caps[0], heard[0]

    @torch.inference_mode()
    def respond(self, lines):
        if len(lines) != self.batch:
            raise ValueError("Expected one message per user.")
        n = self.batch
        lines = [standard(q) for q in lines]
        received, _ = self.model.listen(self.state, torch.arange(n, device=self.dev), lines)
        pending = [prompt(q)[::-1] for q in received]
        code = torch.zeros(n, dtype=torch.long)
        caps = [False] * n
        answers = [""] * n
        running = set(range(n))
        # Preserve the exact state at each emitted newline. The other
        # lanes can be longer. Any dummy ticks in a completed lane are
        # isolated and reversed, including the in-place mutable links.
        suspended = []
        while running:
            closing = []
            for i in running:
                if pending[i]:
                    code[i] = pending[i].pop()
                elif code[i].item() == 0:
                    closing.append(i)
            choice = self.stream(code).cpu().tolist()
            running.difference_update(closing)
            if closing and running:
                ids = torch.tensor(closing, device=self.dev)
                suspended.append((ids, tuple(v.index_select(0, ids) for v in self.state)))
            for i in running:
                if pending[i]:
                    continue
                c = choice[i]
                if c == 0 or len(answers[i]) == 95:
                    caps[i] = c != 0
                    code[i] = 0
                else:
                    answers[i] += ALPHABET[c]
                    code[i] = c
        for ids, snap in suspended:
            for dest, saved in zip(self.state, snap, strict=True):
                dest.index_copy_(0, ids, saved)
        return answers, caps, received

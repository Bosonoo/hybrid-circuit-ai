"""R3S. One continuous v1.1 circuit with compressed R3QR E links.

The interface submits just one string at a time per user. All former
events are available to the model only through its bounded state.
Snapshots contain raw tensors, an architecture/weights tag and a digest.
"""
from datetime import datetime
import hashlib
import os
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from quiet_bits import Packed
from stream_cfb import weights, ALPHABET, ABC, ARCHIVE
from word_competition import load_competition
from route_train import HOME, encode
from long_visit import prompt
from gesture_train import checksum

DEFAULT = "C1"
TAGS = tuple(f+s for f in "CG" for s in "123")
PEN = {"6": (1, 0), "8": (0, -1), "4": (-1, 0), "2": (0, 1)}
MAGIC = b"CSTATE.E.1\n"


def trace(reply):
    """Show only numeric steps the circuit actually emitted."""
    _, split, digits = reply.rpartition(":")
    digits = digits.strip()
    if not split or not digits or any(c not in PEN for c in digits):
        return ()
    line = [(0, 0)]
    for d in digits:
        x, y = line[-1]
        dx, dy = PEN[d]
        line.append((x+dx, y+dy))
    return tuple(line)


def private_folder():
    path = HOME / "sessions" / "conversation"
    if path.resolve().is_relative_to(HERE.parents[2].resolve()):
        raise ValueError("Choose a private data folder.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def clean(q):
    # Typography only. Reject unsupported characters rather than silently
    # altering the user's meaning or adding hidden prompt words.
    q = q.strip().replace("\u2019", "'").replace("\u2018", "'")
    if not 1 <= len(q) <= 80 or any(c not in ABC or c in "\n\ufffd" for c in q):
        raise ValueError("Use 1 to 80 English letters, spaces or . , ? ! '  :  6 8 4 2")
    return q


def digest(data):
    return hashlib.blake2b(data, digest_size=16).digest()


class Session:
    @torch.inference_mode()
    def __init__(self, tag=DEFAULT, batch=1):
        if tag not in TAGS or not 1 <= batch <= 128:
            raise ValueError("Unknown circuit or session size.")
        self.tag = tag
        self.batch = batch
        seed = int(tag[1])
        base = weights(seed, Path(os.environ.get("CIRCUIT_NETS",
                                                Path.home() / "Downloads/v1_run3_nets.tar")))
        routing = load_competition(seed, tag[0], "cpu")
        self.model = Packed(base, "cpu", routing, "E")
        self.identity = digest(f"E1.{ARCHIVE}.{tag}.{checksum(routing)}.{batch}".encode())
        self.clear()
        self.size = sum(x.nbytes for x in self.state)

    @torch.inference_mode()
    def clear(self):
        self.state = self.model.initial(self.batch)

    def dump(self):
        payload = b"".join(x.contiguous().numpy().tobytes() for x in self.state)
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
        data = bytearray(data[marker+32:])
        offset = 0
        for i, ref in enumerate(self.state):
            block = data[offset:offset+ref.nbytes]
            if ref.dtype == torch.bool and max(block) > 1:
                raise ValueError("Invalid bit.")
            t = torch.frombuffer(block, dtype=ref.dtype).view_as(ref).clone()
            if t.is_floating_point():
                if not torch.isfinite(t).all() or t.min() < -.0001 or t.max() > (500 if i==0 else 1.0001):
                    raise ValueError("Invalid voltage.")
            elif i in (9, 10) and (t.min() < 0 or t.max() > 6):
                raise ValueError("Invalid context.")
            elif i == 12 and t.max() > 254:
                raise ValueError("Invalid quiet link.")
            recovered.append(t)
            offset += ref.nbytes
        self.state = tuple(recovered)

    def save(self):
        when = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path = private_folder() / f"{self.tag}-{when}.cstate"
        with path.open("xb") as handle:
            handle.write(self.dump())
        return path

    def latest(self):
        candidates = [p for p in private_folder().glob(self.tag+"-*.cstate")
                      if p.is_file() and not p.is_symlink()]
        if not candidates:
            raise ValueError("No saved state yet. Use Save first.")
        path = max(candidates, key=lambda p: p.name)
        with path.open("rb") as f:
            self.restore(f.read(self.size+128))
        return path

    def reply(self, text):
        if self.batch != 1:
            raise ValueError("Use respond for batches.")
        answers, caps = self.respond([text])
        return answers[0], caps[0]

    @torch.inference_mode()
    def respond(self, lines):
        if len(lines) != self.batch:
            raise ValueError("Expected one message per user.")
        lines = [clean(q) for q in lines]
        queries = [prompt(q) for q in lines]
        self.model.message(self.state, torch.arange(self.batch), encode(lines, "cpu"))
        pos = [0] * self.batch
        done = [False] * self.batch
        caps = [False] * self.batch
        replies = [""] * self.batch
        # Each row includes the final generated newline before it is allowed
        # to stop. Already finished rows get no further transitions.
        letters = [q[0] for q in queries]
        while not all(done):
            code = torch.tensor(letters)
            logits, state, _ = self.model.step(code, self.state)
            if any(done):
                inactive = torch.tensor(done)
                state = tuple(torch.where(inactive.view((-1,)+(1,)*(v.ndim-1)), old, v)
                              for old, v in zip(self.state, state, strict=True))
            self.state = state
            for i, pred in enumerate(logits.argmax(-1).tolist()):
                if done[i]:
                    continue
                pos[i] += 1
                if pos[i] < len(queries[i]):
                    letters[i] = queries[i][pos[i]]
                elif letters[i] == 0:
                    done[i] = True
                elif pred == 0 or len(replies[i]) >= 96:
                    caps[i] = pred != 0
                    letters[i] = 0
                else:
                    replies[i] += ALPHABET[pred]
                    letters[i] = pred
        return replies, caps

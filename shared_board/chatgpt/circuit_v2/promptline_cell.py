"""PROMPTLINE. Listen to the current turn through the same writer that will answer."""
from contextlib import contextmanager
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from torch import nn
import cantilever_material as sensor
from stagebox_run import cell, earlier, fingerprint, torch

ARMS = ("equal", "together")


def combine(obs, volts, projection):
    # Keep the writer's original 39 surface currents and the bank response at 39.
    # The fitted reader's existing input adapter selects the middle layer.
    x, _, valid = obs
    if (x.shape != (*valid.shape, 136) or volts.shape != (*valid.shape, 640)
            or projection.shape != (640, 96)):
        raise ValueError("Incorrect number of contacts or projection size")
    current = cell.rms(volts @ projection, valid)
    isolated = torch.cat((x[:, :, :39], torch.zeros_like(x[:, :, 39:40]), current), 2)
    return sensor.paired(obs, (isolated, valid)), isolated


class Listen(nn.Module):
    """A single turn. No words emitted by the writer can affect this decision."""
    def __init__(self, command, p, length, indices, neutral=False):
        super().__init__()
        assert length >= 3 and indices and all(0 < k < length - 1 for k in indices)
        assert sorted(set(indices)) == indices
        self.command = command
        self.register_buffer("projection", p)
        self.length = length
        self.indices = indices
        self.incoming = []
        self.mark = None
        self.neutral = neutral

    def capture(self, layer, args, output):
        if self.mark is None:
            if len(self.incoming) >= self.length:
                raise RuntimeError("Received an extra piece before the decision")
            v = output[0]
            assert v.shape == (1, 1, 640)
            self.incoming.append(v.detach().clone())

    def forward(self, obs, cut=False):
        if self.mark is not None or len(self.incoming) != self.length:
            raise RuntimeError("Missing inputs or repeated command decision")
        volts = torch.cat(self.incoming, 1)[:, self.indices]
        paired, x = combine(obs, volts, self.projection)
        self.mark = dict(volts=fingerprint(volts), signals=fingerprint(x),
                         words=len(self.indices), features=fingerprint(obs[0]))
        self.incoming.clear()
        if self.neutral:
            return self.command(obs, cut)
        # After the existing DUOLOGUE input adapter, verify what the fitted module
        # actually receives. A plain unadapted Response would ignore the middle view.
        received = []
        def confirm(_, args):
            received.append(args[0])
        tap = self.command.register_forward_pre_hook(confirm)
        try:
            output = self.command(paired, cut)
        finally:
            tap.remove()
        (used, _, mask), = received
        assert torch.equal(used[:, :, :40], obs[0][:, :, :40])
        assert torch.equal(used[:, :, 40:], x[:, :, 40:]) and torch.equal(mask, obs[2])
        return output


@contextmanager
def listening(author, command, p, line, fresh, neutral=False):
    prefix, positions = cell.align(author.lex, line)
    k = int(not fresh)
    reader = Listen(command, p, len(prefix) - k, [q - k for q in positions], neutral).eval()
    old = author.command
    handle = author.net.writer.base.layers[5].register_forward_hook(reader.capture)
    try:
        author.command = reader
        yield reader
        assert reader.mark is not None and not reader.incoming
    finally:
        handle.remove()
        author.command = old


@torch.no_grad()
def say(author, command, p, line, prior, neutral=False):
    with listening(author, command, p, line, prior is None, neutral) as relay:
        reply, state, scores = earlier.runline(author, line, prior)
    return reply, state, scores, relay.mark

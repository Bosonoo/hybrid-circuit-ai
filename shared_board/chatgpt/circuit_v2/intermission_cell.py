"""INTERMISSION. Return the existing command current to the local spelling trace."""
from contextlib import contextmanager
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import endcap_cell as edge
from pilothouse_cell import Actor, torch, nn
from intermission_cases import ARMS


def share(order):
    """Same current as pilothouse_cell.offer. No role, task id or answer supplied."""
    p = order.softmax(1)
    v = p.topk(2, dim=1).values.square()
    return (v[:, :1] - v[:, 1:]) * (p.argmax(1) >= 2)[:, None]


def scale(source, mode):
    if mode == "coupled": return source
    if mode == "complement": return 1. - source
    if mode == "forward": return torch.ones_like(source)
    if mode == "normal": return torch.zeros_like(source)
    raise ValueError(mode)


class Relay(nn.Module):
    """One local input per reply. Persistent state must supply this inside a word."""
    def __init__(self, origin, mode):
        super().__init__()
        assert origin.arm == "carry" and mode in ARMS
        self.arm = "carry"
        self.origin = origin
        self.mode = mode
        self.offer = None
        self.samples = None
        self.steps = 0

    def receive(self, _, inputs, out):
        self.offer = share(out[0])
        self.steps += 1

    def forward(self, x, old):
        if self.offer is None:
            raise RuntimeError("No live command signal in the current reply")
        assert self.offer.shape == (len(x), 1)
        y, _, delta = self.origin(x, old)
        boost = edge.excitation(x, old, "forward") * scale(self.offer, self.mode)
        result = y + boost
        if self.samples is not None:
            assert torch.isfinite(boost).all() and (boost >= 0).all() and boost.max() <= 24
            if not x[:, -1].count_nonzero() or not old.count_nonzero():
                assert not boost.count_nonzero()
            self.samples.append((float(boost.max()), int(y.argmax(1)[0]), int(result.argmax(1)[0])))
        return result, result.softmax(1)[:, 2:], delta + boost


@contextmanager
def linked(actor, mode):
    """Route the live decision at its source, independent of all examiner channels."""
    author = actor.author
    net = author.net
    base = net.treadle
    assert author.variant == "joint" and not isinstance(base, Relay)
    names = list(map(id, net.parameters()))
    unit = Relay(base, mode).eval()
    handle = author.command.register_forward_hook(unit.receive)
    try:
        net["treadle"] = unit
        assert list(map(id, net.parameters())) == names and not any(v.requires_grad for v in net.parameters())
        yield unit
    finally:
        net["treadle"] = base
        handle.remove()
        unit.offer = None
        unit.samples = None


class Screen(Actor):
    """Keep the extra scalar in Speech.mode through pauses and saved keyboard states."""
    def preview(self, w, prime=None):
        module = self.author.net.treadle
        assert isinstance(module, Relay)
        old = w.speech
        if old.previous == 2 and prime is not None:
            assert old.mode.shape == (1,4) and module.offer is not None
            stay = torch.cat((old.mode, module.offer), 1)
        else:
            assert old.mode.shape == (1,5)
            stay = old.mode
            module.offer = stay[:, 4:]
            w = w._replace(speech=old._replace(mode=stay[:, :4]))
        result = super().preview(w, prime)
        module.offer = None
        return result._replace(speech=result.speech._replace(mode=stay))

"""R3B. A bounded pair operator inside the existing visual circuit."""
from collections import namedtuple
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gesture_model import Unit, H, ROW
from gesture_world import Panels
from row_capacity import model as base_model
from gesture_train import checksum, HOME, OUT

TOKENS, WIDTH, EMB = 10, 12, 10
State = namedtuple("State", "body preview")
Packet = namedtuple("Packet", "tail tokens pixels")
Sizes = {"C": (48, 40), "G": (36, 42)}


class Controller(nn.Module):
    """A current line, including its spacing and punctuation conventions.

    Every token contributes a candidate. There is no separate input of
    the two operands, which teacher gesture was right, or the action type.
    """
    def __init__(self, family):
        super().__init__()
        w, k = Sizes[family]
        self.letter = nn.Embedding(32, EMB, padding_idx=0)
        self.token = Unit(family, WIDTH*EMB, w)
        self.pool = nn.Linear(w, 5)
        self.hear = Unit(family, 4*w, k)
        self.drive = nn.Linear(k, 5)
        self.register_buffer("upper", torch.ones(TOKENS, TOKENS, dtype=torch.bool).triu(1))
        with torch.no_grad():
            self.drive.bias.zero_()
            self.drive.bias[0] = .65

    def forward(self, words):
        on = words[..., 0] != 0
        response = self.token(self.letter(words).tanh().flatten(-2))
        pool = self.pool(response)
        score = pool[..., 0]
        candidates = on.unsqueeze(-1) & on.unsqueeze(-2) & self.upper
        pair = (score.unsqueeze(-1)+score.unsqueeze(-2))*2.
        prob = pair.masked_fill(~candidates, -1e4).flatten(-2).softmax(-1).view_as(pair)
        prob = prob * candidates
        # Each unordered pair contributes at most once.
        flow = prob + prob.transpose(-1,-2)
        weights = pool[..., 1:].transpose(-1,-2).masked_fill(~on.unsqueeze(-2), -1e4).softmax(-1)
        signal = self.hear((weights @ response).flatten(-2))
        phase = (2.*self.drive(signal)).softmax(-1)
        return flow, phase


def flux(image, access, flow, present):
    """Net exchange over all possible pairs, independently per head.

    If word a addresses row i and word b addresses row j then i receives
    g*(x[j]-x[i]) and j receives the opposite. The off-diagonal masses
    sum to at most one over unordered pairs. Both sites must be occupied.
    The update is a convex average of row permutations even if different
    tokens coincide at a terminal.
    """
    signals = access @ image
    seen = (access @ present).clamp(0., 1.)
    weights = flow[:, None] * seen * seen.transpose(-1, -2)
    inner = weights @ signals - signals * weights.sum(-1, keepdim=True)
    return access.transpose(-1, -2) @ inner


class Workshop(nn.Module):
    def __init__(self, body, controller):
        super().__init__()
        self.body = body.requires_grad_(False)
        self.control = controller

    def initial(self, b):
        body = self.body.initial(b)
        return State(body, torch.zeros_like(body.links[..., :16]))

    @torch.no_grad()
    def terminals(self, words):
        # Apply the same three-letter factorization to every token. No
        # test-vocabulary list or table of valid pairs in the model.
        body = self.body
        taps = body.abc[words[..., :3].long()].flatten(-2)
        left = body.left(taps[..., :64]).unflatten(-1, (H, 8)).argmax(-1)
        right = body.right(taps[..., 64:]).unflatten(-1, (H, 8)).argmax(-1)
        index = (left*8+right).transpose(-1, -2)
        out = taps.new_zeros(*index.shape, ROW)
        return out.scatter_(-1, index[..., None], 1.)

    def advance(self, st, inputs, pair, mode, addresses, limit):
        key, value, hear, see = inputs
        old, preview = st
        next_body = self.body.update(old, key, value, hear, see)
        image = old.links[..., :16]
        proposed = image + limit*flux(image, addresses, pair, old.links[..., -1:])
        # Normal sensation, a real change, a possible change, leave both
        # alone, or read the possibility. The channels have no direct
        # action targets. Only consequences are scored in training.
        ordinary, real, pretend, idle, use = mode[:, :, None, None, None].unbind(1)
        served = torch.lerp(image, preview, use)
        current = torch.cat((served, old.links[..., 16:]), -1)
        new = torch.lerp(old.links, next_body.links, ordinary)
        updated = new[..., :16] + real*(proposed-image)
        live = torch.cat((updated, new[..., 16:]), -1)
        temporary = (ordinary*next_body.links[..., :16] + (real+pretend)*proposed
                     + (idle+use)*preview)
        # Only ordinary sensory events charge new pending terminals.
        e = ordinary[:, :, 0, 0]
        other = next_body._replace(links=live, eligible_word=next_body.eligible_word*e,
                                   eligible_visual=next_body.eligible_visual*e)
        return current, State(other, temporary)

    def forward(self, packet, state=None, limit=1., train_point=False):
        tail, words, pixels = packet
        b, t = tail.shape[:2]
        with torch.no_grad():
            base = self.body.signals(Panels(tail.long(), pixels, tail.new_ones(b,t)))
            hear, see = self.body.eligibility(base)
            addresses = self.terminals(words)
        pair, phase = self.control(words.long())
        st = self.initial(b) if state is None else state
        memory = []
        for j in range(t):
            activations = base.key[:,j], base.value[:,j], hear[:,j], see[:,j]
            prior, st = self.advance(st, activations, pair[:,j], phase[:,j], addresses[:,j], limit)
            memory.append(prior)
        links = torch.stack(memory, 1)
        if train_point:
            # Exactly the existing positional comparison, without computing
            # spelling and pen scores which receive no training targets.
            stored = (base.key.unsqueeze(-2) @ links).squeeze(-2)
            x = F.normalize(stored[..., :16].flatten(-2), dim=-1, eps=1e-5)
            y = F.normalize(base.objects, dim=-1, eps=1e-5)
            strength = stored[..., -1].mean(2, keepdim=True)
            temp = self.body.temperature.clamp(1., 4.).exp()
            sim = (x.unsqueeze(2)*y).sum(-1) * strength
            return temp * torch.cat((sim, self.body.unknown.expand_as(strength)), -1), st
        return self.body.read(base.objects, base.key, base.value, links), st


def create(tag, device, train=False, code="R3B"):
    with torch.no_grad():
        body = base_model(tag, "cpu", "D").to(device)
    torch.manual_seed(918311+int(tag[-1]))
    listener = Controller(tag[0]).to(device)
    if not train:
        fit = json.loads((OUT / code / f"{tag}_fit.json").read_text(encoding="utf-8"))
        listener.load_state_dict(torch.load(HOME / code / f"{tag}.pt", map_location=device, weights_only=True))
        assert checksum(listener)==fit["model"] and checksum(body)==fit["body"]
    return Workshop(body, listener).train(train)

"""Attachment points on the frozen LFM3 backbone, every one starting switched off (HANDOFF build step 2).

Nothing in Liquid's code or weights is edited: the parts hang on PyTorch forward hooks and live in their own
file (parts/*.safetensors). With every gate at zero the model must give exactly stock LFM3's outputs; the
identity check (identity_check.py) proves it.

  side branch   beside one backbone layer (default 14, a full-attention layer): the future liquid layer's slot.
                h <- h + alpha * W_out tanh(W_in rmsnorm(h)),  alpha = 0 at the start.
  motor head    reads the final normed hidden state; its last layer starts at zero, so it outputs exactly 0.
  body door     reserved spare token ids (125033-125040): their embeddings are replaced by a projector's
                output. With none of those ids in the input it touches nothing.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

FIRST_SPARE_ID = 125_033                 # the tokenizer's highest id is 125,032; the table has 128,000 rows
BODY_IDS = list(range(FIRST_SPARE_ID, FIRST_SPARE_ID + 8))


class SideBranch(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16):
        super().__init__()
        self.w_in = nn.Linear(d_model, d_state, bias=False)
        self.w_out = nn.Linear(d_state, d_model, bias=False)
        self.alpha = nn.Parameter(torch.zeros(1))          # the gate: closed at the start
        nn.init.normal_(self.w_in.weight, std=d_model ** -0.5)
        nn.init.normal_(self.w_out.weight, std=0.02)

    def forward(self, h):
        x = F.rms_norm(h, (h.shape[-1],))
        return h + self.alpha * self.w_out(torch.tanh(self.w_in(x)))


class MotorHead(nn.Module):
    """Reads the final hidden state; outputs the circuit's two command currents (step 4 trains it)."""

    def __init__(self, d_model: int, d_hidden: int = 64, n_out: int = 2):
        super().__init__()
        self.fc = nn.Linear(d_model, d_hidden)
        self.out = nn.Linear(d_hidden, n_out)
        nn.init.zeros_(self.out.weight)                    # starts at exactly zero
        nn.init.zeros_(self.out.bias)

    def forward(self, h):
        return self.out(torch.tanh(self.fc(h)))


class BodyProjector(nn.Module):
    """Turns a body feature vector into a token embedding for a reserved id (step 4 trains it)."""

    def __init__(self, d_feat: int, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_feat, d_model)

    def forward(self, f):
        return self.proj(f)


class Attachments(nn.Module):
    def __init__(self, d_model: int = 2048, layer: int = 14, d_state: int = 16, d_feat: int = 32):
        super().__init__()
        self.layer = layer
        self.branch = SideBranch(d_model, d_state)
        self.motor = MotorHead(d_model)
        self.body = BodyProjector(d_feat, d_model)
        self.handles = []
        self.body_features = None          # [n_body_tokens, d_feat] for the next forward, when used
        self.stats = dict(forwards=0, branch_calls=0, motor_calls=0, motor_max_abs=0.0, body_ids_seen=0)
        self.last_motor = None

    # ---- hooks ----
    def _branch_hook(self, module, args, output):
        self.stats["branch_calls"] += 1
        return self.branch(output)

    def _motor_hook(self, module, args, output):
        self.stats["motor_calls"] += 1
        with torch.no_grad():
            m = self.motor(output)
        self.last_motor = m
        self.stats["motor_max_abs"] = max(self.stats["motor_max_abs"], float(m.abs().max()))
        return None                                     # read only

    def _embed_hook(self, module, args, output):
        self.stats["forwards"] += 1
        ids = args[0]
        mask = (ids >= BODY_IDS[0]) & (ids <= BODY_IDS[-1])
        n = int(mask.sum())
        if n == 0:
            return None                                 # nothing to replace: output untouched
        self.stats["body_ids_seen"] += n
        if self.body_features is None:
            raise ValueError("body tokens in the input but no body_features set")
        out = output.clone()
        out[mask] = self.body(self.body_features[:n].to(out.dtype)).to(out.dtype)
        return out

    def install(self, model):
        lm = language_model(model)
        p = next(lm.parameters())
        self.to(device=p.device, dtype=p.dtype)
        self.handles = [
            lm.layers[self.layer].register_forward_hook(self._branch_hook),
            lm.embedding_norm.register_forward_hook(self._motor_hook),     # the final norm before the LM head
            lm.embed_tokens.register_forward_hook(self._embed_hook),
        ]
        return self

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def save(self, path):
        from safetensors.torch import save_file
        save_file({k: v.detach().float().cpu().contiguous() for k, v in self.state_dict().items()}, str(path))


def language_model(model):
    """The LFM3 text backbone (Lfm3Model) inside the omni model."""
    return model.model.language_model

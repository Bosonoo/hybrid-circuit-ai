"""A character model made of one gate-coupled circuit (model/gpu_circuit.py).

How a character goes in and comes out, by the circuit's own rules:

  in    Each character has its own input node. While the character lasts, a current is
        pushed into that node, the way commands push current into W and D.
  out   Each character has its own output node. The reader takes the node with the
        highest voltage as the circuit's guess for the next character. For training,
        the voltages are turned into probabilities with one number, beta:
        p = softmax(beta * v_out). Nothing else sits between the circuit and the text.
  time  A character lasts steps_per_char exact steps of dt (2 x 10 ms by default).

Every weight is a conductance, every node is a capacitor, and every node other than
the inputs is gated by every node's gate signal.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from model.circuit import K_MAX
from model.gpu_circuit import GateCircuit, _logit


class CircuitLM(nn.Module):
    """nodes = vocab_size input nodes + hidden nodes + vocab_size output nodes."""

    def __init__(self, vocab_size, nodes, seed=0, cap_min=0.002, cap_max=0.5, in_drive=0.3, slow_share=0.15,
                 device="cpu"):
        super().__init__()
        V, n = int(vocab_size), int(nodes)
        if n < 2 * V + 8:
            raise ValueError(f"{n} nodes is too few for {V} characters in and {V} out")
        self.V, self.n = V, n
        gc = GateCircuit.dense(n, seed=seed, cap_min=cap_min, cap_max=cap_max, device=device)
        g = torch.Generator(device=device).manual_seed(seed + 1)
        rows = torch.ones(n, 1, device=device, dtype=gc.w_up.dtype)
        rows[:V] = 0.0                                          # nothing gates an input node

        def randn(*shape, dtype=torch.float64):
            return torch.randn(*shape, generator=g, device=device, dtype=dtype)

        with torch.no_grad():
            # input nodes: quick, held near ground by a strong leak, moved only by their character's current
            gc.c[:V] = -8.0
            gc.w_leak[:V] = _logit(0.9)
            gc.bias_on[:V] = 0.0
            # an input node's gate signal opens only while its character is present, and its links
            # start strong: one character is the whole input, so it must count as much as all the rest
            gc.a[:V] = 12.0
            gc.b[:V] = -6.0
            for w in (gc.w_up, gc.w_dn):
                w[:, :V] = _logit(in_drive) + randn(n, V, dtype=torch.float32).to(w.dtype)
            # the other nodes: mostly quicker than a character (a few ms), with a share of slow
            # ones (around 0.1 s and more) that can hold context
            gc.c[V:] = -4.0 + randn(n - V)
            slow = V + torch.randperm(n - 2 * V, generator=g, device=device)[: int(slow_share * (n - 2 * V))]
            gc.c[slow] = 1.5 * randn(len(slow))
        gc.mask_up, gc.mask_dn = rows, rows.clone()
        self.gc = gc
        self.in_gain = nn.Parameter(torch.zeros((), device=device, dtype=torch.float64))   # current = K_MAX * sigmoid
        self.beta = nn.Parameter(torch.tensor(8.0, device=device, dtype=torch.float64))

    @staticmethod
    def trainable_count(vocab_size, nodes):
        """Numbers that training can change: gated links into the non-input nodes, plus per-node values."""
        return 2 * (nodes - vocab_size) * nodes + 5 * nodes + 2

    @property
    def links(self):
        return 2 * (self.n - self.V) * self.n + 2 * self.n - self.V

    def rest_state(self, B, dtype=torch.float32):
        v = torch.full((B, self.n), 0.5, dtype=dtype, device=self.beta.device)
        v[:, :self.V] = 0.0
        return v

    def chunk_loss(self, x, y, v, steps_per_char=2, dt=0.01):
        """x, y: (B, L) characters in and the characters that follow them. v: (B, n) state.

        Returns bits per character over the chunk, and the state after it.
        """
        P = self.gc.physical(state_dtype=v.dtype)
        k = (K_MAX * torch.sigmoid(self.in_gain)).to(v.dtype)
        beta = self.beta.to(v.dtype)
        total = 0.0
        for t in range(x.shape[1]):
            I = F.one_hot(x[:, t], self.n).to(v.dtype) * k
            for _ in range(steps_per_char):
                v = self.gc.step(v, I, dt, P)
            total = total + F.cross_entropy(beta * v[:, -self.V:], y[:, t], reduction="sum")
        return total / (x.numel() * math.log(2.0)), v

    @torch.no_grad()
    def generate(self, vocab, prompt, n_chars=300, temperature=0.8, steps_per_char=2, dt=0.01, seed=0):
        """Feed the prompt, then let the circuit write: each character it picks is fed back in."""
        dev = self.beta.device
        g = torch.Generator(device=dev).manual_seed(seed)
        v = self.rest_state(1)
        P = self.gc.physical(state_dtype=v.dtype)
        k = (K_MAX * torch.sigmoid(self.in_gain)).to(v.dtype)
        out = vocab.encode(prompt).tolist()
        n_prompt = len(out)
        for i in range(n_prompt + n_chars - 1):
            I = F.one_hot(torch.tensor([out[i]], device=dev), self.n).to(v.dtype) * k
            for _ in range(steps_per_char):
                v = self.gc.step(v, I, dt, P)
            if i >= n_prompt - 1:
                p = torch.softmax(self.beta.to(v.dtype) * v[:, -self.V:] / temperature, dim=-1)
                out.append(int(torch.multinomial(p, 1, generator=g)))
        return vocab.decode(out)

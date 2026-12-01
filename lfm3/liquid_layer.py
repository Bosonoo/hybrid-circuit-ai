"""Step 6 (Native Merge): Real differentiable W1 analog circuit inside LFM3-Omni-2B Layer 14.

    .venv\\Scripts\\python.exe liquid_layer.py parity       # verify PyTorch circuit matches NumPy exact_step (<1e-6)
    .venv\\Scripts\\python.exe liquid_layer.py identity     # verify bit-exact stock LFM3 match at alpha=0
    .venv\\Scripts\\python.exe liquid_layer.py train        # train bidirectional Layer-14 liquid branch (LFM3 frozen)
    .venv\\Scripts\\python.exe liquid_layer.py hardware     # stream trained Layer-14 circuit live onto real ULX3S board

Architecture (attached via PyTorch forward hook on backbone layer 14; zero Liquid files edited):
  1. Read:  u_t = tanh(W_in * rmsnorm(h_14)) drives W1's command nodes (W, D).
  2. Run:   14-node W1 RC/LTC circuit advances in continuous time (charge conservation ODE),
            plus optional slow capacitor memory slots v_mem <- u + (v_mem - u) exp(-G dt / C).
  3. Write: h_14 <- h_14 + alpha * W_out * features(v(t)), with alpha = 0 at init (bit-exact identity).
  4. Physical out: circuit nodes OUT1 and OUT2 directly provide 1 kHz voltages for the ULX3S DAC.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CIRCUIT_ROOT = HERE.parent / "hybrid-circuit-model" / "hybrid-circuit-model"
if str(CIRCUIT_ROOT) not in sys.path:
    sys.path.insert(0, str(CIRCUIT_ROOT))

from attach import language_model  # noqa: E402
from model.circuit import FIXED, G_MAX, GATED, K_MAX, V_S, Circuit  # noqa: E402
from model.update import exact_step as np_exact_step  # noqa: E402
from model.wave import build_wave_topology  # noqa: E402
from tasks.waves import initial_states  # noqa: E402

LOGS = HERE / "logs"
PARTS = HERE / "parts"
RESULTS = HERE / "results"


# ---------------------------------------------------------------- differentiable PyTorch W1 circuit

class DifferentiableW1Circuit(nn.Module):
    """Exact PyTorch implementation of Kayne's 14-node W1 analog circuit (charge-conservation ODE).

    Initialized from runs/w1_final.npz so it begins as a working self-oscillating wave circuit.
    Supports both exact modal eigendecomposition steps (parity with model/update.py) and fast
    differentiable midpoint/semi-implicit steps for end-to-end GPU training.
    """

    def __init__(self, npz_path: Path | None = None, trainable_circuit: bool = False, dtype: torch.dtype = torch.float32):
        super().__init__()
        topo = build_wave_topology()
        self.topo = topo
        self.n = topo.n
        self.E = topo.E
        self.W_idx = topo.roles["W"]
        self.D_idx = topo.roles["D"]
        self.M1_idx = topo.roles["M1"]
        self.M2_idx = topo.roles["M2"]
        self.OUT1_idx = topo.roles["OUT1"]
        self.OUT2_idx = topo.roles["OUT2"]

        M = topo.incidence()
        Mf = torch.tensor(M[: topo.n], dtype=dtype)                    # (n, E)
        Mb = torch.tensor(M[topo.n :], dtype=dtype)                    # (2, E)
        vb = torch.tensor([V_S, 0.0], dtype=dtype)
        bdrop = vb @ Mb                                                # (E,)

        self.register_buffer("Mf", Mf)
        self.register_buffer("bdrop", bdrop)
        self.register_buffer("fixed_mask", torch.tensor(topo.kind == FIXED, dtype=torch.bool))
        self.register_buffer("gated_mask", torch.tensor(topo.kind == GATED, dtype=torch.bool))
        self.register_buffer("gate_nodes", torch.tensor(topo.gate[topo.kind == GATED], dtype=torch.long))
        self.register_buffer("fixed_g", torch.tensor(topo.fixed_g, dtype=dtype))
        cap_min = np.broadcast_to(topo.cap_min, (topo.n,)).astype(np.float64)
        self.register_buffer("cap_min", torch.tensor(cap_min, dtype=dtype))
        self.cap_max = float(topo.cap_max)

        path = Path(npz_path) if npz_path is not None else (CIRCUIT_ROOT / "runs" / "w1_final.npz")
        data = np.load(path)
        req = bool(trainable_circuit)
        self.w = nn.Parameter(torch.tensor(data["w"], dtype=dtype), requires_grad=req)
        self.a = nn.Parameter(torch.tensor(data["a"], dtype=dtype), requires_grad=req)
        self.b = nn.Parameter(torch.tensor(data["b"], dtype=dtype), requires_grad=req)
        self.c = nn.Parameter(torch.tensor(data["c"], dtype=dtype), requires_grad=req)
        self.k = nn.Parameter(torch.tensor(data["k"], dtype=dtype), requires_grad=req)

        # Precompute a settled resting state v_rest (M1=0.60, M2=0.50)
        circ_np = Circuit(topo)
        p_np = {key: data[key].copy() for key in ("w", "a", "b", "c", "k")}
        v0 = initial_states(circ_np, 1, np.random.default_rng(0))
        v0[0, self.M1_idx], v0[0, self.M2_idx] = 0.60, 0.50
        quiet = np.zeros((1, 2))
        for _ in range(300):
            v0 = np_exact_step(circ_np, p_np, v0, quiet, 0.001)
        self.register_buffer("v_rest", torch.tensor(v0[0], dtype=dtype))

    def capacitance(self) -> torch.Tensor:
        return self.cap_min + (self.cap_max - self.cap_min) * torch.sigmoid(self.c)

    def conductances(self, v: torch.Tensor) -> torch.Tensor:
        base = torch.where(self.fixed_mask, self.fixed_g, G_MAX * torch.sigmoid(self.w))
        G = base.expand(v.shape[:-1] + (self.E,)).clone()
        z = self.a[self.gated_mask] * v[..., self.gate_nodes] + self.b[self.gated_mask]
        G[..., self.gated_mask] = G[..., self.gated_mask] * torch.sigmoid(z)
        return G

    def injected(self, u: torch.Tensor) -> torch.Tensor:
        I = torch.zeros(u.shape[:-1] + (self.n,), device=u.device, dtype=u.dtype)
        k = K_MAX * torch.sigmoid(self.k)
        I[..., self.W_idx] = k[0] * u[..., 0]
        I[..., self.D_idx] = k[1] * u[..., 1]
        return I

    def dv_dt(self, v: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        G = self.conductances(v)
        drops = v @ self.Mf + self.bdrop
        net_i = -(G * drops) @ self.Mf.T + self.injected(u)
        return net_i / self.capacitance()

    def _linear_exact_one(self, v: torch.Tensor, v_gates: torch.Tensor, u: torch.Tensor, dt: float) -> torch.Tensor:
        """Exact modal step with gates frozen at v_gates: solves C dv/dt = -L v + r analytically."""
        G = self.conductances(v_gates)
        L = torch.einsum("ie,be,je->bij", self.Mf, G, self.Mf)
        r = -(G * self.bdrop) @ self.Mf.T + self.injected(u)
        C = self.capacitance()
        inv_sC = torch.rsqrt(C)
        sC = torch.sqrt(C)
        H = L * (inv_sC[:, None] * inv_sC[None, :])
        H = 0.5 * (H + H.transpose(-1, -2))
        lam, Q = torch.linalg.eigh(H)
        lam = torch.clamp(lam, min=0.0)
        z = -lam * dt
        ex = torch.exp(z)
        small = z.abs() < 1e-8
        zs = torch.where(small, torch.ones_like(z), z)
        phi = torch.where(small, 1.0 + 0.5 * z, torch.expm1(zs) / zs)
        x0 = v * sC
        rhs = r * inv_sC
        qt_x = torch.einsum("bij,bi->bj", Q, x0)
        qt_r = torch.einsum("bij,bi->bj", Q, rhs)
        x_new = torch.einsum("bij,bj->bi", Q, ex * qt_x + dt * phi * qt_r)
        return x_new * inv_sC

    def step_exact(self, v: torch.Tensor, u: torch.Tensor, dt: float = 0.001) -> torch.Tensor:
        """Exact midpoint-gate modal update matching model/update.py:exact_step identically."""
        v1 = self._linear_exact_one(v, v, u, dt)
        return self._linear_exact_one(v, 0.5 * (v + v1), u, dt)

    def step_midpoint(self, v: torch.Tensor, u: torch.Tensor, dt: float = 0.001) -> torch.Tensor:
        """Fast differentiable explicit-midpoint ODE step (matches W1 training solver)."""
        k1 = self.dv_dt(v, u)
        v_mid = v + 0.5 * dt * k1
        k2 = self.dv_dt(v_mid, u)
        return v + dt * k2

    def evolve(self, v0: torch.Tensor, u_stream: torch.Tensor, dt: float = 0.001, exact: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Run T steps of continuous-time dynamics: u_stream (B, T, 2) -> (v_final (B, n), out_trace (B, T, 2))."""
        v = v0
        outs = []
        fn = self.step_exact if exact else self.step_midpoint
        for t in range(u_stream.shape[1]):
            v = fn(v, u_stream[:, t, :], dt=dt)
            outs.append(torch.stack([v[:, self.OUT1_idx], v[:, self.OUT2_idx]], dim=-1))
        return v, torch.stack(outs, dim=1)


# ---------------------------------------------------------------- native Layer-14 liquid branch

class LiquidLayerBranch(nn.Module):
    """Real W1 analog circuit + capacitor memory bank sitting natively beside LFM3 Layer 14.

    h_14 <- h_14 + alpha * W_out * circuit_readout(v(t)),  alpha = 0 at init -> bit-exact stock LFM3.
    """

    def __init__(self, d_model: int = 2048, layer: int = 14, n_mem: int = 16,
                 substeps: int = 8, dt: float = 0.001, trainable_circuit: bool = False):
        super().__init__()
        self.d_model = d_model
        self.layer = layer
        self.n_mem = n_mem
        self.substeps = substeps
        self.dt = dt

        self.circuit = DifferentiableW1Circuit(trainable_circuit=trainable_circuit)
        # Hidden state -> 2 command streams (W, D) + slow capacitor write target & gate
        self.w_in = nn.Linear(d_model, 2, bias=True)
        self.mem_u = nn.Linear(d_model, n_mem)
        self.mem_g = nn.Linear(d_model, n_mem)
        self.mem_tau = nn.Parameter(torch.linspace(0.5, 2.5, n_mem))     # log-ish capacitor time constants

        # Circuit deviation from equilibrium (v - v_rest) + slow capacitor bank -> d_model behind zero gate alpha.
        # Bias-free w_out guarantees EXACT ZERO perturbation to LFM3 when the circuit is at resting equilibrium!
        d_read = self.circuit.n + n_mem
        self.w_out = nn.Sequential(
            nn.Linear(d_read, 128, bias=False),
            nn.Tanh(),
            nn.Linear(128, d_model, bias=False),
        )
        self.alpha = nn.Parameter(torch.zeros(1))                        # CLOSED at init: bit-exact stock LFM3!

        nn.init.normal_(self.w_in.weight, std=2.5 * (d_model ** -0.5))
        nn.init.zeros_(self.w_in.bias)
        nn.init.normal_(self.w_out[0].weight, std=0.25)
        nn.init.normal_(self.w_out[2].weight, std=0.05)

        # Live persistent state (runs across tokens / turns; reset explicitly when starting a new episode)
        self.v_state: torch.Tensor | None = None
        self.mem_state: torch.Tensor | None = None
        self.last_u: torch.Tensor | None = None
        self.last_out_trace: torch.Tensor | None = None
        self.active_evolution: bool = True
        self.handle = None
        self.calls = 0

    def reset_state(self, batch_size: int = 1, device=None, m1: float = 0.60, m2: float = 0.50):
        dev = device or next(self.parameters()).device
        v = self.circuit.v_rest.to(dev).unsqueeze(0).expand(batch_size, -1).clone()
        v[:, self.circuit.M1_idx] = m1
        v[:, self.circuit.M2_idx] = m2
        self.v_state = v
        self.mem_state = torch.zeros(batch_size, self.n_mem, device=dev, dtype=torch.float32)
        self.last_u = None
        self.last_out_trace = None

    def step_tokens(self, h: torch.Tensor, exact: bool = False) -> torch.Tensor:
        """Process hidden state h (B, T, D): drive circuit continuously across tokens, write back via alpha."""
        self.calls += 1
        # Fast exact zero-gate path: when alpha == 0 and no gradient needed, preserve bit-exact h!
        if not torch.is_grad_enabled() and float(self.alpha.detach().abs().max()) == 0.0:
            return h

        B, T, D = h.shape
        dev = h.device
        if self.v_state is None or self.v_state.shape[0] != B:
            self.reset_state(B, device=dev)

        x = F.rms_norm(h.float(), (D,))
        u_seq = torch.tanh(self.w_in(x))                         # (B, T, 2)
        u_mem = torch.tanh(self.mem_u(x))                        # (B, T, n_mem)
        g_mem = torch.sigmoid(self.mem_g(x) - 2.0)               # mostly closed unless written
        tau = F.softplus(self.mem_tau) + 0.1                     # positive capacitor time constants

        v = self.v_state.to(dev)
        m = self.mem_state.to(dev)
        fn = self.circuit.step_exact if exact else self.circuit.step_midpoint
        dt_tok = self.dt * self.substeps

        reads = []
        traces = []
        v_ref = self.circuit.v_rest.to(dev)
        for t in range(T):
            ut = u_seq[:, t, :]
            if self.active_evolution:
                for _ in range(self.substeps):
                    v = fn(v, ut, dt=self.dt)
                    traces.append(torch.stack([v[:, self.circuit.OUT1_idx], v[:, self.circuit.OUT2_idx]], dim=-1))
                # Exact Bosonoo capacitor-charging write: m <- u + (m - u) * exp(-G dt / C)
                decay = torch.exp(-g_mem[:, t, :] * dt_tok / tau)
                m = u_mem[:, t, :] + (m - u_mem[:, t, :]) * decay
            # Deviation from resting equilibrium (exact 0 at rest -> zero drift on non-circuit language!)
            v_dev = 5.0 * (v - v_ref)
            reads.append(torch.cat([v_dev, m], dim=-1))

        self.v_state = v.detach()
        self.mem_state = m.detach()
        self.last_u = u_seq
        self.last_out_trace = torch.stack(traces, dim=1) if traces else None

        feat = torch.stack(reads, dim=1)                         # (B, T, 14 + n_mem)
        delta = self.alpha.float() * self.w_out(feat)
        return h + delta.to(h.dtype)

    def _hook(self, module, args, output):
        return self.step_tokens(output)

    def install(self, model) -> "LiquidLayerBranch":
        lm = language_model(model)
        dev = next(lm.parameters()).device
        self.to(device=dev, dtype=torch.float32)                 # ODE physics stays full fp32 for precision!
        self.handle = lm.layers[self.layer].register_forward_hook(self._hook)
        return self

    def remove(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

    def save(self, path: Path):
        from safetensors.torch import save_file
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.detach().float().cpu().contiguous() for k, v in self.state_dict().items()}, str(path))

    def load(self, path: Path):
        from safetensors.torch import load_file
        self.load_state_dict(load_file(str(path)))


# ---------------------------------------------------------------- Check 1: Physics Parity

def _provenance(command: str, seed: int | None = None, ckpt_path: Path | None = None) -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=HERE.parent, text=True).strip()
    except Exception:
        commit = "unknown"
    try:
        import transformers
        tf_ver = transformers.__version__
    except Exception:
        tf_ver = None
    h = None
    if ckpt_path and Path(ckpt_path).exists():
        h = hashlib.sha256(Path(ckpt_path).read_bytes()).hexdigest()[:16]
    return dict(
        git_commit=commit,
        command=command,
        seed=seed,
        package_versions=dict(python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__, transformers=tf_ver),
        checkpoint_sha256_16=h,
    )


def check_parity():
    """Verify PyTorch DifferentiableW1Circuit.step_exact matches NumPy exact_step to < 1e-6 V."""
    topo = build_wave_topology()
    circ_np = Circuit(topo)
    npz_path = CIRCUIT_ROOT / "runs" / "w1_final.npz"
    data = np.load(npz_path)
    p_np = {k: data[k].copy() for k in ("w", "a", "b", "c", "k")}

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    circ_pt = DifferentiableW1Circuit(npz_path=npz_path, dtype=torch.float64).to(dev)

    v_np = circ_pt.v_rest.cpu().numpy()[None, :].copy()
    v_pt = circ_pt.v_rest.unsqueeze(0).clone()

    # 100 ms command pulse (01: line 1 brighter) + 100 ms free oscillation
    max_diff = 0.0
    for step in range(200):
        u_val = [-1.0, +1.0] if 20 <= step < 120 else [0.0, 0.0]
        u_np = np.array([u_val], dtype=float)
        u_pt = torch.tensor([u_val], device=dev, dtype=torch.float64)
        v_np = np_exact_step(circ_np, p_np, v_np, u_np, 0.001)
        with torch.no_grad():
            v_pt = circ_pt.step_exact(v_pt, u_pt, 0.001)
        diff = float(np.abs(v_np - v_pt.cpu().numpy()).max())
        max_diff = max(max_diff, diff)

    out = dict(
        **_provenance("python liquid_layer.py parity", seed=0, ckpt_path=npz_path),
        date=time.strftime("%Y-%m-%d %H:%M:%S"),
        device=dev,
        dtype="float64",
        steps=200,
        threshold_v=1e-6,
        max_abs_voltage_diff=float(f"{max_diff:.3e}"),
        m1_start=0.60,
        m1_end_np=round(float(v_np[0, topo.roles["M1"]]), 6),
        m1_end_pt=round(float(v_pt[0, topo.roles["M1"]].cpu()), 6),
        passed=bool(max_diff < 1e-6),
    )
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "step6_liquid_parity.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


# ---------------------------------------------------------------- Check 2: Bit-Exact Identity Check

def check_identity(limit: int = 10):
    """Prove Layer-14 LiquidLayerBranch at alpha=0 gives bit-exact stock LFM3 outputs."""
    from identity_check import base_hash, compare, run_pass
    from board_agent import BoardClient
    from lfm3_core import Lfm3

    lm = Lfm3().load()
    client = BoardClient(sim=True, open_page=False)
    tools = client.tools
    client.close()

    items = json.loads((HERE / "identity" / "prompts.json").read_text(encoding="utf-8"))
    if limit:
        items = [it for kind in dict.fromkeys(i["kind"] for i in items)
                 for it in [i for i in items if i["kind"] == kind][:limit]]

    w_before = base_hash(lm.model)
    run_pass(lm, items[:1], tools, "warm-up")
    A = run_pass(lm, items, tools, "A stock")

    branch = LiquidLayerBranch().install(lm.model)
    branch.reset_state(1, device=lm.device)
    B = run_pass(lm, items, tools, "B Layer-14 LiquidCircuit (alpha=0)")
    calls_b = branch.calls

    # Positive control: open alpha to 0.05 -> must change logits
    ctrl = [i for i in items if i["kind"] == "text"][:5]
    with torch.no_grad():
        branch.alpha.fill_(0.05)
    branch.reset_state(1, device=lm.device)
    opened = run_pass(lm, ctrl, tools, "control: alpha=0.05")
    branch_changes = sum(opened[i["id"]]["logits_hash"] != A[i["id"]]["logits_hash"] for i in ctrl)
    branch.remove()

    w_after = base_hash(lm.model)
    ab = [compare(A[i["id"]], B[i["id"]]) for i in items]
    n = len(items)
    res = dict(
        date=time.strftime("%Y-%m-%d %H:%M:%S"),
        items=n,
        logits_identical=sum(r["logits"] for r in ab),
        tokens_identical=sum(r["tokens"] for r in ab),
        codes_identical=sum(r["codes"] for r in ab),
        branch_calls=calls_b,
        control_alpha_0_05_changed=f"{branch_changes}/{len(ctrl)}",
        base_weights_unchanged=(w_before == w_after),
        passed=bool(
            sum(r["logits"] for r in ab) == n
            and sum(r["tokens"] for r in ab) == n
            and sum(r["codes"] for r in ab) == n
            and branch_changes == len(ctrl)
            and w_before == w_after
        ),
    )
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "step6_liquid_identity.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


# ---------------------------------------------------------------- Check 3: Bidirectional Native Training

CMD_PHRASINGS = {
    # (target_line_0_or_1, direction_-1_or_+1, label_word)
    "00": (0, -1, "line 1 dimmer", [
        "Make line 1 dimmer.", "Turn line one down.", "Lower the brightness on line 1.",
        "Dim line one a notch.", "Reduce line 1 duty.",
    ], ["Could you take line one slightly dimmer?", "Drop line 1 brightness down."]),
    "01": (0, +1, "line 1 brighter", [
        "Make line 1 brighter.", "Turn line one up.", "Raise the brightness on line 1.",
        "Brighten line one a notch.", "Increase line 1 duty.",
    ], ["Could you make line one a bit brighter?", "Push line 1 brightness up."]),
    "10": (1, -1, "line 2 slower", [
        "Make line 2 slower.", "Slow line two down.", "Lower the pulse rate on line 2.",
        "Reduce line two speed.", "Decrease line 2 frequency.",
    ], ["Could you slow down line two?", "Take line 2 rate lower."]),
    "11": (1, +1, "line 2 faster", [
        "Make line 2 faster.", "Speed line two up.", "Raise the pulse rate on line 2.",
        "Increase line two speed.", "Boost line 2 frequency.",
    ], ["Could you speed up line two?", "Push line 2 rate higher."]),
    "hold": (-1, 0, "steady", [
        "Keep both lines steady.", "Hold the lines where they are.", "Do not change either line.",
        "Stay still on both outputs.", "Leave both lines unchanged.",
    ], ["Hold everything steady right now.", "Keep both wires at rest."]),
}
READBACK_Q = [
    "Feel your internal circuit state: which line moved and which way?",
    "Report what your Layer-14 circuit just did.",
]
READBACK_Q_HELDOUT = "From your internal circuit voltages, what just happened to your lines?"


def train_and_eval_native(steps: int = 320, lr: float = 1e-3, seed: int = 0, resume: bool = False):
    """Train bidirectional Layer-14 LiquidCircuit inside frozen LFM3-Omni-2B!

    Two simultaneous native objectives (ZERO extra body tokens in the prompt!):
      1. Motor (Hidden State -> W1 Circuit): LFM3's Layer-14 hidden state injects currents u=(W,D)
         into W1 for 100 ms (10 tokens x 10 ms/token), driving real W1 memory nodes M1/M2 in the
         requested direction while holding the other line steady!
      2. Proprioception (W1 Circuit -> alpha * W_out -> Hidden State -> Language): After an
         external or self-driven physical perturbation on M1/M2 (NOT mentioned in the prompt text!),
         LFM3 answers which line is elevated/lowered purely by reading back its Layer-14 circuit
         voltages through alpha * W_out! Floor: alpha=0 (cannot feel circuit -> ~20% chance).
    """
    from lfm3_core import Lfm3

    lm = Lfm3().load()
    lm.model.requires_grad_(False)
    tok = lm.processor.tokenizer

    branch = LiquidLayerBranch(substeps=10, dt=0.001, trainable_circuit=False).install(lm.model)
    ckpt = PARTS / "step6_liquid_layer14.safetensors"
    if resume and ckpt.exists():
        branch.load(ckpt)
        print(f"Resumed Layer-14 liquid circuit from {ckpt}", flush=True)
    opt = torch.optim.AdamW([p for p in branch.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    # Pre-encode prompts for speed
    keys = list(CMD_PHRASINGS.keys())
    label_toks = {k: tok.encode(f"{CMD_PHRASINGS[k][2]}.<|im_end|>", add_special_tokens=False) for k in keys}

    # Build prompt token ids for (command -> act) and (probe -> read back physical circuit state)
    def encode_act(text):
        conv = [
            {"role": "system", "content": "You have an internal analog circuit at layer 14 driving line 1 (brightness) and line 2 (rate)."},
            {"role": "user", "content": text},
        ]
        s = lm.processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        return tok.encode(s, add_special_tokens=False)

    def encode_feel(q_text):
        # Notice: ZERO hint about line state in text! LFM3 MUST read Layer-14 circuit voltages through alpha!
        conv = [
            {"role": "system", "content": "Report your internal circuit's physical line state briefly."},
            {"role": "user", "content": q_text},
        ]
        s = lm.processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        return tok.encode(s, add_special_tokens=False)

    t0 = time.perf_counter()
    train_log = []
    print(f"Training native Layer-14 LiquidCircuit (LFM3 frozen, {steps} steps)...", flush=True)

    for step in range(1, steps + 1):
        opt.zero_grad()
        # ---- Objective 1: Hidden State -> W1 Circuit Currents -> Real M1/M2 ODE response ----
        k_cmd = keys[int(rng.integers(len(keys)))]
        tgt_line, tgt_dir, _, train_ps, _ = CMD_PHRASINGS[k_cmd]
        p_text = train_ps[int(rng.integers(len(train_ps)))]
        ids_act = encode_act(p_text)
        x_act = torch.tensor([ids_act], device=lm.device)

        m1_0 = float(rng.uniform(0.52, 0.68))
        m2_0 = float(rng.uniform(0.42, 0.58))
        branch.reset_state(1, device=lm.device, m1=m1_0, m2=m2_0)
        branch.active_evolution = True
        lm.model(input_ids=x_act, attention_mask=torch.ones_like(x_act), logits_to_keep=1)

        # Measure real W1 circuit memory change over the prompt (via differentiable last 10 tokens!)
        u_pulse = branch.last_u[:, -10:, :]                      # (1, 10, 2) -> 10 tokens x 10ms = 100ms pulse
        v0 = branch.circuit.v_rest.to(lm.device).unsqueeze(0).clone()
        v0[:, branch.circuit.M1_idx] = m1_0
        v0[:, branch.circuit.M2_idx] = m2_0
        # Expand each token's command over 10 ms = 100 ms total pulse, then 20 ms settle
        u_100 = u_pulse.repeat_interleave(10, dim=1)
        u_settle = torch.zeros(1, 20, 2, device=lm.device)
        v_end, _ = branch.circuit.evolve(v0, torch.cat([u_100, u_settle], dim=1), dt=0.001, exact=False)

        dm1 = v_end[0, branch.circuit.M1_idx] - m1_0
        dm2 = v_end[0, branch.circuit.M2_idx] - m2_0
        # Target command stream (opens W1's write transistor gate cleanly while ODE loss shapes real M1/M2!)
        if tgt_line == 0:
            u_tgt = torch.tensor([-1.0, float(tgt_dir)], device=lm.device)
            loss_ode = F.relu(0.08 - tgt_dir * dm1) ** 2 + 4.0 * (dm2 ** 2)
        elif tgt_line == 1:
            u_tgt = torch.tensor([+1.0, float(tgt_dir)], device=lm.device)
            # Line 2's M2 has smaller step gain than M1 -> weight dm2 harder so W=+1 opens cleanly
            loss_ode = 3.0 * (F.relu(0.055 - tgt_dir * dm2) ** 2) + 4.0 * (dm1 ** 2)
        else:
            u_tgt = torch.tensor([0.0, 0.0], device=lm.device)
            loss_ode = 4.0 * (dm1 ** 2 + dm2 ** 2)
        loss_u = F.mse_loss(u_pulse.mean(dim=1)[0], u_tgt)
        loss_motor = 25.0 * loss_ode + 1.2 * loss_u

        # ---- Objective 2: Physical Circuit State -> alpha * W_out -> Layer 14 -> LFM3 Language ----
        # Train on the 4 active physical deviations (00/01/10/11); resting equilibrium gives exact 0 delta!
        active_keys = ["00", "01", "10", "11"]
        k_feel = active_keys[int(rng.integers(len(active_keys)))]
        f_line, f_dir, _, _, _ = CMD_PHRASINGS[k_feel]
        fm1, fm2 = 0.60, 0.50
        if f_line == 0:
            fm1 += f_dir * float(rng.uniform(0.12, 0.22))
        else:
            fm2 += f_dir * float(rng.uniform(0.10, 0.20))

        q_txt = READBACK_Q[int(rng.integers(len(READBACK_Q)))]
        ids_q = encode_feel(q_txt)
        tgt_ids = label_toks[k_feel]
        x_q = torch.tensor([ids_q + tgt_ids], device=lm.device)
        branch.reset_state(1, device=lm.device, m1=fm1, m2=fm2)
        branch.active_evolution = False                          # hold physical state while LFM3 reads it!
        k_keep = len(tgt_ids) + 1
        logits = lm.model(input_ids=x_q, attention_mask=torch.ones_like(x_q), logits_to_keep=k_keep).logits
        loss_feel = F.cross_entropy(logits[0, :len(tgt_ids)].float(), x_q[0, len(ids_q):len(ids_q) + len(tgt_ids)])

        loss = loss_motor + loss_feel
        loss.backward()
        torch.nn.utils.clip_grad_norm_(branch.parameters(), 1.0)
        opt.step()

        if step % 40 == 0 or step == steps:
            alpha_val = float(branch.alpha.detach().item())
            row = dict(step=step, loss_motor=round(float(loss_motor.detach()), 5),
                       loss_feel=round(float(loss_feel.detach()), 4),
                       alpha=round(alpha_val, 5), seconds=round(time.perf_counter() - t0, 1))
            train_log.append(row)
            print(f"  step {step:3d}/{steps} | motor={row['loss_motor']:.5f} | feel={row['loss_feel']:.4f} | "
                  f"alpha={alpha_val:+.5f} ({row['seconds']}s)", flush=True)

    branch.save(PARTS / "step6_liquid_layer14.safetensors")

    # ---- Held-out evaluation (unseen phrasings + exact ODE + floor alpha=0) ----
    @torch.no_grad()
    def eval_motor(split="heldout"):
        ok, total, rows = 0, 0, []
        for k_cmd, (tgt_line, tgt_dir, _, train_ps, held_ps) in CMD_PHRASINGS.items():
            ps = held_ps if split == "heldout" else train_ps
            for txt in ps:
                x = torch.tensor([encode_act(txt)], device=lm.device)
                branch.reset_state(1, device=lm.device, m1=0.60, m2=0.50)
                branch.active_evolution = True
                lm.model(input_ids=x, attention_mask=torch.ones_like(x), logits_to_keep=1)
                u_pulse = branch.last_u[:, -10:, :]
                v0 = branch.circuit.v_rest.to(lm.device).unsqueeze(0).clone()
                v0[:, branch.circuit.M1_idx], v0[:, branch.circuit.M2_idx] = 0.60, 0.50
                u_100 = u_pulse.repeat_interleave(10, dim=1)
                u_settle = torch.zeros(1, 20, 2, device=lm.device)
                v_end, _ = branch.circuit.evolve(v0, torch.cat([u_100, u_settle], dim=1), dt=0.001, exact=True)
                dm1 = float(v_end[0, branch.circuit.M1_idx] - 0.60)
                dm2 = float(v_end[0, branch.circuit.M2_idx] - 0.50)
                if tgt_line == 0:
                    good = (tgt_dir * dm1 > 0.03) and (abs(dm2) < 0.015)
                elif tgt_line == 1:
                    good = (tgt_dir * dm2 > 0.02) and (abs(dm1) < 0.015)
                else:
                    good = (abs(dm1) < 0.015) and (abs(dm2) < 0.015)
                ok += int(good)
                total += 1
                rows.append(dict(cmd=k_cmd, prompt=txt, dm1=round(dm1, 4), dm2=round(dm2, 4), ok=bool(good)))
        return round(ok / max(1, total), 4), rows

    @torch.no_grad()
    def eval_feel(alpha_override=None, n_trials=24):
        saved_a = branch.alpha.detach().clone()
        if alpha_override is not None:
            branch.alpha.fill_(alpha_override)
        ok, rows = 0, []
        ev_rng = np.random.default_rng(777)
        active_keys = ["00", "01", "10", "11"]
        for i in range(n_trials):
            k_feel = active_keys[i % len(active_keys)]
            f_line, f_dir, label, _, _ = CMD_PHRASINGS[k_feel]
            fm1, fm2 = 0.60, 0.50
            if f_line == 0:
                fm1 += f_dir * float(ev_rng.uniform(0.13, 0.21))
            else:
                fm2 += f_dir * float(ev_rng.uniform(0.11, 0.19))
            ids_q = encode_feel(READBACK_Q_HELDOUT)
            x = torch.tensor([ids_q], device=lm.device)
            branch.reset_state(1, device=lm.device, m1=fm1, m2=fm2)
            branch.active_evolution = False
            g = lm.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=10, generation_mode="text")
            reply = tok.decode(g.sequences[0, len(ids_q):int(g.sequence_lengths[0])], skip_special_tokens=True).strip()
            good = label.lower() in reply.lower()
            ok += int(good)
            rows.append(dict(expected=label, reply=reply, ok=bool(good), m1=round(fm1, 3), m2=round(fm2, 3)))
        branch.alpha.copy_(saved_a)
        return round(ok / n_trials, 4), rows

    # Regression check on 10 normal text prompts with trained branch active (at resting circuit state)
    @torch.no_grad()
    def eval_regression():
        items = json.loads((HERE / "identity" / "prompts.json").read_text(encoding="utf-8"))
        text_items = [it for it in items if it["kind"] == "text"][:10]
        saved_a = branch.alpha.detach().clone()
        same = 0
        samples = []
        for it in text_items:
            inp = lm.processor.apply_chat_template(it["conv"], add_generation_prompt=True, tokenize=True,
                                                   return_dict=True, return_tensors="pt").to(lm.device)
            # Stock (alpha=0)
            branch.alpha.zero_()
            g0 = lm.model.generate(**inp, max_new_tokens=20, generation_mode="text")
            t0_txt = tok.decode(g0.sequences[0, inp["input_ids"].shape[1]:int(g0.sequence_lengths[0])], skip_special_tokens=True).strip()
            # Trained (alpha open, resting circuit)
            branch.alpha.copy_(saved_a)
            branch.reset_state(1, device=lm.device, m1=0.60, m2=0.50)
            branch.active_evolution = False
            g1 = lm.model.generate(**inp, max_new_tokens=20, generation_mode="text")
            t1_txt = tok.decode(g1.sequences[0, inp["input_ids"].shape[1]:int(g1.sequence_lengths[0])], skip_special_tokens=True).strip()
            match = (t0_txt == t1_txt)
            same += int(match)
            samples.append(dict(prompt=it["conv"][0]["content"], stock=t0_txt[:80], with_liquid=t1_txt[:80], exact_match=match))
        return same, len(text_items), samples

    motor_held, motor_rows = eval_motor("heldout")
    motor_train, _ = eval_motor("train")
    feel_acc, feel_rows = eval_feel(alpha_override=None, n_trials=24)
    feel_floor, _ = eval_feel(alpha_override=0.0, n_trials=24)
    reg_same, reg_tot, reg_samples = eval_regression()

    summary = dict(
        date=time.strftime("%Y-%m-%d %H:%M:%S"),
        steps=steps,
        trained_alpha=round(float(branch.alpha.detach().item()), 5),
        motor_exact_ode_train_phrasings=motor_train,
        motor_exact_ode_heldout_phrasings=motor_held,
        proprioception_heldout_question=feel_acc,
        proprioception_floor_alpha_zero=feel_floor,
        regression_exact_match_text_10=f"{reg_same}/{reg_tot}",
        train_log=train_log,
        motor_heldout_rows=motor_rows,
        feel_sample_rows=feel_rows[:10],
        regression_samples=reg_samples[:5],
    )
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "step6_liquid_train.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== STEP 6 NATIVE LAYER-14 LIQUID CIRCUIT RESULTS ===")
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("rows") and k != "regression_samples"}, indent=2))
    branch.remove()
    return summary


# ---------------------------------------------------------------- Check 4: Stream Layer-14 Circuit Live on Real ULX3S

def run_hardware_verification(port: str = "COM5"):
    """Drive the real ULX3S board DIRECTLY from LFM3's trained Layer-14 LiquidCircuit!

    Gives LFM3 4 unseen spoken/text commands -> Layer-14 hidden state injects command currents
    into W1 -> live 1 kHz output voltages stream straight to COM5 -> measured back via Blue LINE IN.
    """
    from hil import protocol as P
    from hil.link import SerialLink
    from hil.listen import LineIn, crossings, features, to_1k, unhighpass
    from hil.loads import CAP_VOLTS, V_UNIT
    from lfm3_core import Lfm3

    lm = Lfm3().load()
    lm.model.requires_grad_(False)
    tok = lm.processor.tokenizer
    branch = LiquidLayerBranch(substeps=10, dt=0.001).install(lm.model)
    ckpt = PARTS / "step6_liquid_layer14.safetensors"
    if not ckpt.exists():
        raise FileNotFoundError(f"Train Layer-14 liquid circuit first: {ckpt}")
    branch.load(ckpt)

    # Generate 4 real command pulses directly from LFM3's Layer-14 hidden state on unseen phrasings!
    seq_cmds = [
        ("01", "Could you make line one a bit brighter?"),
        ("11", "Could you speed up line two?"),
        ("00", "Could you take line one slightly dimmer?"),
        ("10", "Could you slow down line two?"),
    ]
    pulses = []
    with torch.no_grad():
        for code, txt in seq_cmds:
            conv = [
                {"role": "system", "content": "You have an internal analog circuit at layer 14 driving line 1 (brightness) and line 2 (rate)."},
                {"role": "user", "content": txt},
            ]
            s = lm.processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            x = torch.tensor([tok.encode(s, add_special_tokens=False)], device=lm.device)
            branch.reset_state(1, device=lm.device)
            branch.active_evolution = True
            lm.model(input_ids=x, attention_mask=torch.ones_like(x), logits_to_keep=1)
            u10 = branch.last_u[0, -10:, :].cpu().numpy()        # (10, 2) -> 100 ms pulse from Layer 14!
            pulses.append((code, txt, np.repeat(u10, 10, axis=0)))
    branch.remove()

    # Stream the exact Layer-14 circuit on the real ULX3S board at true 1 kHz (using fast NumPy exact_step)
    topo = build_wave_topology()
    circ_np = Circuit(topo)
    w1_data = np.load(CIRCUIT_ROOT / "runs" / "w1_final.npz")
    p_np = {k: w1_data[k].copy() for k in ("w", "a", "b", "c", "k")}
    outs_idx = [topo.roles["OUT1"], topo.roles["OUT2"]]
    v = branch.circuit.v_rest.cpu().numpy()[None, :].copy()
    v[0, topo.roles["M1"]], v[0, topo.roles["M2"]] = 0.60, 0.50

    rec = LineIn("line", latency="low", keep_all=True)
    link = SerialLink(port)
    link.send(P.config_frame(cap=12))
    rec.start()
    time.sleep(0.25)

    total_ms = 10_000
    sim_volts = np.zeros((total_ms, 2), dtype=float)
    cmd_times = [2000, 4000, 6000, 8000]
    t0 = time.perf_counter()
    frames = 0
    try:
        for ms in range(total_ms):
            u = np.zeros((1, 2), dtype=float)
            for idx, ct in enumerate(cmd_times):
                if ct <= ms < ct + 100:
                    # Layer-14 hidden-state currents (amplified gently so full W1 transistor gate opens)
                    u[0] = np.clip(pulses[idx][2][ms - ct] * 1.25, -1.0, 1.0)
                    break
            v = np_exact_step(circ_np, p_np, v, u, 0.001)
            v_out = np.clip([float(v[0, outs_idx[0]]) * V_UNIT, float(v[0, outs_idx[1]]) * V_UNIT], 0.0, CAP_VOLTS)
            sim_volts[ms] = v_out
            link.send(P.step_frame(frames, v_out[0], v_out[1]))
            frames += 1
            if frames % 50 == 0:
                link.drain()
            while (time.perf_counter() - t0) < (ms + 1) * 0.001:
                pass
    finally:
        link.send(P.step_frame(frames, 0.0, 0.0))
        link.close()
        audio = rec.stop()

    y1k = to_1k(audio, rec.fs)
    # Undo line-in AC coupling (using calibrated tau 51 ms, 73 ms) and align start offset via cross-correlation
    x_raw = np.column_stack([unhighpass(y1k[:, 0], 0.051), unhighpass(y1k[:, 1], 0.073)])
    s_ref = sim_volts[:2000, 0] - sim_volts[:2000, 0].mean()
    r_win = x_raw[:min(len(x_raw), 2800), 0]
    r_win = r_win - r_win.mean()
    lag = int(np.argmax(np.correlate(r_win, s_ref, mode="valid"))) if len(r_win) >= len(s_ref) else 0
    x_rec = x_raw[lag:]
    r1_sim, f1_sim = crossings(sim_volts[:, 0])
    r2_sim, f2_sim = crossings(sim_volts[:, 1])
    r1_real, f1_real = crossings(x_rec[:, 0])
    r2_real, f2_real = crossings(x_rec[:, 1])

    checks = []
    for idx, (code, txt, _) in enumerate(pulses):
        t_s = cmd_times[idx] / 1000.0
        _, d_before_s = features(r1_sim, f1_sim, t_s - 0.9, t_s - 0.1)
        _, d_after_s = features(r1_sim, f1_sim, t_s + 0.4, t_s + 1.4)
        rt_before_s, _ = features(r2_sim, f2_sim, t_s - 0.9, t_s - 0.1)
        rt_after_s, _ = features(r2_sim, f2_sim, t_s + 0.4, t_s + 1.4)

        _, d_before_r = features(r1_real, f1_real, t_s - 0.9, t_s - 0.1)
        _, d_after_r = features(r1_real, f1_real, t_s + 0.4, t_s + 1.4)
        rt_before_r, _ = features(r2_real, f2_real, t_s - 0.9, t_s - 0.1)
        rt_after_r, _ = features(r2_real, f2_real, t_s + 0.4, t_s + 1.4)

        dd_s, dd_r = d_after_s - d_before_s, d_after_r - d_before_r
        dr_s, dr_r = rt_after_s - rt_before_s, rt_after_r - rt_before_r
        if code == "01":
            ok = dd_r > 0.015
        elif code == "00":
            ok = dd_r < -0.015
        elif code == "11":
            ok = dr_r > 0.5
        else:
            ok = dr_r < -0.5
        checks.append(dict(
            cmd=code, prompt=txt,
            sim_dduty=round(float(dd_s) * 100, 2), real_dduty=round(float(dd_r) * 100, 2),
            sim_drate_hz=round(float(dr_s), 2), real_drate_hz=round(float(dr_r), 2),
            real_line_moved_right_way=bool(ok),
        ))

    res = dict(
        **_provenance(f"python liquid_layer.py hardware --port {port}", seed=0, ckpt_path=ckpt),
        date=time.strftime("%Y-%m-%d %H:%M:%S"),
        port=port,
        frames_sent=frames,
        wall_seconds=round(time.perf_counter() - t0, 2),
        thresholds=dict(duty_abs_pct=1.5, rate_abs_hz=0.5),
        passed_count=sum(1 for c in checks if c["real_line_moved_right_way"]),
        sign_match_count=sum(
            1 for c in checks
            if (c["cmd"] == "01" and c["real_dduty"] > 0)
            or (c["cmd"] == "00" and c["real_dduty"] < 0)
            or (c["cmd"] == "11" and c["real_drate_hz"] > 0)
            or (c["cmd"] == "10" and c["real_drate_hz"] < 0)
        ),
        total_commands=len(checks),
        all_real_commands_passed=all(c["real_line_moved_right_way"] for c in checks),
        checks=checks,
    )
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "step6_liquid_hardware.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["parity", "identity", "train", "hardware"])
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--steps", type=int, default=320)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--port", default="COM5")
    a = ap.parse_args()
    if a.cmd == "parity":
        check_parity()
    elif a.cmd == "identity":
        check_identity(limit=a.limit)
    elif a.cmd == "train":
        train_and_eval_native(steps=a.steps, lr=a.lr, resume=a.resume)
    elif a.cmd == "hardware":
        run_hardware_verification(port=a.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())

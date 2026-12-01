"""HANDOFF build step 3, the ear test: can LFM3's own frozen audio encoder hear the board's two lines?

    .venv\\Scripts\\python.exe ear_test.py --train s1 s2 --test s3
    (sessions recorded by hybrid-circuit-model\\hil\\ear_record.py into runs\\ear\\)

Pass mark (HANDOFF, proposed): a linear probe on the frozen audio encoder reads line 1's duty and line 2's rate
from held-out recordings with R^2 of 0.9 or more. Floor: the same probe on shuffled labels. Ceiling: listen.py's
own measurement of the same windows from the same recording.

  windows   2 s, inside each hold, from SETTLE s after the last command (hop 0.5 s)
  labels    the circuit's own duty (line 1) and rate (line 2) in that window, from its output trace
  features  each line's channel of the line-in recording (line 1 = left, line 2 = right), resampled to 16 kHz,
            through LFM3's feature extractor, frozen audio encoder and projector (what LFM3 hears), pooled over
            the window's audio tokens (mean and standard deviation): 4096 numbers per channel
  probe     ridge regression on standardised features; its one setting (alpha) is chosen on the training
            sessions only, each predicting the other; then fitted on all training sessions and scored once on the
            held-out session(s)
Also reported: the same probe on the log-mel spectrogram the encoder starts from (is the encoder needed?).
Results: logs\\ear_test.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CIRCUIT = HERE.parent / "hybrid-circuit-model" / "hybrid-circuit-model"
sys.path.insert(0, str(CIRCUIT))
LOGS = HERE / "logs"

WIN, HOP, SETTLE = 2.0, 0.5, 1.0
ALPHAS = [10.0 ** k for k in range(-5, 7)]      # widened after the simulated run picked the old lower edge


# ---------------------------------------------------------------- windows and labels

def load_session(name):
    from hil.listen import analyze
    d = CIRCUIT / "runs" / "ear" / name
    info = json.loads((d / "info.json").read_text())
    audio = np.load(d / "audio.npy").astype(np.float64) / 32767.0
    trace = np.load(d / "trace.npy").astype(np.float64)
    commands = [tuple(c) for c in json.loads((d / "commands.json").read_text())]
    _, ex = analyze(trace, commands, audio, info["fs"])
    return info, audio, trace, commands, ex


def windows(trace, commands):
    """(start, end) circuit times of the windows: inside holds, clear of commands."""
    end_t = len(trace) * 0.001
    onsets = [t for t, _ in commands]
    starts = [0.0] + onsets
    out = []
    for i, s in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < len(starts) else end_t
        # the burst after s may hold more commands within 0.7 s; start after the last of them
        last = max([t for t in onsets if s <= t < s + 0.7] or [s])
        a, b = last + SETTLE, nxt - 0.05
        while a + WIN <= b:
            out.append((round(a, 3), round(a + WIN, 3), i))
            a += HOP
    return out


def labels(ex, a, b):
    from hil.listen import features
    ln = ex["lines"]
    _, duty_m = features(ln[0]["m_rise"], ln[0]["m_fall"], a, b)
    rate_m, _ = features(ln[1]["m_rise"], ln[1]["m_fall"], a, b)
    _, duty_r = features(ln[0]["r_rise"], ln[0]["r_fall"], a, b)
    rate_r, _ = features(ln[1]["r_rise"], ln[1]["r_fall"], a, b)
    return duty_m, rate_m, duty_r, rate_r


# ---------------------------------------------------------------- features

class Ear:
    def __init__(self):
        import torch

        from lfm3_core import Lfm3
        self.torch = torch
        self.lm = Lfm3().load()
        self.fe = self.lm.processor.feature_extractor

    def feats(self, clips16k):
        """clips at 16 kHz -> (encoder features pooled [n, 4096], log-mel pooled [n, 256])"""
        torch = self.torch
        enc, mel = [], []
        for k in range(0, len(clips16k), 32):
            batch = clips16k[k:k + 32]
            inp = self.fe(batch, sampling_rate=16000, return_tensors="pt")
            x = inp["input_features"].to(self.lm.device)
            m = inp["feature_attention_mask"].to(self.lm.device)
            with torch.no_grad():
                tok = self.lm.model.get_audio_features(x, m).float()          # [all tokens, 2048], clips in order
            per = tok.shape[0] // len(batch)                                   # equal-length clips
            tok = tok.view(len(batch), per, -1)
            enc.append(torch.cat([tok.mean(1), tok.std(1)], 1).cpu().numpy())
            xm = x.float()
            mel.append(torch.cat([xm.mean(2), xm.std(2)], 1).cpu().numpy())
        return np.concatenate(enc), np.concatenate(mel)


def session_table(ear, name):
    import librosa
    info, audio, trace, commands, ex = load_session(name)
    fs, off = info["fs"], info["offset_s"]
    rows, clips = [], {0: [], 1: []}
    for a, b, hold in windows(trace, commands):
        lab = labels(ex, a, b)
        s0, s1 = int(round((a + off) * fs)), int(round((b + off) * fs))
        if not all(np.isfinite(lab)) or s1 > len(audio):
            continue
        rows.append(dict(session=name, hold=hold, a=a, b=b, duty=lab[0], rate=lab[1], duty_linein=lab[2],
                         rate_linein=lab[3]))
        for c in (0, 1):
            clips[c].append(librosa.resample(audio[s0:s1, c].astype(np.float32), orig_sr=fs, target_sr=16000))
    feats = {c: ear.feats(clips[c]) for c in (0, 1)}
    return info, rows, feats


# ---------------------------------------------------------------- the probe

def ridge_fit(X, y, alpha):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = (X - mu) / sd
    ym = y.mean()
    K = Z @ Z.T
    c = np.linalg.solve(K + alpha * np.eye(len(Z)), y - ym)
    w = Z.T @ c
    return lambda Xn: ((Xn - mu) / sd) @ w + ym


def r2(y, p):
    return float(1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def choose_alpha(parts):
    """parts: [(X, y)] per training session; each session predicted from the others."""
    best = None
    for alpha in ALPHAS:
        scores = []
        for i, (Xi, yi) in enumerate(parts):
            Xo = np.concatenate([p[0] for j, p in enumerate(parts) if j != i])
            yo = np.concatenate([p[1] for j, p in enumerate(parts) if j != i])
            scores.append(r2(yi, ridge_fit(Xo, yo, alpha)(Xi)))
        s = float(np.mean(scores))
        if best is None or s > best[1]:
            best = (alpha, s)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--out", default="ear_test")
    args = ap.parse_args()
    LOGS.mkdir(exist_ok=True)
    ear = Ear()
    data = {}
    for s in args.train + args.test:
        t0 = time.perf_counter()
        info, rows, feats = session_table(ear, s)
        data[s] = (info, rows, feats)
        print(f"session {s}: {len(rows)} windows, {info['commands']} commands, edges found {info['edges_found_pct']}%,"
              f" peak {info['peak_level_pct']}% ({time.perf_counter() - t0:.0f} s)", flush=True)

    rep = dict(date=time.strftime("%Y-%m-%d %H:%M:%S"), train=args.train, test=args.test,
               window_s=WIN, hop_s=HOP, settle_s=SETTLE, sessions={s: d[0] for s, d in data.items()}, targets={})
    rng = np.random.default_rng(0)
    for target, ch in (("duty", 0), ("rate", 1)):
        y = {s: np.array([r[target] for r in d[1]]) for s, d in data.items()}
        res = dict(channel="left (line 1)" if ch == 0 else "right (line 2)")
        for kind, fi in (("encoder", 0), ("log_mel", 1)):
            X = {s: d[2][ch][fi] for s, d in data.items()}
            alpha, cv = choose_alpha([(X[s], y[s]) for s in args.train])
            Xtr = np.concatenate([X[s] for s in args.train])
            ytr = np.concatenate([y[s] for s in args.train])
            probe = ridge_fit(Xtr, ytr, alpha)
            res[kind] = dict(alpha=alpha, train_cross_session_r2=round(cv, 4),
                             held_out_r2={s: round(r2(y[s], probe(X[s])), 4) for s in args.test})
            if kind == "encoder":                                    # floor: shuffled labels, same steps
                ys = rng.permutation(ytr)
                parts, k0 = [], 0
                for s in args.train:
                    parts.append((X[s], ys[k0:k0 + len(y[s])]))
                    k0 += len(y[s])
                a_s, _ = choose_alpha(parts)
                fl = ridge_fit(Xtr, ys, a_s)
                res["floor_shuffled"] = dict(alpha=a_s, held_out_r2={s: round(r2(y[s], fl(X[s])), 4) for s in args.test})
                pred = {s: probe(X[s]) for s in args.test}
                res["held_out_error"] = {s: dict(
                    mean_abs=round(float(np.mean(np.abs(pred[s] - y[s]))) * (100 if target == "duty" else 1), 3),
                    unit="duty points" if target == "duty" else "Hz") for s in args.test}
        lin = f"{target}_linein"
        res["ceiling_listen_py"] = dict(held_out_r2={s: round(r2(y[s], np.array([r[lin] for r in data[s][1]])), 4)
                                                     for s in args.test})
        res["label_range"] = {s: [round(float(y[s].min()), 4), round(float(y[s].max()), 4)] for s in data}
        rep["targets"][target] = res
    held = [rep["targets"][t]["encoder"]["held_out_r2"][s] for t in ("duty", "rate") for s in args.test]
    rep["pass_mark"] = "held-out R^2 >= 0.9 for line 1's duty and line 2's rate (encoder features, linear probe)"
    rep["passed"] = bool(min(held) >= 0.9)
    (LOGS / f"{args.out}.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep["targets"], indent=1))
    print(f"PASSED: {rep['passed']}  -> {LOGS / (args.out + '.json')}")
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

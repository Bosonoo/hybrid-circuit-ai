"""Re-run one exp6 design with the project's own, unmodified training code, but write the
result file and the saved model OUTSIDE the project folder.

The project's script writes to <project>/runs/<name>.json and, with --save-ckpt, <name>.pt.
Here its ROOT is pointed at another folder after import, so nothing in the project changes.
The text file and every training setting still come from the project's own code.

usage: python -I -B -u rerun_champion.py <project root> <out dir> [exp6 arguments ...]
e.g.   ... --mode combo_33m --bf16 --save-ckpt --seed 42 --name verify_combo_33m_s42
"""
import sys
from pathlib import Path

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo))

import exp.exp6_circuit_native_architectures as m  # noqa: E402  (the project's code, unchanged)

(out / "runs").mkdir(parents=True, exist_ok=True)
print(f"text file : {m.TEXT_PATH}", flush=True)
print(f"outputs to: {out / 'runs'}", flush=True)
m.ROOT = out  # main() only uses ROOT for the two output paths; data paths were fixed at import
sys.argv = ["exp6"] + sys.argv[3:]
m.main()

"""M0: check what this computer has for each stage of the build.

Run: python check_env.py
"""
import importlib
import platform
import shutil
import sys


def version(mod):
    try:
        m = importlib.import_module(mod)
        return getattr(m, "__version__", "installed")
    except Exception:
        return None


def main():
    print(f"Python {sys.version.split()[0]} on {platform.system()} {platform.machine()}")
    rows = [
        ("numpy", "needed from M1"),
        ("scipy", "optional: faster reference solver"),
        ("matplotlib", "optional: plots"),
        ("torch", "optional: GPU training later"),
        ("serial", "needed from M4 (pyserial)"),
        ("websockets", "needed for the drawing app"),
    ]
    for mod, why in rows:
        v = version(mod)
        print(f"  {mod:11s} {v or 'missing':12s} {why}")
    t = version("torch")
    if t:
        import torch
        print(f"  CUDA available: {torch.cuda.is_available()}")
    print("FPGA tools (needed from M4):")
    for tool in ("yosys", "nextpnr-ecp5", "ecppack", "openFPGALoader", "fujprog"):
        print(f"  {tool:15s} {'found' if shutil.which(tool) else 'missing'}")


if __name__ == "__main__":
    main()

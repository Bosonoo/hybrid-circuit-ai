"""Build, simulate and load the ULX3S bridge. Needs OSS CAD Suite on the PATH.

    python build.py sim     # run the testbench (iverilog)
    python build.py build   # synthesise, place and route, pack -> bridge.bit
    python build.py prog    # load bridge.bit into the board's FPGA (not flash)

Loading uses fujprog when it is on the PATH (it ships with OSS CAD Suite). On
Windows it works with the normal FTDI driver, so the board's COM port keeps
working for the tie loop. openFPGALoader is the fallback; on Windows it needs
the WinUSB driver (Zadig), which removes the COM port until the FTDI driver is
put back.
"""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = ["bridge_top.v", "lib.v"]


def run(cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=HERE, check=True)


def main(what):
    if what == "sim":
        run(["iverilog", "-g2012", "-o", "tb.vvp", "tb_bridge.v", *SRC])
        run(["vvp", "tb.vvp"])
    elif what == "build":
        run(["yosys", "-q", "-p", "synth_ecp5 -top bridge_top -json bridge.json", *SRC])
        run(["nextpnr-ecp5", "--85k", "--package", "CABGA381", "--json", "bridge.json",
             "--lpf", "ulx3s_bridge.lpf", "--textcfg", "bridge.config"])
        run(["ecppack", "bridge.config", "bridge.bit"])
    elif what == "prog":
        if shutil.which("fujprog"):
            run(["fujprog", "bridge.bit"])
        else:
            run(["openFPGALoader", "--board", "ulx3s", "bridge.bit"])
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")

"""Run the jobs in a list file a few at a time. Lines can be added to the file while the pool runs.

usage: python -I -B -u pool.py <jobs file> [--slots 9] [--logs <folder>]
Each line:  <job name> | <arguments for "python -I -B -u", run from this folder>
A line that says END tells the pool to stop once everything listed has finished.
Each job's output goes to <logs folder>/<job name>.log (results/recipe/logs unless --logs is given).
"""
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    jobs_file = Path(sys.argv[1])
    slots = int(sys.argv[sys.argv.index("--slots") + 1]) if "--slots" in sys.argv else 9
    logs = Path(sys.argv[sys.argv.index("--logs") + 1]) if "--logs" in sys.argv else HERE / "results" / "recipe" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    started, running = set(), {}
    while True:
        lines = [ln.strip() for ln in jobs_file.read_text(encoding="utf-8").splitlines()]
        lines = [ln for ln in lines if ln and not ln.startswith("#")]
        for name, proc in list(running.items()):
            if proc.poll() is not None:
                print(f"{time.strftime('%H:%M:%S')} finished {name} exit={proc.returncode}", flush=True)
                del running[name]
        waiting = 0
        for ln in lines:
            if ln == "END":
                continue
            name, _, args = ln.partition("|")
            name = name.strip()
            if name in started:
                continue
            if len(running) >= slots:
                waiting += 1
                continue
            log = open(logs / f"{name}.log", "w", encoding="utf-8")
            running[name] = subprocess.Popen([sys.executable, "-I", "-B", "-u", *shlex.split(args)], cwd=str(HERE),
                                             stdout=log, stderr=subprocess.STDOUT)
            started.add(name)
            print(f"{time.strftime('%H:%M:%S')} started {name}", flush=True)
        if "END" in lines and not running and not waiting:
            print(f"{time.strftime('%H:%M:%S')} pool done", flush=True)
            return
        time.sleep(3)


if __name__ == "__main__":
    main()

# Modal launcher for the V9 vision/cursor runs (13 December 2026). Run inside modal_exec_python with JOBS set.
import modal

app = modal.App("v9-eye")
img = modal.Image.from_id("im-eRwbEm4YWtIsjuopqV973D")
vol = modal.Volume.from_name("circuit-results")
LB = "/repo/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench"


def _run(tag, code, links, logdir, groups):
    """groups: a list of lists of shell commands. Groups run one after another; the commands of a group run side by
    side, each into its own log. Stops after the first group with a nonzero exit."""
    import hashlib
    import os
    import shutil
    import subprocess
    import threading
    import time
    sha = {}
    for f in code:
        src = f"/results/code/{f}"
        shutil.copy(src, f"{LB}/{f}")
        sha[f] = hashlib.sha256(open(src, "rb").read()).hexdigest()[:16]
    os.makedirs(f"{LB}/results", exist_ok=True)
    for s in links:
        p = f"{LB}/results/{s}"
        if os.path.islink(p) or os.path.isfile(p):
            os.remove(p)
        elif os.path.isdir(p):
            shutil.rmtree(p)
        os.makedirs(f"/results/{s}", exist_ok=True)
        os.symlink(f"/results/{s}", p)
    os.makedirs("/root/Documents/data", exist_ok=True)
    wv = "/root/Documents/data/vision"
    if not os.path.exists(wv):
        os.symlink("/results/work_vision", wv)
    env = dict(os.environ, TALK_DATA="/results/data", PYTHONUNBUFFERED="1")
    stop = threading.Event()

    def committer():
        while not stop.wait(120):
            try:
                vol.commit()
            except Exception as e:  # noqa: BLE001
                print("commit failed", e, flush=True)

    threading.Thread(target=committer, daemon=True).start()
    os.makedirs(f"/results/{logdir}", exist_ok=True)
    t0, rcs = time.time(), []
    for gi, group in enumerate(groups):
        procs = []
        for ci, c in enumerate(group):
            name = f"/results/{logdir}/{tag}_g{gi}_{ci}.log"
            log = open(name, "a")
            log.write(f"== {tag} group {gi} cmd {ci} start {time.strftime('%Y-%m-%d %H:%M:%S')} UTC, sha {sha}\n$ {c}\n")
            log.flush()
            procs.append((subprocess.Popen(c, shell=True, cwd=LB, env=env, stdout=log, stderr=subprocess.STDOUT), log))
        g_rcs = []
        for p, log in procs:
            rc = p.wait()
            log.write(f"rc={rc} at {time.strftime('%Y-%m-%d %H:%M:%S')} UTC\n")
            log.close()
            g_rcs.append(rc)
        rcs.append(g_rcs)
        try:
            vol.commit()
            vol.reload()
        except Exception as e:  # noqa: BLE001
            print("commit/reload between groups:", e, flush=True)
        if any(g_rcs):
            break
    stop.set()
    vol.commit()
    return dict(tag=tag, sha=sha, rcs=rcs, wall=round(time.time() - t0))


@app.function(image=img, cpu=4.0, memory=8192, timeout=3 * 3600, volumes={"/results": vol},
              restrict_modal_access=True)
def cpu_job(tag, code, links, logdir, groups):
    return _run(tag, code, links, logdir, groups)


@app.function(image=img, gpu="L4", cpu=4.0, memory=32768, timeout=7 * 3600, volumes={"/results": vol},
              restrict_modal_access=True)
def gpu_job(tag, code, links, logdir, groups):
    return _run(tag, code, links, logdir, groups)

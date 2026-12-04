"""Print job lines for step 1 (pass_marks_step1.txt), in the form pool.py reads.

usage:
  python -I -B step1_jobs.py main               the 45 main runs, the standard network's missing seeds, flat start seed 1
  python -I -B step1_jobs.py second <run> ...   the second pass (4,000 updates, three seeds) for the runs named
  python -I -B step1_jobs.py flat23             the flat start on seeds 2 and 3
Longest runs are listed first.
"""
import sys

ORDER = ("e2.labelled", "e2.binary", "e2.level", "e2.pulse", "e5.both_always", "e5.port_dropout", "e5.general_only",
         "e1", "e4", "e6", "e7", "e3.labelled16", "e3.dials4x4", "e3.labelled64", "e3.dials8x8")


def lines(start, seeds, runs=ORDER, updates=1500):
    tag = start if updates == 1500 else f"{start}{updates}"
    for run in runs:
        for seed in seeds:
            extra = "" if updates == 1500 else f" --updates {updates}"
            print(f"{tag}_{run}_s{seed} | step1.py {run} --seed {seed} --start {start}{extra}")


what = sys.argv[1]
if what == "main":
    print("# step 1, main runs: the picked fixed start, 1,500 updates, seeds 1 to 3 (pass_marks_step1.txt)")
    lines("rest", (1, 2, 3))
    print("# the standard network on the seeds it had not been run on (lane_bench.py unchanged)")
    for seed in (2, 3):
        print(f"gru_s{seed}_a | lane_bench.py e2,e3 --seed {seed} --only gru --device cpu --tag _gru --out results/step1/gru")
        print(f"gru_s{seed}_b | lane_bench.py e5,e4,e7 --seed {seed} --only gru --device cpu --tag _gru --out results/step1/gru")
    print("# side question, no mark: the flat start, seed 1")
    lines("flat", (1,))
elif what == "second":
    print("# second pass, declared in pass_marks_step1.txt: 4,000 updates for the runs that missed a mark, and their partners")
    lines("rest", (1, 2, 3), runs=[r for r in ORDER if r in sys.argv[2:]], updates=4000)
elif what == "flat23":
    print("# side question, no mark: the flat start, seeds 2 and 3")
    lines("flat", (2, 3))
else:
    sys.exit(__doc__)

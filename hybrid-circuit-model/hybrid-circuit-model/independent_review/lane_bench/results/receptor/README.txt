results/receptor: B2 of proposal_before_v1.md (receptor bank and cell settings), run on Modal on 11 December 2026.

- digest.txt: every run's score, the marks, the predictions and the cross-check against the PC's step 1. It was
  worked out on Modal from the runs' JSON files and copied here unchanged (same sha256:
  e05d965a8d1b4412100ffc109c46a5bfb83eb5e93914be604322f98fd7f7c777).
- The full JSON files (curves, final scores, the per-update trace) and each run's log stay on the Modal volume
  "circuit-results" of the owner's workspace (environment "Testing"), in receptor/ and receptor/logs/. To copy them
  here, with the Modal command-line tool signed in on this PC:
      modal volume get --env Testing circuit-results receptor results/receptor/modal
- Code: receptor.py (sha256 e065265aa17391fcadccff915012a95e20a8790216438e45265c535c0783013e) on the public
  repository at commit a45bb6f, PyTorch 2.15.0 for CPU, 2 cores and 4 GiB per run, 2 threads.
- Marks and predictions were written before the runs: pass_marks_receptor.txt.

results/receptor_b2c: B2c (the rest of step 1 at 4,000 updates), run on Modal on 12 December 2026, 12:50-1:45 am.

- digest.txt: every run's score, the marks and the predictions. It was worked out on Modal from the runs' JSON files
  and copied here unchanged (same sha256: 37a4d9b509daebfe0e214eb74d1b4216a3c900097df09fdc9cf25d8b4b5e7e63).
- The full JSON files and logs stay on the Modal volume "circuit-results" (environment "Testing"), in receptor_b2c/.
  To copy them here: modal volume get --env Testing circuit-results receptor_b2c results/receptor_b2c/modal
- Code: receptor_b2c.py (sha256 e0ef6020...), which imports receptor.py (e065265a...), on the repository at a45bb6f;
  PyTorch 2.15.0 for CPU, 2 cores and 4 GiB per run. Marks written first: pass_marks_receptor_b2c.txt.

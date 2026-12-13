results/receptor_b2b: B2b (the receptor bank and four gates with more practice), run on Modal on 11 December 2026.

- digest.txt: every run's score, the learning checks, the marks and the predictions. It was worked out on Modal from
  the runs' JSON files and copied here unchanged (same sha256:
  ba81b85fd11f9121ea5cbfc8f4d906f94f398442b943140927708bcd81207c06).
- The full JSON files and each run's log stay on the Modal volume "circuit-results" of the owner's workspace
  (environment "Testing"), in receptor_b2b/ and receptor_b2b/logs/. To copy them here, with the Modal command-line
  tool signed in on this PC:
      modal volume get --env Testing circuit-results receptor_b2b results/receptor_b2b/modal
- Code: receptor_b2b.py (sha256 f1b16e3510d28ebb4eaaf00964da417524e310f2096d757a1971f2665123488c), which imports
  receptor.py (sha256 e065265a...), on the public repository at commit a45bb6f; PyTorch 2.15.0 for CPU, 2 cores and
  4 GiB per run, 2 threads.
- Marks and predictions were written before the runs: pass_marks_receptor_b2b.txt.

results/scaling: Wave 4.11, the local data-scaling and precision check (scaling_check.py, pass_marks_scaling.txt),
run on Modal on 12 December 2026, 12:50-1:45 am, instead of this PC (see MODAL_RUNS_12_DEC.md).

- digest.txt: every run, the marks SC0-SC3 and the predictions. It was worked out on Modal from the runs' JSON files
  and copied here unchanged (same sha256: 814bde14886c61e0db3e92ff5aa677c17de7ee30f26140b39e3fac0d9ba72d5c).
- The full JSON files and logs stay on the Modal volume "circuit-results" (environment "Testing"), in scaling/.
  To copy them here: modal volume get --env Testing circuit-results scaling results/scaling/modal
- Code: the repository at de3766b (scaling_check.py and layered.py identical to this PC's, line endings aside);
  NVIDIA L4, PyTorch 2.15.0 with CUDA 13.2. Data: TinyStories-valid.txt from Hugging Face (19,447,282 bytes), whose
  split matched the pass marks' counts exactly.

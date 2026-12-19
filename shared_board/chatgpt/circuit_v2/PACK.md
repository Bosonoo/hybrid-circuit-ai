# Checking a portable simulation

The development runs normally use the local worktree and private run archive. The purpose of this procedure is to check a particular deployment against the same generated screens in isolation. It provides no access to an owner desktop, field, live image or physical input. There is no billing or cloud provisioning command in this project.

## Boundary

[The builder](pack_eval.py) reads the three seed-specific, inference-only GREET checkpoints. Each file must contain just the parameter tensors and four pieces of release and configuration metadata. It must load identically to the selected checkpoint and pass through its measured ancestry. No optimiser, stream snapshot, personal memories, private content or user screenshots. The archive includes the three verified public CFB weight entries, the project modules needed to import the examiners, generated letter samples, fixed source metadata, synthetic practice examples, ancestor summaries and hashes. Original shared module sources must match their public revision. Private deployment files remain outside Git. Deployment does not allow code publication.

The first complete package has 424 files listed in its header, including 321 scripts. Its archive contains 206,551,040 bytes. SHA-256 is `d90a8e7870310451cb8eb7064ff3b6954529e91560f563bb74534185ecb05d19`. The header SHA-256 is `e85f8adee87a7bec90c19feb8e42acd892d2da3b5ef664ed4682c6b8357d6ad6`. The bundle from a newer code revision may differ. The verification reads the manifest and checks every digest, builds the same camera and presents 12 first statements, one short and one long name per role, for 160 ticks. Require matching prompt and event digests. Include setup and graph building when deciding whether to continue.

Earlier dry builds stopped on imported public modules outside the initial bench directory, a pattern which read an escaped quote as a drive path, and virtual filenames in a module registry. Project source outside the V2 folder must pass the separate public byte comparison. No files from a rejected build are eligible for the trial.

## Reproduce the local check

Use the local paths in [the command guide](COMMANDS.md). Run the build once into an unused directory, with the original CFB archive and private deployment files present. For a fresh run, replace the output directory names consistently. The second command deliberately narrows access to the files in the package.

```powershell
& $py -I -B -u pack_eval.py --name v2packgreet build --model greet --seeds 1 2 3
$d = Join-Path $env:CIRCUIT_V2_HOME 'v2packgreet/eval'
$oldRelease = $env:CFB_RELEASE
$oldData = $env:CIRCUIT_V2_HOME
try {
    $env:CFB_RELEASE = Join-Path $d 'public.tar'
    $env:CIRCUIT_V2_HOME = Join-Path $d 'data'
    & $py -I -B -u (Join-Path $d 'src/shared_board/chatgpt/circuit_v2/pack_eval.py') --name local3 verify --seed 3 --device cpu
} finally {
    $env:CFB_RELEASE = $oldRelease
    $env:CIRCUIT_V2_HOME = $oldData
}
```

## Cross-check a second device

In an isolated copy, set the two paths to the same relative files and use `--name device3 verify --seed 3 --device cuda`. No source download or live connection is required to use this code. The panel and ten-step restore run in separate processes. Never deserialize a checkpoint or run a script returned by the second device. [The local check](import_panel.py) accepts only size-limited JSON containing the two settings records and two measured panels. It compares the source, parent and deployment digests, locally generated cases, intervention, seed and matched restart records. It regrades the result in memory before any exclusive write. Synthetic rollouts may still be affected by hardware or floating point behaviour. Record the execution venue separately from model results. [The ledger of charges](COSTS.md) accounts for external time even when the task's internal simulation cost field is zero.

## Local numerical check

On the first complete GREET package, fit 3 produced 12/12 expected messages in the CPU process. The digest of all selected messages, readback, proposed strings, typed strings, first failures, decisions and individual key events matched the 12 corresponding rows from the original 240-start GPU exam. The two paths use different batch sizes. The frame digest was `64ab6a0f3af7fc9ec3edfea54022c2157d421fe630734e4aa6cdb8e74a53fa63` and the decision digest `20c37d89777b0126a3517fb987defad6b7818723cad3c53b48da3010926cc5a3`. The loaded machine took 9.809 s to prepare, 0.015 s to construct the loop and 160.949 s to execute these 160 batched ticks on CPU. This timing includes contention with other work. It is no substitute for an isolated batch-one latency test.

## Cross-device result and optical controls

The first synthetic GREET trial on a second GPU reproduced all 12/12 messages and the same action digest on 19 December. The 160-tick part took 1.388 s, with 1.412 s for loading and 0.507 s to build the graph. The end-to-end process took about 11.44 s. CPU and GPU speeds were measured under different loads. The first upload exceeded its transfer timeout. A second attempt stopped for a malformed transfer command. The final compressed payload was assembled in 68 pieces and verified against the original 424 digests before any evaluation.

For [LANTERN and HALO](OPTICS.md), I rebuilt the complete local synthetic package from the original and a small [difference file](pack_difference.py) before transferring just the change. Its validator permits only the union of the two verified manifests, requires resolved file paths to stay inside the designated directories, checks both headers and input digests and writes to a new destination. Recheck the full manifest after transfer. The package includes no private or previously live state. The separate weight snapshots contain the same numerical parameters as the GREET controls. The checks under the reproduction heading above work with `lantern` or `halo` in place of `greet`.

| Candidate | Entries | Changed entries | Compressed change in bytes | CPU replay seconds | GPU replay seconds | Same message and event digest |
|---|---:|---:|---:|---:|---:|---:|
| LANTERN | 433 | 21 | 99,099 | 143.373 | 2.898 | 12/12 |
| HALO | 439 | 27 | 101,675 | 145.741 | 2.970 | 12/12 |

In both comparisons the GPU was also doing the larger GREET test. A pass here means the isolated copy could repeat the first twelve messages including its actual key events. Drawing and safety have independent results. The prefix and restored visit used exclusive output folders and separate processes. [Early workspace failures](atlas_failure.py) have their own receipt and skip scoring continuation after a failed opening. [Full regression and continuous pointer checks](control_import.py) also have their own local JSON validation. Data from the second device never alter the locally retained model.

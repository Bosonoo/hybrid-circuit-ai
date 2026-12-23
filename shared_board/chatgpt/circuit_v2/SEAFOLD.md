# SEAFOLD • taking the writing test to a temporary GPU

[Question and pass lines](INCHARACTER.md) · [Cost and release record](COSTS.md) · [Inputs](seafold_origin.py) · [Packer](seafold_pack.py) · [Transfer](seafold_parts.py) · [Independent checks](seafold_verify.py) · [Runs](metrics/seafold_runs_01.csv)

A useful rental must shorten the time until a completed lesson **and a checked answer** are back on the local machine. Measure setup, both transfers, fitting, generation, replay and final closure. These figures concern direct language only. Scoring a story still requires an appropriate choice and consequence in each of four related histories. A quicker training step says nothing about the story.

## Timing trial

The timing trial starts at random weights using exactly the same 52,464,160-parameter topology, 4,524,288 enabled parameters, 28,197 activity values per stream and the 16 × 224 practice size. The 22-file uncompressed packet was 8,089,600 bytes, SHA-256 `0557ddcaaf9f523023fa04def0c2bb6a33c92958f2c2a96ce68ab03e1b5f5f1e`. Only 11 distinct updates and a shortened generation exercise. Count ten steps repeated for verification as time, with no extra learning credit.

* First 4090, runtime image. A compiler was missing at the first Triton dispatch. No complete update, no result. Shutdown was delayed by a missing noninteractive confirmation option. Both shutdown paths now provide the option and preflight checks the installed CLI before a rental.
* Second 4090, PyTorch 2.9.1 with CUDA 12.8 development tools. 193.19 seconds to first connection, 6.18 to test the environment, 7.41 to move 726,649 compressed bytes and verify the expanded packet. Four commands including setup took 12.42, 10.94, 10.49 and 10.45 seconds. Their internal timings were 6.586, 4.509, 3.081 and 3.057 seconds. Repeated update time averaged 178.33 ms. Peak allocated memory was 2,645,440,000 bytes. Loss went from 12.893 to 12.094. All ten updates after restart matched. Both generation passes matched over 125 ticks. No quality result from this arm.
* Return time on one connection was 334.48 seconds. Recovered the data through a separate numerical receipt and eight verified parts before the first copy arrived. The original programme then refused to overwrite that copy. Its duplicate-directory failure remains recorded. From the order, verified results took 583.20 seconds and confirmed removal 627.23 seconds. This was a poor trade for a short run. The follow-up tests a complete course with segmented transport in each direction. The results here are remote receipts with local validation, without independent hardware attestation.

## Scope of the checked export

Use only the owner's explicit allowance for temporary training with these verified public and synthetic parents. No live state, conversations, personal data, captured screens, optimizer, private checkpoint, downloaded training documents or tokenizer text belongs in the package. The 52M weight vector is unpublished. The public repository carries source, training conditions, counts and hashes. The tests run on offline synthetic exchanges.

1. `seafold_origin.py` checks 28 pinned source files (7,400,149,312 bytes) and ten derived caches. The broad inventory includes held material for verification. It checks actual training and validation file lists separately. The 65 distinct numerical shards include 51 PROSE practice parts, eight BALLAD parts, three development parts and three additional replay parts. The fourth replay part is already counted in BALLAD. The original public source declarations and generation rules are in [the reading material](books_source.py), [additional sources](book_library.py), [dialogue](book_supplement.py), [long form](book_extra.py), [chapters](book_shelves.py), [synthetic examples](book_cast.py) and [practice](book_ballad.py).
2. Match the two original lesson configurations, historical programme contents and numerical digests. Each PROSE large parent finished at 32,000 updates. The corresponding BALLAD fits finished at **15,000 / 9,000 / 18,000** of 18,000 planned. Compare within seed. Check the later training streams, code and model chain through REFRAIN once, ORCHARD plain, LONGVIEW fade, AUTOGRAPH independent and SCRIPTORIUM open. SPINDLE and HINGE contribute lesson material. No separate trained agent answers the questions. This audit checks the saved fingerprints against reviewed sources and intermediate receipts. It does not rerun the entire pretraining corpus from scratch.
3. Verify each final parameter in order against the loaded parent. The local export contains precisely 209,856,640 little-endian float32 bytes and no other state. The first seed matches `ff408c5c810c77481daae03eafe5ba7723e891923d12897c8672c1115e6adb83`. The disk guard stopped the first save after proof, before a copy was made. A second full verification produced the same proof. The approved 23-file first-seed packet is 217,948,160 bytes, SHA-256 `b446c25641979c39c0002f920ad698ec4966544da5fca3b8875189fc59a764be`.
4. The packer takes an explicitly staged clean export. It adds the reviewed Python files, numerical practice and test inputs generated from [the local lesson](incharacter_lesson.py), and the manifest. No held answer, downloaded dataset or document appears as an extra file. Practice does include synthetic replies and supervision. Every tar member has stripped metadata, fixed size and a checked digest. The shipment must be byte-identical to the independently retained seal.
5. Only bounded, predeclared, non-executable numerical results may return. Recheck the local hashes of the trained layer, the step-60 continuation through 70 in a new process, individual steps and the full replay proof. Recompute prompts, noise, practice arrays and grades locally. Never import a remote module or deserialize a returned checkpoint. Treat successful remote replay as same-device evidence. A GPU repetition of a local history adds zero independent seeds.

## Reproducing the work

From this directory use [the local environment](COMMANDS.md), the original verified private research cache and a fresh output folder. The archive commands require new destinations. Use the timing path without any prior weights. The last two commands of the second group require a **separately authorised** parameter export. They prepare private local material and never create an instance or upload files.

```powershell
& $py -I -B -u seafold_pack.py $h 1 v2seafoldtiming1 archive
& $py -I -B -u test_seafold_link.py
& $py -I -B -u test_seafold_parts.py (Join-Path $h 'v2seafoldtiming1')

& $py -I -B -u seafold_origin.py $h 1
& $py -I -B -u seafold_origin.py $h 1 --export-reviewed
& $py -I -B -u seafold_pack.py $h 1 v2seafoldcourse1 approved archive
```

The private launcher checks every open lease and project invoice, fresh verified single-device quotes, storage, both transfer rates, account credit and the remaining allocation. Reserve setup, all evaluations, recovery and 25% margin. The first full trial allows a maximum 1.35 hours before shutdown plus 0.2 hours provision, 32 GB temporary disk and 12 / 1 GB transfer allowances, under USD 3 combined pilot risk. Start an independent stop before submitting a single request. Bind to only that request and the previously unseen instance it creates, close on success or failure and confirm absence. A failed connection or a storage limit never authorises a second order automatically. Use a private per-run login with no key forwarding. Do not reuse the workspace. All provider identifiers and access details stay out of this repository.

A freshly created temporary worker needs a functioning compiler and driver. Set one thread for OMP, OpenBLAS and MKL, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Check `seafold_link.input_check` before transmission. `seafold_parts.push` takes an isolated working-directory command callback, an allowlisted archive, digest, approved weight hash and progress function. Verify 4 MiB parts in groups of at most eight before joining and checking the entire tar. From that extracted directory set `root` to its absolute path and run the following. The first loop is for the approved course only. On a timing packet use only `aligned` and replace `course` by `timing`.

```sh
for arm in frozen aligned shuffled
do
  if [ "$arm" != frozen ]
  then
    python -I -B -u seafold_trial.py "$root" cuda "$arm" pre course || exit 1
    python -I -B -u seafold_trial.py "$root" cuda "$arm" fit course || exit 1
  fi
  python -I -B -u seafold_read.py "$root" cuda "$arm" exam course || exit 1
  python -I -B -u seafold_read.py "$root" cuda "$arm" replay course || exit 1
done
```

In actual use the private launcher pulls and checks each condition before starting the next. `seafold_parts.pull` takes the locally pinned [return code](seafold_link.py) as input. `seafold_link.receive` checks the bounded stream in memory before writing into a new per-arm folder. The retained parent packet and returned change suffice to recreate the final model. Use `hardware.json` with the recorded device on the *local* side for frozen exams, separate from the tar. Once results return, run

```powershell
& $py -I -B -u seafold_verify.py $h v2seafoldworker1 aligned timing cuda
& $py -I -B -u seafold_verify.py $h v2seafoldcourse1 frozen course cuda
& $py -I -B -u seafold_verify.py $h v2seafoldcourse1 aligned course cuda
& $py -I -B -u seafold_verify.py $h v2seafoldcourse1 shuffled course cuda
& $py -I -B -u seafold_scores.py
& $py -I -B -u test_seafold_public.py --public
```

The full commands depend on completed results. The local timing worker directory is a second verified copy of the 22 packet members plus the local device receipt, so a different backend can use the original in parallel.

## Returning results with a fluctuating local disk

Use [the return slot](seafold_vault.py) and [offline corruption tests](test_seafold_vault.py) for the larger packet. The test reconstructed a real 18,105,857-byte receipt from the first successful timing worker, read every returned artifact, detected altered and truncated bodies, rejected a different arm, duplicate write and damaged padding, then unpacked the original byte-identically.

* Trial three started and passed the environment check. Outbound progress reached 24 of 52 pieces at 276.91 s. Local free space fell below 15 GiB and the supervisor closed the worker. No training began. No score.
* Trial four fully reserved 94,371,960 bytes. The provider had not started the environment when the ten-minute startup window expired. No packet was transmitted. No score. Both closures were verified.

The reserve is three new, exclusively created files of 30 MiB plus a 40-byte length and checksum header each. Check allocated bytes on disk including the actual physical size on Windows. Prepare on a volume with more than 16 GiB free. Retain the separate 15 GiB floor before starting new bulk writes. During transfer monitor the 12 GiB in-progress floor and stop on sustained loss. An extant file cannot be reused for another experiment. Verify the arm, source digest, lengths, per-file hashes, finite weights, training and replay. Write only the reserved, unused extent. Flush body and header separately, reread, validate and compare while the worker remains available. Preserve all successful sealed arms even after a later failure. After closing, recheck the local envelope against the independent plan before unpacking. Recompute results locally, including all held outcomes. A matching numerical record can establish reproducibility of these bytes. It cannot authenticate the remote hardware.

```powershell
& $py -I -B -u test_seafold_vault.py $h
# After confirmed shutdown, one example using the private per-attempt directory.
& $py -I -B -u seafold_vault.py $slots (Join-Path $h 'v2seafoldcourse1') course aligned
& $py -I -B -u seafold_verify.py $h v2seafoldcourse1 aligned course cuda
```

## First completed 52M transfer and return • 23 December

Trial five used the verified seed-one parent. [RIVERMARK](RIVERMARK.md) covers results and one masked reading. Parent 52,464,160 parameters, each independent fit updated 4,524,288 weights. The initial aligned loss of 3.644 reached 0.292 and the misassigned lesson went from 3.646 to 0.293. Both preserved the exact 61–70 restart check. The lower training losses left the key question of generalising across new bindings unresolved. See the [measurements](metrics/seafold_runs_01.csv) and [held comparisons](metrics/seafold_comparison_01.csv).

| Elapsed component on a single 4090 | Seconds |
|---|---:|
| Boot through readiness | 200.15 |
| Environment probe and transfer to assembled packet, 217,948,160 bytes | 327.30 |
| First exam and reverse replay, parent | 13.77 + 13.61 |
| Paired update loops including the repeated ten | 10.922 + 26.502 |
| Paired exam and replay | 14.82 + 15.18 |
| Shuffled update loops including the repeated ten | 9.043 + 29.158 |
| Shuffled exam and replay | 14.91 + 14.45 |
| Complete through all sealed returns including overhead | 850.86 |
| Through confirmed removal | 868.78 |

Those component times are nested in the final totals. Invocation, file and dependency checks cost time too. Each model got its own reverse replay on the same host before returning. The laptop rechecked trajectories, masks, timing constraints, exact case generation, grade computation and packet integrity. The four verification passes across the timing trial and this real comparison yielded 761 update records including 20 duplicated restart steps here. No claim of same-speed or byte-identical local GPU inference. No complete local aligned reference for a measured end-to-end speedup. Most rental time went into boot and transfer. The next resources are for replication on the same GPU class, with no change to model size or state.

## Second writer • include the failures

The new repeats keep the approved weights-only rule and all lessons unchanged. After the sixth attempt stopped on unequal replay we required two extra probes and the original exact reverse replay for each returned fit. [First additional auditor](seafold_audit.py) · [Strict subset correction](seafold_repeat.py) · [Tests](test_seafold_repeat.py) · [Range transfer](seafold_courier.py) · [Resumable parts](seafold_ferry.py). For each arm compare the 18 panels per direction, including held state digests, generated pieces, time and step counters. No change in the success threshold. An arm with a missing or damaged result is inadmissible even if it passed on the worker.

| Attempt | Observation | Accepted |
|---|---|---|
| 6 | Parent failed exact replay. Cause unresolved. | Nothing |
| 7 | Parent passed forward, reverse and original replay. Aligned fit ran but its additional examiner rejected the wrong set of return keys. | Frozen only |
| 8 | Aligned fit cleared all checks. Return interrupted before sealing. | Nothing |
| 9 | Transfer out failed during part 23. | Nothing |
| 10 | No matching issued instance or billing line. Nothing transferred. | Nothing |
| 11 | Both lessons cleared all checks and local regrading. | Aligned and shuffled |

All times and costs remain in [the attempts](metrics/seafold_attempts.csv), [failures](metrics/seafold_failures.csv), [audit rows](metrics/seafold_audits.csv), [deliveries](metrics/seafold_deliveries.csv) and [cost reconciliation](COSTS.md). Commands in this project omit private account and host identifiers. Recount with `python -I -B test_seafold_receipts.py --public`. The indices in those files describe successive attempts by this study. They are not provider identifiers.

The return on attempt 11 used at most four simultaneous connections and SHA-256 checks on the complete file. Only fixed, pre-authorised byte ranges of the numerical result may be retried. Readiness took 312.05 s. Runtime probe 4.52 s. Outbound 238.07 s. Training and evaluation accounted for about 177 and 178 s for the two methods, including audits and returns. The paired stage took 935.19 s to confirmed removal. The loss on both training sets fell to about 0.34. **Neither lesson solved a single full plot quartet.** Setup, traffic, repeated attempts and regrading need to be counted in any value-for-money comparison.

## What the laptop CPU and the 4090 actually timed

The second side of the fresh timing comparison is now verified. Same packet manifest beginning `e0bd126eda9268972c`, practice stream, 11 updates including a save after one, ten repeated steps from that save, two 125-tick reads. Random initialisation rather than the learned author. Run the timing commands above for the CPU with the original `v2seafoldtiming1` directory and `cpu` in place of `cuda`. Verify with `python -I -B -u seafold_verify.py "$H" v2seafoldtiming1 aligned timing cpu` in the CPU runtime. The private local directory and the rented worker each start with their own verified copy. Preserve both sets of receipts.

| Internal time in seconds | Laptop CPU | Rented 4090 |
|---|---:|---:|
| First training process | 264.411 | 6.586 |
| Restarted training process | 204.375 | 4.509 |
| First reading | 26.652 | 3.081 |
| Repeated reading | 24.061 | 3.057 |
| Sum | 519.498 | 17.232 |
| Mean update on the repeated ten | 19.8118 | 0.17833 |

About 111× for the repeated update and 30× for those internal timers. Each caller also pays for startup, transfers, waiting, local checks and any retries. The successful timing lease lasted 627.23 seconds all the way to removal and an earlier attempt failed. Local internal timing excludes waiting too. We do not have equal end-to-end start clocks, so neither ratio is a total speedup. The CPU ran alongside other work. CPU loss went from 12.8924 to 12.0896. Initialisation and floating point can differ between devices. All ten repeated updates matched within each device, with exact local read replay. This comparison excludes the laptop GPU and gives no evidence of story improvement.

## Third seed admission

Attempt 12 ended before training when free space remained below the local system reserve after four outbound parts. Retain 12 GiB as the floor during operation. Retry requires a stable local preflight, fresh quote, approved original weight digest and three allocated return slots. The pause can now last at most 150 seconds subject to the independent time cutoff. No fit, returned score or credit for the partial transfer.

## Third returned course • 23 December

Attempt 13. The new preflight cleared. Fixed original archive, 52 verified parts, 20 response members for frozen and 23 apiece for the aligned and deliberately mispaired courses. All three exact reading receipts matched. Forward and reverse extra audits returned no disagreements. Verified after unpacking locally. Time to verified release 795.899 seconds including roughly 440 before the first exam. Each fit took 360 updates plus the ten repeated steps from the save at 60, batch 16 and 224 ticks. Mean timed step after restart 52.2 and 50.2 ms. Training loss 2.8646 to 0.2532 and 2.8655 to 0.2562 respectively. Total project billing now covers 23 closed rentals. No result requires keeping a worker. See [the cost ledger](COSTS.md).

Repeat the local packet and verification commands for the corresponding seed, replacing the final numerical suffix as well as the seed argument. The second original course returned the frozen arm earlier and the two fits later. The third returned all three together. The proof of this particular training and regrade is in [runs](metrics/seafold_runs_01.csv), [scores](metrics/seafold_summary_01.csv) and [all paired outcomes](RIVERMARK.md). The operator's credentials, remote identifiers, live provisioning and connection details remain private. Replaying the learning and scoring steps locally has no dependency on a live rental.

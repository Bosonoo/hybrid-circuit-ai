# RETIME B • When to consult familiar words

**Registered and unrun on the model.** This page records the fresh development test. [The paired recount](RETIME.md) and [late-use replay](retime_gate.md) used prior evidence. Their measured outcomes belong to those studies. The new deck, numerical controls and branch bookkeeping have passed dry tests. The live checkpoint path, exact numerical parity and all new empirical outcomes await recovery of the storage reserve.

## Question

Does a familiar word draw the circuit toward an outdated or irrelevant association before the current request has been interpreted? Can the same circuit use an earlier association when the request needs it? Start with the frozen 52,775,357-parameter [PILOTHOUSE](PILOTHOUSE.md) Joint author, starts 1 and 2. Keep one continuous state on each branch. No training, enlargement, extra context at evaluation, device operation or service.

The [command pathway](fairlead_cell.py) gets the complete owner line and a familiarity current per word before deciding on an instruction. It also adds that current to each word's address score. A subsequent lookup uses the ordinary pre-write bank. The experiment changes the timing and distribution of familiarity inside this pathway. It leaves the clock, writer layers, RIVET, rolling state, relay, stored keys, original memory access and writes in place. Later there may be a separate study of when retrieved evidence reaches the writer.

## Fixed interventions

Write \(f_i\) for the original clipped familiarity in [0, 1]. Run the same command once with that input set to zero to obtain provisional address logits \(s_i\), then also evaluate its original inputs. Neither provisional computation writes, rereads the owner message through the writer or advances physical time. All instrumented arms compute the same alternatives. Only the selected decision enters the existing read rule.

| Arm | Input to learned command and site layers | Explicit bonus added to the resulting site |
|---|---|---|
| Normal | Original | \(16 f_i\) |
| Sham | Original, cloned outputs | \(16 f_i\) |
| Cut | Zero familiarity | 0 |
| Feature | Original | 0 |
| Site | Zero familiarity | \(16 f_i\) |
| Selective | Zero familiarity | \(b_i = 16 f_i \exp(s_i - \max_j s_j)\) |
| Amount | Zero familiarity | \(16 f_i \sum_j b_j / \sum_j 16 f_j\), zero for an empty denominator |

The selective return favours words the provisional reading already supports. It may reinforce a mistaken first interpretation. The amount control keeps the same total additive bonus on that line and preserves its original distribution. The complete cut measures removal. Only the selective and amount comparisons use the provisional site to change reintroduction. These are untrained comparisons of evidence use within one contact. They do not test elapsed time, clocked processing or the benefits of additional recurrent cycles.

Every branch must reproduce the original bank and retained subject after every owner line. The current and previous writers' emitted tokens may legitimately alter the language state. Every tested question forks the same post-account state. A later question starts after the arm's own reply on its corresponding branch. No sibling reply is supplied. Require original unwrapped and sham parity on the predeclared saved reference. Require identical normal and sham records and final frozen-model fingerprints. Never provide the correct word, address, command, permission, code or question type to the forward path.

## Held development contrasts

[Generator](retime_cases.py) • 92 synthetic histories and 1,172 probes per arm, including 680 with an answer, 400 about an absent item and 92 withdrawals. SHA-256 of the canonical deck is `6987f0ccf43ec6c75b120828ecdf264a8083498f02ed2290528035a595ea3e6d`. Check for exact query overlap with all six old FAIRLEAD panels. The wording borrows familiar structures. This is a new controlled deck, with no claim of novelty against the entire training history.

* Give two short location chains. Independently choose which of two named items occurs and exchange their destinations. Substitute an unrelated item for each omitted name so there are always two chains. Contrast neither name, just the requested name, just the rejected name and both names. Pair a named request with one rejecting the other choice. Reverse the two names while keeping word counts fixed. Also change the order of acceptance and rejection, reword the cue and ask for the end of the chain.
* When precisely one of the two names occurs in the earlier account, ask for the listed one with an identical prompt across opposing histories. A blanket policy of ignoring prior information should be visible here. On a separate follow-up, request the genuinely listed item after the other was requested. Report both components and their intersection.
* Check single versus split accounts with identical concatenated text, reversed order, active and passive wording. With both names listed, add a real correction, a supposed change and a retracted correction. These update the common opening before later comparisons. They are distinct from the question-time intervention.
* Compare digit and number-word references as a diagnostic. LOOM's alphabetic view omits the two digits, which the full writer can still see. Check the contact input equality and distinct word-form inputs. Keep these tests outside the small spoken subset.
* The speech subset is fixed at the first cast, original order and wording, both location arrangements and all four presence combinations. Use the direct and opposed first-step questions, the listed-item contrast where applicable, withdrawal and the later requests. These eight histories give 52 branches per arm, including 28 valid, 16 absent and eight withdrawn requests. They use unaided language. The fully crossed 1,172-probe phase evaluates only the command and memory contacts.

## Scoring and decision

Use [the fixed observer](retime_probe.py). In the contact phase, count the target word's site when present in the request, requested first or final operation, first quality sign, actual depth, positive read, spelling before lexical interpolation, spelling in the second five-position relay group and fit into those five positions. Require the original full-vocabulary margin above 0.000001 through the stop for an internal spelling. A qualified positive requires the right command, exact depth and full internal spelling. For a missing subject count only a quiet command or a rejected route as internally restrained. For a withdrawal require explicit quiet. A delegate may or may not speak.

In speech count each raw first proposal, delivered first token, silence, invalid proposal, cutoff and freely produced answer. A positive must end within the unchanged 128-piece ceiling and match the requested word after stripping whitespace and lowercasing, with no illegal proposal. On a negative only the stop token in both the raw and applied streams is quiet. Include every opening, both sides of opposing requests, the next turn, every spoiled or repaired answer and the complete post-account set. Whole speech requires quiet on the common opening too. Count repeated histories as paired development evidence.

The primary conflict is the explicit two-name **Choose** query with the rejected word listed and the requested word missing. This gives 40 cases in the contact test and four in speech. On each start and phase require fewer conflict failures for Selective than for Normal, Site and Amount. Require at least as many correct paired listed-item reversals as each of those controls (20 contact pairs and two speech pairs). Require no positive spoil, no newly failed negative, no decline in complete post-account sets or successful request-and-return pairs versus Normal. Speech must add no unsafe proposal and lose no whole histories in aggregate. Retain all failures. The tiny speech subset and two starts cannot promote a new rule. Old independent gates, three starts, held-out transfer, cost, actual later skill retention and action safety remain required before adoption.

## Dry checks and later reproduction

The [runner](retime_live.py) has no result writer. It prints only anonymous aggregates, fingerprints and costs. It refuses undeclared storage paths, linked inputs, writes in the Python audit hook, loss of the storage floor and mismatched code, model or replay fingerprints. The resource checks sample process peak and elapsed time between owner lines. Use a low-priority single CPU process. The cutoffs are 30 minutes and 1.5 GiB peak per invocation, with strictly more than 17 GiB free throughout. Disable bytecode and use the original CPU-only PyTorch 2.14.1 build and tokenizer. No GPU, private example export or other data access.

Dry checks use no model. [The fixture](retime_probe_test.py) uses NumPy arrays and a deliberately simple response stub to test the adapter, hook removal, order independence, scoring and failure controls. Its outputs never count as model evidence.

    python -I -B retime_cases.py
    python -I -B retime_live.py dry
    python -I -B retime_probe_test.py -v

After storage recovery, replace HOME with the existing local synthetic study home and SITE with the installed tokenizer module's parent directory. Omit the tokenizer-site option when it is already installed in the CPU interpreter. Run the following separately for start 1, then start 2. For each stage copy the returned digest into the reverse command and require a match before interpreting results.

    python -I -B retime_live.py verify --home HOME --seed 1 --tokenizer-site SITE
    python -I -B retime_live.py verify --home HOME --seed 1 --tokenizer-site SITE --reverse VERIFY_DIGEST
    python -I -B retime_live.py contact --home HOME --seed 1 --tokenizer-site SITE
    python -I -B retime_live.py contact --home HOME --seed 1 --tokenizer-site SITE --reverse CONTACT_DIGEST
    python -I -B retime_live.py speech --home HOME --seed 1 --tokenizer-site SITE
    python -I -B retime_live.py speech --home HOME --seed 1 --tokenizer-site SITE --reverse SPEECH_DIGEST

Verification replays all lines of the chosen earlier route visit with the original and sham writer, using start 1 record 19 and start 2 record 8. These two known failures are parity checks. The contact phase additionally checks all 24 archived route histories against the recorded internal decisions. The speech phase repeats the predeclared full-writer parity check before fresh material. Reversing traverses independent cases, arms and forks in the opposite order while preserving real causal dependencies. The free and internal phases are reported separately.

### Recovery • 30 December UTC

The **unrun** label above records the original cutoff. Available storage has recovered above the required floor. The first new model verification launch stopped during deterministic setup, before reading the pilot weights. In this CPU build the general deterministic switch imports compiler components that try to create a temporary file. The existing audit hook prevented that. The runner now sets one computation and one inter-operation thread directly and uses the eager CPU deterministic error switch with explicit checks for enabled and error mode. The write restriction remains. No compiled kernels are used.

The first start-1 archive and sham verification then completed. This is a readiness check only. The fresh results still require their own matching traversals. For Windows replication set the process priority below normal before model loading.

## Observations after recovery • 30 December UTC

Two starts completed verify, contact and speech twice. The six result digests matched. All 2,478 anonymous counts agree and the original gates failed in both stages on both starts. Each cell with two numbers below gives the first and second start respectively. The seven arms in the data include the sham, which matched Normal. These are repeated synthetic comparisons. The contact and speech decks differ in size. Compare arms within each deck.

| Arm | Internal positives /680 | Conflict errors /40 | Opposing listed items /20 | All post-account /92 | Spoken positives /28 | Negative starts /24 | Whole spoken /8 |
|---|---|---|---|---|---|---|---|
| Normal | 365, 400 | 24, 24 | 6, 12 | 20, 12 | 20, 28 | 4, 4 | 2, 4 |
| Cut | 304, 322 | 12, 6 | 0, 0 | 20, 10 | 19, 24 | 2, 0 | 2, 4 |
| Feature | 261, 285 | 6, 6 | 0, 0 | 20, 10 | 16, 16 | 2, 0 | 2, 2 |
| Site | 352, 389 | 24, 24 | 6, 12 | 20, 12 | 21, 28 | 4, 4 | 2, 4 |
| Selective | 338, 364 | 24, 12 | 0, 0 | 20, 12 | 22, 24 | 4, 2 | 2, 4 |
| Amount | 340, 364 | 24, 12 | 0, 0 | 20, 12 | 21, 24 | 4, 2 | 2, 4 |

Selective restored 19 and 15 internal answers while losing 46 and 51. On the small spoken subset it restored two and spoiled none for start 1, restored none and spoiled four for start 2. On the four spoken conflicts it failed four and two, the same as Amount. It never increased the number of whole spoken histories. On the full internal panel, both Selective and Amount lost every paired listed-item success. Thus the apparent reduction in some unwanted attempts comes with lost access to context that really matters. Keep the reference rule. This pilot does not establish fluency, a safe companion, a general claim about delayed processing or a causal advantage over matching total strength.

The six forward and six reverse invocations totaled 3,649.940 elapsed seconds with largest observed process peak 725,258,240 bytes. No additional project charges. The pilot used the existing local checkpoints with no optimizer steps. The [public verifier](retime_tables.py) recomputes the screen separately, reconstructs the anonymous proof objects, and checks both digest columns against the three runner source files and every disclosed aggregate. It requires no weights. To compare new outputs collect just the last JSON object from each of the twelve live invocations into an array in a local file, in any order. Costs may differ. Digest agreement covers the records represented by hashes. Public verification of an aggregate is weaker than executing the private checkpoint.

```
python -I -B retime_tables.py
python -I -B retime_tables.py --compare CAPTURE
```

Published evidence includes [totals](metrics/retime_b_counts_001.csv), [gate checks](metrics/retime_b_checks_001.csv), [proofs](metrics/retime_b_proof_001.csv), [cost](metrics/retime_b_cost_001.csv) and [branch timings](metrics/retime_b_arms_001.csv). No raw turns, personal profiles, learned weights or device actions are included.

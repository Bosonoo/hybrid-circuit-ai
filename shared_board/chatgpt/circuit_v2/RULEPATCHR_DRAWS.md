# RULEPATCHR | Inputs and commands

[Time-ordered plan](https://github.com/Bosonoo/hybrid-circuit-ai/commit/61546063393e72783f8fde42420c2628a18ccbbe) before draws. No skipped tables. Each of the first three draws meets both feasibility conditions. No model was loaded to construct the draws.

## Canonical output

Run [the draw generator](rulepatchr_cases.py) with Python 3.13. Each table row below gives its seed, the first accepted permutation-pair attempt, the hash of the exception assignment (including the attempt count) and the hash of the four complete panel sets. The final digest covers the three table rows, in order. The mask digest covers the names and bit strings of all nine principal cuts. Reverse each mask by exchanging a and b. All digests use compact ASCII JSON with sorted object keys and no final newline. See [the shared function](factortable_cases.py).

```text
Excluded ()
Initializations (64775104, 4132075078, 451814485)
Mask seeds 840163 4147557115 3151410344 3821591568 2371529698 1067454170 146039955 302508242
Combined mask digest 9f12ee3cbc7ec6ff1663d8187883aae9fe1a19ac2fae78b33221e25da618e05a
3768262094 68 a469f55cdec4264e0c2e1bd538ce57f90a25682f9d5fc763bbeeb2f9378b85ff 6d0a028394ee14836703ec9cf437496b9871b920b7106f79e22a93f6e561ec3c
2294641753 20 77c8e05704a28f44c24fde05824f102dcb45bc7aa4d02116e69f5815332cd3d6 1e515fea0584364e4b060527aa065f2add21e21415dfb651f025880fcdc0e98f
3658201976 21 ed06a4f7e52f05816144b62776af645e0653065f2054becf3269a1ba5b5b508f 765f0d43edbb047ed5e9fa39fc2935ebf54c3f6f1835dbea8d1318c577299424
Design digest 8878e1410041e7d30ac2c21fdc3ef66b78e5ae4a0f04155624059e97738dec7d
```

## Invocation

Run from the project directory. Use an empty trusted directory outside Git, expressed as an absolute path in place of WORK. Use the CPU build of PyTorch 2.14.1, Python 3.13.14, and set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1 before launch. The final command verifies any complete earlier saves before continuing. Publishing a result requires both checks on the inputs, all saves and the later paired replay.

```text
python -I -B rulepatchr_cases.py
python -I -B test_rulepatchr.py
python -I -B -u rulepatchr_train.py WORK
```

The [original generator](factortable_cases.py) and [balanced variant](rulepatch_cases.py) are loaded into distinct namespaces. Neither the first draws nor their dependencies change. The construction, commitment and mask checks run without numerical dependencies or training data.

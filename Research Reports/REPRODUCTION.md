# Read, typeset and verify the reports

[Collection](README.md) · [Catalogue](CATALOG.csv) · [Evidence rebuilds](../shared_board/chatgpt/circuit_v2/PAPER_REBUILDS.md) · [Version audit](../shared_board/chatgpt/circuit_v2/PAPER_TRAIL.md)

## Choose the file you need

| Goal | Where to start |
| --- | --- |
| Read a report | Use its named PDF. There is no installation step. |
| Edit an article | Open its folder and compile `main.tex`. Edit the body in `article.tex`. |
| Check an old page citation | Open the report's **original reader PDF**. The historical reference audit uses those pages. |
| Examine an intervention | Download the [self-contained viewer](Original/Lead-paper/W-Explore.html). Open the downloaded HTML in a browser. |
| Reconstruct study materials | Run `restore.py --kit` from the full repository. Work in the resulting folder. |
| Check a research result | Follow that kit's README. File identity, recalculation, training from initial conditions and independent replication answer different questions. |

## Get a copy

A single article directory has all the sources required to typeset it. For the numerical material use the full research branch. The complete history is needed for the separate Git history audits. Run the commands below in a new location. If you already have an equivalent checkout, change to its **Research Reports** directory.

~~~sh
git -c core.autocrlf=false clone --branch codex/circuit-v2 --single-branch https://github.com/Bosonoo/hybrid-circuit-ai.git circuit-research
cd "circuit-research/Research Reports"
python -I -B -S verify.py
python -I -B -S restore.py --check
~~~

The scripts here use Python 3.10 or later and the standard library. Run the integrity checks before creating any additional files inside this directory. [MANIFEST.csv](MANIFEST.csv) lists every file under this directory except itself. The manifest verifies a clean copy against the checked-out snapshot. Compare the commit ID with a trusted copy to establish its origin.

`restore.py --check` examines the files for the December 2026 edition. It verifies 2,917 distinct inputs, including 4,337 uses of files inside archives. Identical material can occur in several packages. The checkout supplies the common sources. If a research file changed in a later revision, the script can read the recorded blob from a local Git clone. It never executes package code or loads a checkpoint.

## Edit and typeset

The released versions use TeX Gyre Pagella for text and mathematics and TeX Gyre Heros for headings. The common style ships in each project so the source remains portable. `main.tex` contains the title, date, research status, colour and revision link. Each full manuscript includes a numbered `sources.tex`, a BibTeX library, a CSL JSON library and vector figures. The source-choice supplement keeps its four references inline and provides both libraries. The editorial review and the numerical check use direct source links.

For a single project, use the standard XeLaTeX workflow in a copy of the folder. Tectonic runs the necessary passes automatically. A conventional TeX installation needs the corresponding OpenType fonts, fontspec, unicode-math, geometry, amsmath, graphicx, booktabs, xcolor, fancyhdr, caption, titlesec, needspace, placeins and hyperref. No shell escape or external bibliography command is required.

~~~sh
cd W-Recombining-states
tectonic --untrusted main.tex
~~~

This writes `main.pdf`, leaving the distributed PDF intact. With XeLaTeX, run `xelatex -no-shell-escape main.tex` twice and rerun if the log requests it. For the whole collection, return to **Research Reports**. The commands below each require a new output directory outside Git.

~~~sh
python -I -B -S build.py W W1 W2 --out ../../typeset-lead
python -I -B -S build.py --out ../../typeset-all
python -I -B -S build.py --sources --out ../../editable-projects
~~~

The last command writes a separate source ZIP for each report with `main.tex` at its root. Upload only the desired project if using an editor that imports LaTeX ZIPs. The GitHub links in a project's README assume the full repository layout. No external service is needed to compile locally.

The production build used Tectonic 0.17.0, the version 33 resource bundle, untrusted mode and `SOURCE_DATE_EPOCH=1798718400`. The first build may fetch TeX packages. Once cached, pass `--cached` to `build.py` to disable package downloads. The build script checks the final log for missing glyphs, overflowing boxes and unresolved citations. Different TeX distributions can change line breaks, link identifiers, metadata and PDF bytes. A different PDF checksum alone is insufficient to infer a scientific discrepancy.

## Restore and test a kit

Run these commands from **Research Reports**. Choose fresh destinations. The commands read verified inputs, never overwrite an existing directory and never install dependencies.

~~~sh
python -I -B -S restore.py --list
python -I -B -S restore.py --kit W --out ../../study-W
python -I -B -S restore.py --kit W1 --out ../../study-W1
python -I -B -S restore.py --kit W2 --out ../../study-W2
~~~

| Study | Material |
| --- | --- |
| W | Combined study, original inputs, viewer and verification scripts, including U, V, X, Y and Z |
| W1 | Retrospective comparison on the same assignments, including the four-question and subset tests |
| W2 | Numerical checks on the same fits with a second implementation |
| G or H | One shared GH experiment package |
| K or L | Both short texts in KL. Select B or A for their respective full experiments |
| I or M | Distinct original and revised records. Use M to assess the current argument |
| Other manuscript letter | The correspondingly labelled kit |

From the new **study-W** directory, the following checks use saved inputs. The viewer check additionally requires Node.js. Read the kit's README before running the longer numerical or training commands. Use the pinned software versions when exact replay matters.

~~~sh
python -I -B -S verify.py contents
python -I -B -S verify.py tables
python -I -B -S verify.py viewer
~~~

The [combined study guide](../shared_board/chatgpt/circuit_v2/PAPER_RECOMBINATION.md) describes independent table construction from Git. The [source-choice checks](../shared_board/chatgpt/circuit_v2/MATCHWEIGHT_RESULTS.md) and [numerical follow-up](../shared_board/chatgpt/circuit_v2/PAPER_NUMERICS_RESULTS.md) record their assumptions, denominators and failures. Original weight files, private sessions and model checkpoints are excluded. The archived studies differ in what can be repeated from public measurements alone.

## Recover the original author edition

The following optional command recreates the original 156-file distribution, including its 21 study ZIPs, 21 earlier TeX ZIPs, reading guides and checksums. The earlier combined TeX selector covers four manuscripts also available separately. The updated 24-project LaTeX edition is distributed directly in this Git directory.

~~~sh
python -I -B -S restore.py --bundle --out ../../original-release
~~~

The reference compressor was CPython 3.12.14 with zlib 1.3.2. The outer file is 204,348,911 bytes. The program verifies each original component and the outer SHA-256 before writing it. If a compressor produces different container bytes, the per-kit extraction remains usable because it verifies the uncompressed members separately.

~~~text
bd3b33b6fb397f6f89e2dc5c2da8750942c768024f7d859beb73522a89684c6b  Complete-Circuit-research.zip
~~~

[File list](Original/Inputs/files.csv) · [Ordered archive members](Original/Inputs/members.csv) · [Source locations and hashes](Original/Inputs/objects.csv)

The `.in` files preserve original template and kit bytes. Some require other members or relative links that exist only after reconstruction. The [reader index](Original/Start.html) is adapted for this checkout. The exact earlier index is restored by the bundle command.

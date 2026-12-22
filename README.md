# Triage

A hybrid MPI + OpenMP file sensitivity classifier. It sorts files into four sensitivity levels, `PUBLIC`, `INTERNAL`, `CONFIDENTIAL` and `SECRET`, and ranks them by which to recover first after a disaster. Files are shared out between processes with MPI, and between the threads of each process with OpenMP.

## Results

Measured with `python run_benchmark.py` on 100,000 synthetic files (80 MB). Apple silicon, 10 cores, Python 3.15, Open MPI 5.0.11. Median of 9 runs. Times cover sending the files, classifying them and collecting the scores.

| Mode       | Processes | Threads | Time     | Speedup | Efficiency |
| ---------- | --------: | ------: | -------: | ------: | ---------: |
| Sequential |         1 |       1 | 199.6 ms |   1.00× |       100% |
| MPI        |         2 |       1 | 102.5 ms |   1.95× |        97% |
| MPI        |         4 |       1 |  56.3 ms |   3.55× |        89% |
| MPI        |         8 |       1 |  33.7 ms |   5.93× |        74% |
| OpenMP     |         1 |       2 | 104.8 ms |   1.90× |        95% |
| OpenMP     |         1 |       4 |  53.6 ms |   3.73× |        93% |
| OpenMP     |         1 |       8 |  29.4 ms |   6.78× |        85% |
| Hybrid     |         2 |       2 |  57.7 ms |   3.46× |        87% |
| Hybrid     |         2 |       4 |  32.6 ms |   6.11× |        76% |
| Hybrid     |         4 |       2 |  38.5 ms |   5.18× |        65% |

On one machine OpenMP wins: its threads share memory, while MPI has to copy every file to another process. Hybrid is for several machines, where threads alone cannot reach. That case has not been measured here.

Other programs were running during the measurement, so expect a few percent of difference.

> Earlier versions of this README reported speedups that were calculated from a formula, not measured. Please don't cite them.

## How a file gets its level

Four stages score a file from 0 to 10:

| Stage    | Looks at                                                          | Weight |
| -------- | ----------------------------------------------------------------- | -----: |
| Rules    | passwords, card and ID numbers, contact details, explicit markers |      – |
| Content  | share of sensitive words, byte entropy                            |   0.40 |
| Metadata | folder, permissions, owner                                        |   0.35 |
| Entropy  | how random the bytes look, as encrypted files do                  |   0.25 |

```
S = max(S_rule, 0.40 · S_content + 0.35 · S_metadata + 0.25 · S_entropy)
```

`INTERNAL` starts at 3, `CONFIDENTIAL` at 6 and `SECRET` at 8.5. Rules differ in strength: an email address scores 3, a card number 7, a password 10.

On 5,000 synthetic files the level matches the one the generator intended for 74%. The generator and the rules have the same author, so this says little about real documents.

## Recovery order

```
P = 0.45 · sensitivity + 0.35 · criticality + 0.20 · recency
```

Criticality comes from the folder and file name. Recency halves about every 69 days.

## How the parallel part works

1. Process 0 packs the files into flat byte arrays and splits them into pieces of equal size in bytes.
2. `MPI_Scatterv` sends each process its piece.
3. Each process classifies its files in an OpenMP parallel loop, compiled to machine code by Numba. Plain Python threads would not help, because the interpreter runs one at a time.
4. `MPI_Gatherv` brings the scores back in file order.

Every mode runs this same code with different numbers of processes and threads, so the comparison is fair.

```
src/classification/   the four stages, in readable Python (the reference)
src/parallel/         kernel.py: compiled stages + OpenMP, hybrid.py: MPI, batch.py: packing
src/prioritization/   recovery order
src/utils/            data types, synthetic files
tests/                the compiled code against the reference
```

## Run it

Python 3.10 or newer, on Linux or macOS.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run_benchmark.py                    # measure every mode
python classify_files.py path/to/folder    # classify your own files
```

macOS has no OpenMP runtime of its own, so install one first:

```bash
brew install libomp
export DYLD_LIBRARY_PATH="$(brew --prefix libomp)/lib"
```

Tests: `pip install -r requirements-dev.txt && pytest`

`classify_files.py` reads text, HTML, CSV, email, PDF and DOCX files. The old `.doc` format is skipped.

## License

MIT

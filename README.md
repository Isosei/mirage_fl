# Panel-Scored Aggregation for Poisoning-Resilient Federated Intrusion Detection: A Multi-Dataset Evaluation

Code and run records for the article "Panel-Scored Aggregation for Poisoning-Resilient Federated Intrusion Detection: A Multi-Dataset Evaluation".

One server process and twenty client processes exchange model updates over TCP. Every client reads only its own shard, compromised clients compute their attacks from records they hold, and the server is never told how many clients are compromised. Ten aggregation rules are compared with a detector trained on the server panel alone and with a centrally pooled detector.

## Layout

- `panelfl/data.py` loads a corpus, draws the capped sample of a run and splits it into panel slots and client shards.
- `panelfl/model.py` holds the detector, the timing views, adversarial local training and scoring.
- `panelfl/rules.py` holds FedAvg, Krum, the trimmed mean, the geometric median, FLTrust, LFR, Zeno, FedVal, the score average and minimax aggregation.
- `panelfl/attacks.py` holds the ascent attack and the targeted relabelling attack.
- `panelfl/federation.py` holds the TCP server and client processes.
- `run_experiments.py` runs the grid and appends one JSON line per run to `results/runs.jsonl`.
- `analysis.py` and `make_paper_assets.py` rebuild every table and figure of the article from that file.
- `tests/` holds the unit tests.
- `data/` holds the processed corpora, eight columns per record.
- `prepare_data.py` rebuilds `data/*.csv` from the original downloads, whose SHA-256 digests are in `data/RAW_SHA256SUMS.txt`. The six NetFlow CSVs in Git use LF line endings. The original digests use CRLF for those files. To verify the checked-in copies, run `(cd data/raw && sha256sum -c SHA256SUMS.txt)`.
- `data_checks.py` reports duplicate feature vectors and duration artefacts of the corpora.
- `results/` holds the 1,710 run records, the CSV tables, the figures and the LaTeX tables.

## Reproducing the results

```
pip install -r requirements.txt
python -m pytest -q tests
python run_experiments.py            # about eight hours on two CPU cores and 8 GB of memory; finished runs are skipped
python analysis.py > results/summary.txt
python make_paper_assets.py
```

A single block or corpus can be selected, for example `python run_experiments.py --corpora UNSW-NB15 --blocks refs,main --seeds 2026`. Runs are deterministic: repeating a configuration returns the recorded figures (checked with Python 3.13, PyTorch 2.16, NumPy 2.5 and SciPy 1.18). The client processes are started with `fork`, so the federation runs on Linux and macOS.

## Data

- UNSW-NB15: Moustafa and Slay (2015), official training and test partitions, https://research.unsw.edu.au/projects/unsw-nb15-dataset
- NF-BoT-IoT and NF-ToN-IoT: twelve-field NetFlow versions released by the University of Queensland (Sarhan et al., 2021), https://staff.itee.uq.edu.au/marius/NIDS_datasets/ . The files here are subsets: three per-attack files of each corpus were concatenated, duplicate records dropped, at most 60,000 records kept by family quota, and the result divided three to one at random within family (`prepare_data.py`). Their class proportions differ from the full corpora and several attack classes are absent.

The files in `data/` keep the protocol number, bytes and packets in each direction, the duration, the binary label and the attack family. The corpora remain subject to the terms of their publishers; the MIT licence in this repository covers the code.

## Seeds

Seeds 2026 to 2035 are the reported runs. The records named `PanelOnlySharedScaler` are panel-only detectors standardised with the federation's constants; the article reports `PanelOnly`, which uses constants from the panel itself. Seeds 1001 to 1003 were used to fix the number of rounds and the fine-tuning schedule and do not enter any reported figure.

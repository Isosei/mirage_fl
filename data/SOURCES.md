# Dataset provenance and retained files

This study uses only retained traffic records. No generated records or synthetic balancing are used in training or testing.

## UNSW-NB15

Official dataset page: https://research.unsw.edu.au/projects/unsw-nb15-dataset

The official page states that the configured split contains 175,341 training records and 82,332 testing records. The retained mirror filenames are reversed relative to those official split sizes, so the loader uses the 175,341-row file as training data and the 82,332-row file as test data.

Retained files:
- `UNSW_NB15_testing-set.csv` -- 175,341 rows; treated as the official training split by size.
- `UNSW_NB15_training-set.csv` -- 82,332 rows; treated as the official testing split by size.

## NF-BoT-IoT and NF-ToN-IoT

University of Queensland NIDS collection: https://staff.itee.uq.edu.au/marius/NIDS_datasets/

The retained files contain the 12 basic NetFlow fields used by the UQ NetFlow V1 family (`IPV4_SRC_ADDR`, ports, protocol, L7 protocol, directional bytes and packets, TCP flags, duration, label, attack). They are therefore described as 12-field NetFlow records. They are **not** called V2 or V3 in this study.

Retained NF-BoT-IoT files:
- `NF-BoT-IoT-DoS.csv`
- `NF-BoT-IoT-DDoS.csv`
- `NF-BoT-IoT-Recon.csv`

Retained NF-ToN-IoT files:
- `NF-ToN-IoT-DoS.csv`
- `NF-ToN-IoT-Malware.csv`
- `NF-ToN-IoT-Scan.csv`

The UQ collection identifies the V1 family as 12-field NetFlow data and documents NF-BoT-IoT and NF-ToN-IoT as NetFlow versions of their parent traffic corpora.

## Mirai flow corpus

Retained files:
- `mirai_training-flow.csv`
- `mirai_test-flow.csv`

The files contain timestamped flow measurements plus `attack_flag`, `attack_step`, and `attack_name`. The malicious labels retained here are reconnaissance / port scanning, infection / bruteforce, and action / UDP flooding. The exact upstream page for this retained copy could not be independently resolved during the 15 August 2026 provenance check. For that reason the manuscript calls it a **retained Mirai flow corpus** rather than assigning it to an unverified published dataset name. The exact bytes are identified by `data/raw/SHA256SUMS.txt`.

## Hashes

`data/raw/SHA256SUMS.txt` contains SHA-256 values for every raw CSV used by the study. Run:

```bash
cd data/raw
sha256sum -c SHA256SUMS.txt
```

before an independent rerun.

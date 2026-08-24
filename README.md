# MIRAGE-FL research release

**Paper:** *MIRAGE-FL: Counterfactual Minimax Federated Intrusion Detection Under Packet-Timing Evasion and Adaptive Poisoning*

This directory contains the retained real traffic tables, preprocessing and federated-learning source, completed experiment outputs, statistical analyses, vector-PDF figures, LaTeX paper, bibliography, and a Jupyter run entry point used for the study.

## What was implemented

MIRAGE-FL combines two mechanisms:

1. **Packet-Timing Adversarial Training (PTAT).** Packet bytes, packet counts, directions, and protocol fields are unchanged. Packet timestamps are dilated, which analytically scales flow duration and inverse-scales packet/byte rates. The evaluation chooses the worst factor for each malicious flow from `{0.5, 0.7, 1.4, 2.0}`.
2. **Counterfactual Minimax Security Aggregation (CMSA).** Every received client update is clipped, applied counterfactually to the current global state, evaluated on labeled clean and timing-evasive security strata, and assigned a capped aggregation weight by a linear minimax program over the worst observed stratum.

The primary federation contains 20 clients. Four clients are compromised in the 20% setting. The attacker blends its normal local update with a parameter-space ascent direction that targets the server security loss. The headline comparison uses 10 matched seeds (2026-2035).

## Top-venue parent models and limitation used

The dated literature check is in `paper/novelty_audit.md`. The selected parents are:

- **SDEA, ICML 2024:** server prediction entropy on random public data for Byzantine-robust heterogeneous FL. MIRAGE-FL changes the server objective from confidence/sharpness to the labeled worst security consequence of each update.
- **DiffuPac, NeurIPS 2024:** practical packet-level adversarial generation for NIDS. It motivates executable network perturbations, but does not address poisoned federated aggregation.
- **FedRo analysis, ICML 2024:** shows that local steps and client subsampling affect Byzantine-robust FL. MIRAGE-FL adds inference-time evasion risk directly to the aggregation objective.

The search does not establish absolute or future novelty; it establishes a dated comparison against the indexed literature checked through 15 August 2026.

## Real data included

The learning experiments use only retained rows from:

- UNSW-NB15
- NF-BoT-IoT
- NF-ToN-IoT
- Mirai flow traffic

`data/raw/` contains every CSV used to reconstruct the processed tables. `data/raw/SHA256SUMS.txt` verifies the exact retained files. `data/SOURCES.md` records source and redistribution notes. No generated training or test samples are used. The small PCAP files under `packet_validation/` are **only a software-format test** for byte-preserving timestamp dilation; they are not counted as experimental traffic data.

## Completed experiment matrix

The retained results contain:

- 360 headline endpoints = 4 domains x 9 methods x 10 seeds
- 200 component-removal endpoints = 4 domains x 5 configurations x 10 seeds
- 240 compromise-fraction endpoints = 4 domains x 5 fractions x 4 methods x 3 seeds
- 100 leave-one-domain-out endpoints = 4 held-out domains x 5 methods x 5 seeds
- client weights, family-level results, and per-round trajectories for each corresponding run
- a three-repeat CPU timing study

No failed run is imputed into the summaries.

## Main measured result

At 20% compromised clients, the four-domain mean robust balanced accuracy is:

| Method | Mean robust BAcc |
|---|---:|
| MIRAGE-FL | 0.8251 |
| Geometric median | 0.8159 |
| Trimmed mean | 0.8157 |
| FLTrust | 0.8057 |
| Krum | 0.7976 |
| SDEA-inspired entropy comparator | 0.5847 |
| Fed-AT | 0.5212 |
| FedProx | 0.5209 |
| FedAvg | 0.5208 |

The result is not presented as universal dominance. Geometric median is marginally higher on two individual domains, FLTrust is stronger at the 40% compromise endpoint, and leave-one-domain-out transfer is mixed. The paper retains those boundary cases.

## Run instructions

Create an environment matching `requirements.txt`, ensure `pdflatex` and `biber` are available, then run:

```bash
./run_all.sh --analysis-only
```

This rebuilds statistics, all publication figures, tables, the paper, and the verification report from the retained completed runs without overwriting the expensive experiment matrix.

To re-execute the complete learning study:

```bash
./run_all.sh --full
```

The same actions are exposed in `MIRAGE_FL_run_all.ipynb`. The full path is CPU intensive because it contains 900 completed federated endpoints plus the timing study.

## Directory map

- `src/prepare_data.py` - deterministic conversion of retained source CSVs
- `src/mirage_fl.py` - model, timing transformation, adaptive poisoner, baselines, CMSA, PCAP timestamp utilities
- `src/run_batch.py` - domain-wise experiment execution
- `src/run_experiments.py` - single-process-matrix launcher definition
- `src/analyze_results.py` - statistics and PDF figures
- `src/make_paper_tables.py` - LaTeX tables generated from frozen result CSVs
- `src/validate_packet_timing.py` - PCAP timestamp-dilation format test
- `src/run_runtime.py` - CPU microbenchmark
- `results/raw/` - per-run retained measurements
- `results/tables/` - derived numerical summaries
- `results/figures/` - PDF-only publication figures
- `paper/mirage_fl.tex` - two-column manuscript
- `paper/references.bib` - bibliography
- `paper/novelty_audit.md` - dated parent-model and novelty boundary
- `PACKAGE_VERIFICATION.json` - generated consistency checks

## Interpretation boundary

The packet transformation is executable in the narrow sense that the timestamp rewriter changes PCAP record times without changing packet bytes. The supplied native learning corpora are flow CSVs, so the study does not claim that every evaluated flow row was regenerated from an original native PCAP after transformation. That remains a limitation and is stated in the paper.

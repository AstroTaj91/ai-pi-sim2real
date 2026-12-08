# AI PIs: Can 500 Simulated Agents Predict Real Engagement?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24968617.svg)](https://doi.org/10.5281/zenodo.24968617)

Taj Sarin, Tempus Innovation Corp.

This repository holds the paper, pre-registration, analysis code, simulation protocol and measurement tools for a study of **AI PIs (Artificial Intelligence Performance Indexes)**: a loop-engineering framework for measuring the performance of AI-written outreach.

The study asks two questions:

1. **Prediction.** Does a 500-agent simulation rank replies by engagement in the same order as real people on X, once account size and timing are accounted for?
2. **Fidelity.** Do simulated agents behave like real people on six measurable behaviours?

## Status

| Part | Status |
| --- | --- |
| Pre-registration | Frozen 2026-12-08 (`prereg/PREREGISTRATION.md`) |
| Analysis pipeline | Built and tested on synthetic data (`analysis/`) |
| Field data | Collection started 2026-12-08 |
| Simulation runs | 50-agent pilot set up (`simulation/aipi-pilot/`); full run after the pilot |
| Protocol preprint | v1.0, `paper/AI-PIs-protocol-v1.0.pdf` |
| Results | Pending (version 2) |

## Layout

```
paper/               paper source and figures
prereg/              pre-registration, frozen before any data or simulation
analysis/            pipeline, tests, synthetic validation (injection-recovery)
simulation/          Hook Lab run protocol, persona mix, pilot runner and engine adapter
skills/              ai-pi-loop and x-growth-playbook, reusable agent skills
tracker-template/    blank AI PI tracker (CSV headers for each sheet)
data/                aggregate results and post IDs only (after collection)
```

## Reproduce

```
pip install pandas numpy scipy matplotlib pytest
cd analysis
pytest tests/                                   # unit tests
python validate.py                              # injection-recovery on synthetic data
python run_analysis.py --data synthetic_run/data --out synthetic_run
python run_analysis.py --data ../data --out ../paper/results   # real data, once collected
```

All synthetic data and figures are labelled SYNTHETIC.

## Data and ethics

- Every reply in the field study was drafted with AI and approved by a human before posting, from one named, real account.
- Only aggregate counts, timings, sentiment labels, diversity statistics and post IDs are published. No third-party reply text or handles are stored or released.
- Simulated agents are AI personas. Their outputs are predictions to test, not human data.

## Licence

Code: MIT (see `LICENSE`). Text, figures and data: CC BY 4.0. Hook Lab is built on open-source simulation components, which keep their own licences; see `THIRD_PARTY.md`. Any modified component code is released under the same licence as the original.

## Cite

Sarin, T. (2026). *AI PIs: Can 500 Simulated Agents Predict Real Engagement? Pre-registered study protocol (v1.0)*. Zenodo. https://doi.org/10.5281/zenodo.24968618

All versions: https://doi.org/10.5281/zenodo.24968617. See also `CITATION.cff`.

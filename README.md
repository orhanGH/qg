# Quark–Gluon Jet Classification

This project compares machine-learning models for classifying quark and gluon jets using the `qg_jets` dataset from EnergyFlow. It preprocesses the data once, creates shared development/test and cross-validation splits, and then evaluates each selected model against those same splits.

## Models

- **Transformer models (PyTorch/Hugging Face):** BERT, RoBERTa, and Mamba
- **Energy Flow Networks (TensorFlow/Keras):** EFN, MEFN, OEFN, and AEFN

The jet inputs are sorted by transverse momentum and truncated to the configured maximum number of particles (50 by default). The default run requests all seven models.

## Running experiments

Run commands from the repository root. Install the dependencies for the backend(s) you plan to use first: EnergyFlow and NumPy are used to load and preprocess the data; transformer models additionally need the PyTorch/Hugging Face stack, while EFN-family models use TensorFlow/Keras. This repository does not currently include a dependency lockfile or environment manifest.

```bash
python main.py --models bert efn
```

Useful options:

```bash
python main.py --help
python main.py --models roberta mamba --fold 1
python main.py --models efn --num-data 5000 --max-particles 40 --epochs 10
python main.py --models bert --optimized-config path/to/config.json
```

`--fold` is 1-based. Without it, every configured fold is run. `--optimized-config` accepts a JSON object keyed by model name; shared command-line experiment settings take precedence for the common data and training parameters.

## Outputs

- Shared split indices are written under `splits/` so runs can use the same development set, final test set, and folds.
- Model runners write per-run configuration and fold summaries, plus latest-run and cumulative CSV summaries, under each model's configured results directory.

## Project layout

- `main.py` — dataset loading, preprocessing, split creation, and model dispatch
- `models/hf/` — BERT, RoBERTa, and Mamba model definitions
- `models/efn/` — EFN-family model definitions
- `runners/` — backend-specific training and result-writing code
- `utils.py` — shared preprocessing and cross-validation split helpers

## About me

Hi, I'm **Orhan Ugur** ([@orhanGH](https://github.com/orhanGH)). This repository is part of my work in machine learning, physics, data processing, and software development.

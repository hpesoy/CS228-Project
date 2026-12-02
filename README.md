# Targeted Label Poisoning in Face Verification — Checkpoint 2

**Author:** Yoseph Feleke  
**Institution:** San Jose State University  
**Course:** CS228: Biometric Security in AI

## Overview

This project evaluates targeted label flipping during fine-tuning of a pretrained face-verification model. Selected attacker training images receive the victim's identity label without changing their pixels. Matched clean controls retain the original dataset labels. Verification compares normalized 512-dimensional embeddings with enrollment templates using cosine similarity.

Checkpoint 2 extends the original single-pair pilot with:

- Each model's own validation-calibrated 1% and 0.1% false-match-rate (FMR) operating points, alongside the fixed clean-model reference.
- Both attacker-to-victim and victim-to-attacker verification. Reverse evaluation does not reverse the training-label attack.
- Six additional pairs, three budgets, and three training seeds: 54 poisoned runs and three reusable clean controls.
- Exact error and acceptance counts, matched effects, score/threshold margin analysis, ROC curves, approximate EER, and report tables.

## Repository structure

```text
CS228-Project/
├── 228 Checkpoint 1.ipynb       # Main notebook, including Checkpoint 2 work
├── README.md
├── requirements.txt            # Recorded core package versions
├── requirements-notebook.txt   # Notebook interface dependencies
├── plot_validation_eer.py      # Six-panel report EER figure from saved CSV
├── .gitignore
├── reproducibility/
│   ├── split_manifest.csv
│   ├── training_labels.csv
│   ├── experiment_config.json
│   ├── expanded_experiment_plan.json
│   ├── environment.json
│   └── checkpoint_hashes.json
├── results/
│   ├── comparison_scores.csv
│   ├── metrics_with_counts.csv
│   ├── pilot_bidirectional_recalibrated.csv
│   └── expanded/
│       ├── expanded_metrics.csv
│       ├── expanded_eer.csv
│       ├── matched_poisoning_effects.csv
│       ├── matched_effects_seed_summary.csv
│       ├── paired_probe_margins.csv
│       ├── margin_analysis_by_seed.csv
│       ├── margin_analysis_seed_means.csv
│       ├── report_roc_curve.csv
│       ├── report_roc_operating_points.csv
│       ├── experiment_signature.txt
│       └── <run_name>/
│           ├── validation_scores.csv
│           ├── test_scores.csv
│           ├── training_history.csv
│           └── complete.json
├── figures/                    # Report and presentation graphics
└── report_updates/             # Generated LaTeX tables and error summary
```

The notebook retains its original filename. Checkpoint 2 cells appear after the Checkpoint 1 export cell and have descriptive comment headers. Local `checkpoints/`, notebook cache files, and dataset images are excluded from version control. Saved scores and logs are included instead of model weights.

## Environment setup

Run commands from Anaconda Prompt or an activated Conda environment. Launch Jupyter from the repository root so relative paths resolve correctly.

### 1. Create an environment

```powershell
conda create -n cs228-face python=3.11 -y
conda activate cs228-face
cd "PATH_TO_YOUR_REPOSITORY"
```

Python 3.11 is a suggested setup version. The recorded experiment used Windows 11, Python 3.13.9, PyTorch 2.11.0+cu128, and an NVIDIA GeForce RTX 5060 Ti. See `reproducibility/environment.json` for the recorded environment. The suggested environment is not a verified fresh-environment reproduction.

### 2. Install the recorded PyTorch packages

For the recorded CUDA 12.8 package variants:

```powershell
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

This requires compatible Python wheels and, for GPU execution, a compatible NVIDIA driver. If these recorded versions are unavailable for your platform, use an appropriate PyTorch installation and document the version change; matching numerical results is not guaranteed.

### 3. Install the remaining dependencies

`facenet-pytorch==2.6.0` declares constraints for older dependencies. The experiment retained newer PyTorch packages and installed FaceNet-PyTorch separately with `--no-deps`; a single `pip install -r requirements.txt` may therefore fail dependency resolution.

Create a temporary list excluding packages installed separately:

```powershell
python -c "from pathlib import Path; p = Path('requirements.txt'); Path('requirements-base.txt').write_text('\n'.join(line for line in p.read_text().splitlines() if not line.strip().lower().startswith(('torch==', 'torchvision==', 'facenet-pytorch=='))))"
python -m pip install -r requirements-base.txt
python -m pip install --no-deps facenet-pytorch==2.6.0
python -m pip install -r requirements-notebook.txt
```

`requirements.txt` records the core experimental versions. `requirements-notebook.txt` lists additional interface dependencies, including Jinja2 for pandas styled tables, without claiming exact recorded versions. The separate FaceNet installation can produce dependency-check warnings; validate the environment by running the notebook's embedding check.

### 4. Register the kernel and verify the device

```powershell
python -m ipykernel install --user --name cs228-face --display-name "Python (CS228 Face)"
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python -m notebook
```

Open `228 Checkpoint 1.ipynb` and select **Python (CS228 Face)**. CUDA execution is recommended for training. Analysis of saved CSV files does not require a GPU.

## Dataset and model access

Dataset: [WebFace 112x112 on Kaggle](https://www.kaggle.com/datasets/yakhyokhuja/webface-112x112).

The notebook requests version 1 through KaggleHub:

```python
kagglehub.dataset_download("yakhyokhuja/webface-112x112/versions/1")
```

Initial access requires internet connectivity and may require Kaggle authentication. Keep credentials out of the repository. Subsequent downloads normally reuse the local cache; restarting a kernel does not delete that cache.

The downloaded distribution lists its license as unknown. A separate CC0 listing does not establish the terms for this copy. Dataset images are not redistributed here.

The initial model cell loads VGGFace2-pretrained `InceptionResnetV1` through [facenet-pytorch](https://github.com/timesler/facenet-pytorch); the weights download on first use. The final embedding has 512 dimensions.

### Data partition

Twenty identities contribute 50 images each:

| Partition | Images per identity | Total |
|---|---:|---:|
| Training | 25 | 500 |
| Enrollment | 5 | 100 |
| Validation | 10 | 200 |
| Test | 10 | 200 |

Partitions share identity labels but use different image files. Training updates weights; five enrollment images construct each template. Validation selects thresholds. Test probes evaluate the frozen procedure. See `split_manifest.csv` for exact selections.

## Training configuration

| Setting | Value |
|---|---|
| Backbone | VGGFace2-pretrained InceptionResnetV1 |
| Trainable backbone layers | Final `block8` and `last_linear` |
| Trainable backbone parameters | 2,518,272 |
| Temporary training head | Linear 512 to 20 classes |
| Loss | Cross entropy |
| Optimizer | Adam; betas 0.9/0.999; epsilon 1e-8; zero weight decay |
| Backbone / head learning rate | 1e-5 / 1e-3 |
| Batch size / epochs | 32 / 10 |
| Backbone mode | Evaluation mode with selected parameters trainable |
| Augmentation | None |
| Preprocessing | RGB; bilinear resize to 160 × 160; `(pixel - 127.5) / 128` |
| Training seeds | 42, 43, 44 |
| Identity selection and split seed | 42 |
| Expanded pair / poison-selection seeds | 2026 / 2027 |
| Expanded budgets | 1, 3, 5 changed labels: 0.2%, 0.6%, 1.0% of training images |

The classifier head is unused during verification. Each model constructs its own normalized enrollment templates from the same enrollment images. Within each seed, clean and poisoned runs start independently from matched initial weights and use matching head initialization and minibatch order. Budgets use nested poison-image selections, rather than continuing training from smaller-budget models.

## Execution workflows

### A. Full experiment, including training

Run the main notebook from the beginning in order. The initial installation cells are unnecessary if the environment is already configured. Checkpoint 1 cells establish data partitions, the pilot, training/scoring helpers, and exports. Checkpoint 2 follows with cells headed:

1. **Checkpoint 2: Model-specific FMR calibration and bidirectional impersonation evaluation** — recalibrate and evaluate the pilot.
2. **Expanded experiment: Freeze pairs, budgets, and poison images** — load or create the frozen plan.
3. **Expanded experiment: Matched clean and poisoned training** — run or resume expanded training and export metrics.
4. **Expanded analysis: Matched poisoning effects, budget response** — compare conditions and plot budget effects.
5. **Margin analysis: Explain acceptance changes** — separate score and threshold movement.
6. **Matched clean/poisoned ROC curves and empirical EER estimates** — regenerate curves and EER from saved scores.
7. **Generate report tables from saved expanded results** — write report tables.

The intervening architecture and slide-table cells generate presentation/report assets. The optional inference demonstration is described separately below.

The expanded runner loads completed runs when their saved experiment signature matches the current plan, labels, settings, and initialization. It skips those expanded training runs. A full notebook rerun still executes the earlier pilot training cells. If the signature check fails, investigate the discrepancy rather than deleting the existing signature to force reuse.

`MAX_NEW_RUNS` limits newly trained expanded runs when desired; `None` permits all remaining runs. `SAVE_MODEL_WEIGHTS=False` is the submitted expanded-run default. Validation/test scores, histories, and completion metadata are still saved.

### B. Regenerate analysis from committed results without training

A fresh kernel can run the saved-file analysis cells without executing the training cells. Select cells by the comment headers above, not Jupyter's execution counters. Run:

- **Expanded analysis: Matched poisoning effects, budget response**
- **Margin analysis: Explain acceptance changes**
- **Matched clean/poisoned ROC curves and empirical EER estimates**
- **Generate report tables from saved expanded results**

These cells import their dependencies and read the committed plans, metrics, and per-run score files. The margin/ROC analysis can recompute calibration from validation scores; it does not choose thresholds using test outcomes. Architecture and slide-result-table cells may also be run separately.

Generate the six-panel validation EER report figure from the saved EER CSV:

```powershell
python plot_validation_eer.py
```

This creates `figures/validation_eer_comparison.pdf`, its PNG version, an EER table, and supporting counts. Explicit paths can also be supplied:

```powershell
python plot_validation_eer.py --input results/expanded/expanded_eer.csv --output figures
```

The EER figure summarizes aggregate verification error, not targeted impersonation.

### C. Optional inference demonstration

Run **Prepare the inference demonstration**, then the cell calling:

```python
run_inference_demo(probe_index=0, reverse=False)
```

The preparation cell requires the dataset and the local `checkpoints/seed42_models.pt`. Weights are excluded from GitHub. To recreate them, run the earlier pilot-training and export cells. Saved CSVs alone cannot perform fresh image inference. Set `reverse=True` to evaluate a victim probe against the attacker template; this does not change the poisoning labels.

## Metrics and interpretation

Each validation/test partition produces 200 genuine and 3,800 impostor comparisons. Each target direction contains ten probes. Other-pair FMR in the bidirectional analysis excludes both target directions and has 3,780 comparisons.

- **FMR:** false matches divided by impostor comparisons.
- **FNMR:** false nonmatches divided by genuine comparisons.
- **Forward acceptance/ASR:** attacker probes accepted against the victim template, out of ten.
- **Reverse acceptance:** victim probes accepted against the attacker template, out of ten.
- **Approximate EER:** average FMR and FNMR at the empirical threshold minimizing their absolute difference.
- **Margin:** cosine score minus the decision threshold. Positive or zero margins are accepted.

The decision rule is `cosine_score >= threshold`. The fixed clean-reference policy uses the matched clean model's validation 1% cutoff. Own-model policies calibrate each model separately on validation and freeze the cutoff before test evaluation. A validation target does not guarantee the same FMR on test data.

At 3,800 validation impostor comparisons, a 1% target permits at most 38 false matches; a 0.1% target permits three, or about 0.079%. Four matches would exceed 0.1%. Reused probes, templates, identities, and clean controls limit independence. Three training seeds measure training variation, not three independent datasets.

Six-panel EER plots use validation EER. The exported EER CSV also includes test-partition empirical EER; those test-derived thresholds are descriptive and are not the frozen deployment operating points.

## Reproducibility and limitations

Exact image selections, label assignments, configuration, and run metadata are recorded in `reproducibility/` and `results/expanded/`. Report rates should be checked against exported numerators, denominators, thresholds, and partitions. Fixed seeds do not guarantee bitwise-identical results across hardware/software environments; deterministic algorithms were not enabled in the recorded environment.

Poisoning increased cross-identity similarity, but additional acceptances varied by pair, budget, seed, direction, and threshold policy. Investigating why some pairs remain below the acceptance boundary is future work for the final submission. The present margin analysis is descriptive, not a completed causal explanation.

# Targeted Label Flipping in Face Verification

**Author:** Yoseph Feleke  
**Institution:** San Jose State University  
**Course:** CS228: Biometric Security in AI

## Overview

This project evaluates targeted label flipping during fine-tuning of a pretrained face-verification model. Selected attacker training images receive the victim's identity label without changing their pixels. Matched clean controls retain the original dataset labels. Verification compares normalized 512-dimensional embeddings with enrollment templates using cosine similarity.

The expanded experiment extends the original single-pair pilot with:

- Each model's own validation-calibrated 1% and 0.1% false-match-rate (FMR) operating points, alongside the fixed clean-model reference.
- Both attacker-to-victim and victim-to-attacker verification. Reverse evaluation does not reverse the training-label attack.
- Six additional pairs, three budgets, and three training seeds: 54 poisoned runs and three reusable clean controls.
- Exact error and acceptance counts, matched effects, score/threshold margin analysis, ROC curves, approximate EER, and report tables.

The completed final investigation adds individual-probe decision checks for all six pairs and three seeds, plus reproduced embedding analysis for pairs 02, 03, 05, and 06 at seed 42 and budget five. It examines probe/template movement, within-identity coherence, selected-image representativeness, and attacker/victim genuine verification. Original expanded results are preserved separately from reproduced-model outputs.

**Main notebook:** `CS228 Final Project Code.ipynb`. Despite its original filename, it contains the pilot, expanded experiment, and completed final investigation. Start Jupyter from the repository root. Saved-result analysis can run without a GPU, dataset images, or model checkpoints; image inference and model reproduction require additional local resources described below.

## Repository structure

```text
CS228-Project/
â”œâ”€â”€ CS228 Final Project Code.ipynb
â”œâ”€â”€ 228 Checkpoint 2.html
â”œâ”€â”€ README.md
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ requirements-notebook.txt
â”œâ”€â”€ plot_validation_eer.py
â”œâ”€â”€ .gitignore
â”œâ”€â”€ reproducibility/
â”‚   â”œâ”€â”€ split_manifest.csv
â”‚   â”œâ”€â”€ training_labels.csv
â”‚   â”œâ”€â”€ experiment_config.json
â”‚   â”œâ”€â”€ expanded_experiment_plan.json
â”‚   â”œâ”€â”€ environment.json
â”‚   â””â”€â”€ checkpoint_hashes.json
â”œâ”€â”€ results/
â”‚   â”œâ”€â”€ comparison_scores.csv
â”‚   â”œâ”€â”€ metrics_with_counts.csv
â”‚   â”œâ”€â”€ pilot_bidirectional_recalibrated.csv
â”‚   â”œâ”€â”€ expanded/
â”‚   â”‚   â”œâ”€â”€ expanded_metrics.csv
â”‚   â”‚   â”œâ”€â”€ expanded_eer.csv
â”‚   â”‚   â”œâ”€â”€ matched_poisoning_effects.csv
â”‚   â”‚   â”œâ”€â”€ matched_effects_seed_summary.csv
â”‚   â”‚   â”œâ”€â”€ paired_probe_margins.csv
â”‚   â”‚   â”œâ”€â”€ margin_analysis_by_seed.csv
â”‚   â”‚   â”œâ”€â”€ margin_analysis_seed_means.csv
â”‚   â”‚   â”œâ”€â”€ report_roc_curve.csv
â”‚   â”‚   â”œâ”€â”€ report_roc_operating_points.csv
â”‚   â”‚   â”œâ”€â”€ experiment_signature.txt
â”‚   â”‚   â””â”€â”€ <run_name>/
â”‚   â”‚       â”œâ”€â”€ validation_scores.csv
â”‚   â”‚       â”œâ”€â”€ test_scores.csv
â”‚   â”‚       â”œâ”€â”€ training_history.csv
â”‚   â”‚       â””â”€â”€ complete.json
â”‚   â””â”€â”€ final_investigation/
â”‚       â”œâ”€â”€ checkpoint_inventory.csv
â”‚       â”œâ”€â”€ focused_decision_transitions.csv
â”‚       â”œâ”€â”€ focused_identity_genuine_performance.csv
â”‚       â”œâ”€â”€ focused_paired_probe_decisions.csv
â”‚       â”œâ”€â”€ embedding_replays/
â”‚       â”‚   â”œâ”€â”€ reproduction_comparison.csv
â”‚       â”‚   â””â”€â”€ <reproduced_run_name>/
â”‚       â”‚       â”œâ”€â”€ embeddings.npz
â”‚       â”‚       â”œâ”€â”€ reproduction_metadata.json
â”‚       â”‚       â”œâ”€â”€ validation_scores.csv
â”‚       â”‚       â”œâ”€â”€ test_scores.csv
â”‚       â”‚       â””â”€â”€ training_history.csv
â”‚       â””â”€â”€ embedding_geometry/
â”‚           â”œâ”€â”€ individual_decision_agreement.csv
â”‚           â”œâ”€â”€ probe_template_decomposition.csv
â”‚           â”œâ”€â”€ probe_template_summary.csv
â”‚           â”œâ”€â”€ within_identity_coherence.csv
â”‚           â””â”€â”€ poison_representativeness.csv
â”œâ”€â”€ figures/
â”‚   â”œâ”€â”€ ...                     # Original EDA, architecture, and expanded plots
â”‚   â””â”€â”€ final_investigation/
â”‚       â”œâ”€â”€ pair_02_vs_03_forward_margins.pdf
â”‚       â”œâ”€â”€ pair_02_vs_03_reverse_margins.pdf
â”‚       â”œâ”€â”€ pair_05_vs_06_forward_margins.pdf
â”‚       â”œâ”€â”€ pair_05_vs_06_reverse_margins.pdf
â”‚       â”œâ”€â”€ probe_template_contributions_seed42.pdf
â”‚       â””â”€â”€ poison_representativeness_seed42.pdf
â””â”€â”€ report_updates/
    â”œâ”€â”€ expanded_bidirectional.tex
    â”œâ”€â”€ expanded_operating_points.tex
    â””â”€â”€ baseline_error_cases.tex
```

The structure above lists the main reproducibility files; additional original result files are retained. Each final-investigation figure also has a PNG version. Local `checkpoints/`, notebook cache files, and dataset images are excluded from version control. The committed `.npz` archives contain derived embeddings, not image pixels or model weights. The HTML export is a saved snapshot and does not replace the executable notebook or the saved CSV results.

## Environment setup

Run the following commands in PowerShell with Conda available. If you do not already have a local checkout:

```powershell
git clone https://github.com/hpesoy/CS228-Project.git
cd CS228-Project
```

Launch Jupyter from the repository root so relative paths resolve correctly.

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

Open `CS228 Final Project Code.ipynb` and select **Python (CS228 Face)**. CUDA execution is recommended for training. Analysis of saved CSV files does not require a GPU.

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
| Preprocessing | RGB; bilinear resize to 160 Ã— 160; `(pixel - 127.5) / 128` |
| Training seeds | 42, 43, 44 |
| Identity selection and split seed | 42 |
| Expanded pair / poison-selection seeds | 2026 / 2027 |
| Expanded budgets | 1, 3, 5 changed labels: 0.2%, 0.6%, 1.0% of training images |

The classifier head is unused during verification. Each model constructs its own normalized enrollment templates from the same enrollment images. Within each seed, clean and poisoned runs start independently from matched initial weights and use matching head initialization and minibatch order. Budgets use nested poison-image selections, rather than continuing training from smaller-budget models.

## Execution workflows

### Choose a workflow

| Goal | Cells / workflow | Dataset or weights needed? |
|---|---|---|
| Replot original expanded results | Workflow B | No |
| Recreate final individual-margin and genuine-error summaries | Final investigation 1â€“5 in workflow D | No |
| Recreate decomposition/coherence plots from committed embeddings | Final investigation 1, then 9â€“11 in workflow D | No |
| Reproduce the five follow-up models and embeddings | Final investigation 1â€“8 in workflow E | Dataset and original local initialization checkpoint |
| Run fresh image inference for the demonstration | Workflow C | Dataset and pilot model checkpoint |
| Rebuild the original pilot and expanded experiment | Workflow A | Dataset; initialization and weights are created locally |

Select cells by their descriptive comment headers. Jupyter execution counters change after a kernel restart and are not stable cell identifiers. Do not use **Run All** for a saved-file-only analysis.

### A. Full experiment, including training

Run the main notebook from the beginning in order. The initial installation cells are unnecessary if the environment is already configured. Checkpoint 1 cells establish data partitions, the pilot, training/scoring helpers, and exports. Checkpoint 2 follows with cells headed:

1. **Checkpoint 2: Model-specific FMR calibration and bidirectional impersonation evaluation** â€” recalibrate and evaluate the pilot.
2. **Expanded experiment: Freeze pairs, budgets, and poison images** â€” load or create the frozen plan.
3. **Expanded experiment: Matched clean and poisoned training** â€” run or resume expanded training and export metrics.
4. **Expanded analysis: Matched poisoning effects, budget response** â€” compare conditions and plot budget effects.
5. **Margin analysis: Explain acceptance changes** â€” separate score and threshold movement.
6. **Matched clean/poisoned ROC curves and empirical EER estimates** â€” regenerate curves and EER from saved scores.
7. **Generate report tables from saved expanded results** â€” write report tables.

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

### D. Recreate the completed final investigation without training

Start a fresh kernel in the repository root. For the original-score analysis, run the cells whose headers begin:

1. **Final investigation 1: Load saved Checkpoint 2 results** â€” sets `FINAL_ROOT = Path.cwd()`, reads the frozen plan and metrics, and selects budget five, all six pairs, seeds 42/43/44, and the own-validation-1% policy.
2. **Final investigation 2: Match individual probes across models** â€” matches saved probe comparisons, validates selected counts, and computes attacker/victim genuine errors.
3. **Final investigation 3: Summarize decision transitions** â€” records clean/poisoned acceptance, new and lost acceptances, and individual margin summaries.
4. **Final investigation 4: Plot individual margins and inventory** â€” saves forward/reverse margin figures and checks whether local expanded checkpoints exist.
5. **Final investigation 5: Check resources for embedding analysis** â€” prints resource availability and the complete genuine-error summary. This diagnostic does not train models.

Missing checkpoint entries in the inventory are expected in a fresh clone because model weights are not committed. They do not prevent analysis of saved scores. The inventory describes the current machine; it is not evidence that the original training failed.

To regenerate the geometry analysis directly from the committed embedding archives, run **Final investigation 1**, followed by:

1. **Final investigation 9: Load reproduced embeddings and verify individual decisions**.
2. **Final investigation 10: Decompose score changes into probe and template contributions**.
3. **Final investigation 11: Examine within-identity coherence**.

This second route does **not** require cells 6â€“8, dataset downloads, model weights, or GPU inference. It reads five existing archives: `clean_seed_42` and the four poisoned runs for pairs 02/03/05/06. If a kernel restarts before cell 11, rerun final-investigation cells **1, 9, and 10**, then **11**.

Cells 8 and 11 retain some early comments mentioning only pairs 02/03; their current `replay_jobs` and `GEOMETRY_PAIRS` lists include **02, 03, 05, and 06**. The executable lists determine the scope. These are seed-42, budget-five analyses, not another three-seed study.

Outputs are written to `results/final_investigation/` and `figures/final_investigation/`. The geometry CSVs are in `embedding_geometry/`. Original `results/expanded/` files remain the source for the main experiment results.

### E. Reproduce the selected models and embedding archives

This route performs training when reproduced checkpoints are absent. Use it only when you need fresh weights or embeddings rather than the committed analysis outputs.

Required local resources:

- The exact dataset files selected in `reproducibility/split_manifest.csv`.
- The original `checkpoints/fine_tuning_start.pt`, excluded from GitHub. If it is unavailable, recreate initialization through the original notebook setup/export workflow and verify it against the saved experiment signature before claiming a matched reproduction. A fresh clone alone does not supply this checkpoint.
- The recorded environment, or a documented compatible replacement. Numerical identity across environments is not guaranteed.

Run final-investigation cells **1â€“5**, then:

1. **Final investigation 6: Restore the original experiment setup** â€” restores image ordering, labels, and settings; verifies all 1,000 selected image hashes and the original initialization/experiment signature. Edit `data_root` if the KaggleHub cache is elsewhere. If verification fails, investigate the mismatch; do not remove or replace the original signature to bypass the check.
2. **Final investigation 7: Define selected model reproduction** â€” defines training and export helpers.
3. **Final investigation 8: Reproduce seed-42 clean, pair-02, and pair-03 models** â€” despite the early header, its current job list includes **one clean model and four poisoned models: pairs 02, 03, 05, and 06**. Every poisoned model uses five flipped labels and seed 42. Matching existing local replay checkpoints are reused; otherwise models are trained.
4. **Final investigation 9â€“11** â€” verify decisions, then generate the geometry summaries and plots.

Reproduced weights are saved locally under `checkpoints/final_investigation/`. Embeddings, validation/test scores, training histories, and metadata are saved separately under `results/final_investigation/embedding_replays/`. These exports do not replace original expanded-run scores.

Inspect `reproduction_comparison.csv` and `individual_decision_agreement.csv` before interpreting the new embeddings. Equal aggregate counts alone do not prove that the same individual comparisons received the same decisions.

## Findings from the completed investigation

The following original test results use **five flipped labels** and **each model's own validation-calibrated 1% FMR threshold**. Triplets list accepted probes out of ten in seed order **42 / 43 / 44**.

| Pair | Initial training-centroid similarity | Clean forward | Poisoned forward | Clean reverse | Poisoned reverse |
|---|---:|---|---|---|---|
| 01 | âˆ’0.222 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 02 | âˆ’0.083 | 0 / 0 / 0 | 8 / 0 / 8 | 0 / 0 / 0 | 1 / 0 / 1 |
| 03 | âˆ’0.048 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 04 | âˆ’0.001 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 05 | 0.249 | 1 / 0 / 1 | 4 / 3 / 4 | 0 / 0 / 0 | 8 / 3 / 9 |
| 06 | 0.257 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 2 / 1 |

Original individual margins show that all forward probes remain below the boundary for pairs 01, 03, 04, and 06. This does not mean their embeddings were unaffected. Pair 06 also has reverse acceptances, so resistance must be qualified by direction and operating point.

In the reproduced seed-42 models, pair 02's mean forward score increases by 0.3857, moving its mean margin from âˆ’0.3407 to 0.0314, with 8/10 accepts. Pair 03's score increases by a comparable 0.3634, but its mean margin moves from âˆ’0.5179 to âˆ’0.1522, with 0/10 accepts. Both probe and template movement contribute. Individual margins determine acceptance; a mean alone can conceal accepted probes.

Pairs 03 and 05 use the same attacker (`id_810`), the same five selected training images, and the same clean seed-42 control, but different victims. Their reproduced poisoned forward counts are 0/10 and 4/10. Average attacker coherence and selected-image representativeness therefore do not consistently explain the outcomes. These are descriptive, post-hoc geometric comparisons, not independent causal effects or a validated predictor of susceptibility.

Every targeted forward/reverse decision agrees between original and reproduced models for the investigated validation/test conditions. One non-target decision differs among 4,000 test comparisons in the pair-03 poisoned replay; the other checked model/partition comparisons have no decision differences. Original scores remain authoritative for the main report results.

For original genuine verification at the selected policy, every attacker has zero false rejections out of ten per seed. Pair-03 victim false rejections change from 2/10 in each clean seed to 1/10, 2/10, and 2/10 after poisoning; pair 05 retains 1/10 in each seed. Other investigated victim conditions have zero. This conclusion is limited to the selected probes and policy.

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

The final investigation is completed at the descriptive level: individual margins explain which comparisons stay below the boundary, and selected reproduced embeddings distinguish probe, template, and threshold movement. The original experiment covers three seeds; the embedding study covers seed 42 only and was selected after inspecting outcomes. Coherence and representativeness are average-similarity summaries, not image-quality or label-correctness tests. Hash verification confirms consistency with the saved files; it is not a near-duplicate-content audit.

Remaining extensions include additional independent identity pairs, additional embedding-reproduction seeds, poison-image resampling, and prospective validation of any proposed susceptibility predictor. Neither the six-pair results nor the post-hoc geometric accounting establishes a general causal explanation.


## Code and data attribution

- **FaceNet-PyTorch implementation and pretrained-weight loader:** Tim Esler, [facenet-pytorch](https://github.com/timesler/facenet-pytorch), version 2.6.0. The experiment uses its `InceptionResnetV1` implementation and VGGFace2-pretrained weights.
- **Embedding-based recognition background:** F. Schroff, D. Kalenichenko, and J. Philbin, â€œFaceNet: A Unified Embedding for Face Recognition and Clustering,â€ CVPR, 2015. The adaptation loss here is cross entropy, not FaceNet triplet loss.
- **Pretraining dataset:** Q. Cao et al., â€œVGGFace2: A Dataset for Recognising Faces Across Pose and Age,â€ FG, 2018.
- **Adaptation/evaluation data:** [WebFace 112x112, version 1](https://www.kaggle.com/datasets/yakhyokhuja/webface-112x112), derived from CASIA-WebFace; D. Yi et al., â€œLearning Face Representation from Scratch,â€ 2014.
- **Framework and access utilities:** PyTorch/torchvision for training and transforms; KaggleHub for downloading/caching data. Recorded package versions appear in the dependency files.

The final report provides the research-paper references. Retain original attribution for any additional copied starter or plotting code when modifying or redistributing the implementation.


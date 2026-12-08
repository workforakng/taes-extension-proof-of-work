# Proof of work — IEEE T-AES extension of the SPACE 2026 paper

Every number in the manuscript can be checked here, without training anything.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/workforakng/taes-extension-proof-of-work/blob/main/proof_of_work_space_extension_taes.ipynb)

**Paper:** *Progressive Knowledge Distillation Across Radar and Optical Imagery* (IEEE T-AES, special section on extended papers from IEEE SPACE 2026).
**Conference record:** [10.1109/SPACE70111.2026.11741608](https://doi.org/10.1109/SPACE70111.2026.11741608)

## Run it

Open `proof_of_work_space_extension_taes.ipynb` in Colab, or locally:

```bash
pip install torch torchvision onnxruntime numpy matplotlib
jupyter notebook proof_of_work_space_extension_taes.ipynb
```

The notebook detects the device itself. A GPU runtime is faster, but a plain CPU runtime works:
every number below is still produced, the inference cells just take minutes instead of seconds.

It downloads the release assets, checks their SHA-256 digests, then **reproduces and asserts**:

| What | How | Paper value |
|---|---|---|
| MCVC test split: teacher, ResNet-18 student, Fast-KAN | inference over the exact 678 images | 88.05 / 89.38 / 91.15 |
| MCVC spiking rows, accuracy and calibration | recomputed from the stored per-image logits | 88.05 / 83.19 / 80.97 / 88.64, ECE 6.6 / 10.9 / 7.5 / 3.2 |
| MCVC spiking students, live inference | the two saved SEW-ResNet checkpoints run over the exact 678 images | accuracy printed by the run itself |
| MSTAR five-seed results | recalculated from the per-seed table | teacher 99.27, progressive 99.05, FastKAN 99.00 |
| MAR20 stage results | read from the verification JSON of the six saved checkpoints | 91.29 / 90.67 / 89.43 / 84.80 / 29.64 |
| Silicon energy bounds | Proposition 2 recomputed from the operation counts | 0.2400 mJ and 0.3031 mJ |

Nothing is retrained. Where a checkpoint was not archived, the notebook says so and recomputes from
the stored predictions rather than re-running the model; the converted ResNet-18 row is the only one
that still works that way.

## Verify without Jupyter

```bash
cd test_artifacts && sha256sum -c checksums.sha256 --ignore-missing   # the files held here
python3 ../verify_all_claims.py                                      # energy bounds
```

The same `checksums.sha256` is on the release and covers every asset there; `--ignore-missing`
checks the ones present in `test_artifacts/` and skips the large files that live on the release.

## What is in the release

| Asset | Purpose |
|---|---|
| `mcvc_test_678.zip` | the 678 conference test images |
| `teacher_resnet50.pth`, `assistant_resnet34.pth`, `student_resnet18.pth` | the published MCVC checkpoints |
| `mcvc_mv3_fastkan_emeans_seed42.pth` | the Fast-KAN edge student, seed 42 |
| `snn_mcvc_student_kd.pth`, `snn_mcvc_student_nokd.pth` | the two spiking students (11.18 M, T=4), saved weights from one training run (seed 42) |
| `spiking_resnet.py` | the network definition they load into; forward path only, no training code |
| `teacher.npz`, `student_kd.npz`, `student_nokd.npz`, `student_conv.npz` | per-image logits of the spiking rows |
| `mcvc_conf_verified_results.json`, `mstar_repro_5seed_verified.json`, `mar20_eval_verified.json` | the rerun results the tables cite |
| `snn_*.csv`, `mcvc_seed42_energy.json`, `mstar_seed0_energy.json`, `dynamic_evaluation_summary.csv`, `training_results_manifest.json` | the per-seed, per-class and energy records |
| `checksums.sha256` | digests for everything above |

## Authors

| Author | ORCID |
|---|---|
| Kalpita Dutta | [0000-0002-1224-215X](https://orcid.org/0000-0002-1224-215X) |
| Akshar Nath Gorain | [0009-0002-0083-3654](https://orcid.org/0009-0002-0083-3654) |
| Subhadip Mondal | [0009-0003-4780-177X](https://orcid.org/0009-0003-4780-177X) |
| Sourodyuti Biswas Sanyal | [0009-0003-3809-9448](https://orcid.org/0009-0003-3809-9448) |
| Anindya Kumar Biswas | [0000-0002-7319-0314](https://orcid.org/0000-0002-7319-0314) |
| Nibaran Das | [0000-0002-2426-9915](https://orcid.org/0000-0002-2426-9915) |

K. Dutta, A. N. Gorain, S. Mondal, and S. B. Sanyal: Department of Computer Science and Engineering, Techno India University, West Bengal, Kolkata 700091, India. A. K. Biswas: Department of Computer Science and Business Systems, Techno India University, West Bengal, Kolkata 700091, India. N. Das: Department of Computer Science and Engineering, Jadavpur University, Kolkata 700032, India.


## What is reproduced, and how

No number in this repository is typed in by hand, and nothing is retrained.

- **Every figure in the notebook is computed at run time.** The spiking rows are
  produced by loading the saved networks and classifying the 678 shipped test
  images; the ANN rows by loading each checkpoint and doing the same. Metrics are
  computed from the resulting predictions, not read from a results file.
- **The expectations those runs are checked against come from the artifacts**, the
  JSON and CSV the training runs wrote, not from the manuscript text. The notebook
  no longer parses any `.tex` file.
- **The digest audit** compares every downloaded file against `checksums.sha256`
  before use, so a corrupted or substituted asset fails loudly.
- **Training is not included and not needed.** The weights and the per-image
  predictions are archived so the claims can be checked by inference alone.

## Citing

If you use these artifacts, cite the journal article and the conference record above.

---

### On IEEE T-AES policy

This repository is the supplementary material for a manuscript submitted to the *IEEE
Transactions on Aerospace and Electronic Systems*, special section on extended papers
from IEEE SPACE 2026. It exists so that a reviewer, an editor, or any reader can check
the reported numbers by inference alone, without retraining anything.

It holds our own artifacts, checkpoints and run records. The manuscript itself and its
typeset figures are under IEEE copyright and are not reproduced here, so nothing in this
repository needs IEEE permission to view or run. If you build on the work, cite the
journal article and the SPACE 2026 record listed above rather than this repository.

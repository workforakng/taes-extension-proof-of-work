# Proof of work — IEEE T-AES extension of the SPACE 2026 paper

Every number in the manuscript can be checked here, without training anything.

**Paper:** *Progressive Knowledge Distillation Across Radar and Optical Imagery* (IEEE T-AES, special section on extended papers from IEEE SPACE 2026).
**Conference record:** [10.1109/SPACE70111.2026.11741608](https://doi.org/10.1109/SPACE70111.2026.11741608)

## Run it

Open `proof_of_work_space_extension_taes.ipynb` in Colab, or locally:

```bash
pip install torch torchvision onnxruntime numpy matplotlib
jupyter notebook proof_of_work_space_extension_taes.ipynb
```

The notebook downloads the release assets, checks their SHA-256 digests, then **reproduces and asserts**:

| What | How | Paper value |
|---|---|---|
| MCVC test split, four checkpoints | inference over the exact 678 images | 88.05 / 87.61 / 89.38 / 91.15 |
| MCVC spiking rows, accuracy and calibration | recomputed from the stored per-image logits | 88.05 / 83.19 / 80.97 / 88.64, ECE 6.6 / 10.9 / 7.5 / 3.2 |
| MSTAR five-seed results | recalculated from the per-seed table | teacher 99.27, progressive 99.05, FastKAN 99.00 |
| MAR20 stage results | read from the verification JSON of the six saved checkpoints | 91.29 / 90.67 / 89.43 / 84.80 / 29.64 |
| Silicon energy bounds | Proposition 2 recomputed from the operation counts | 0.2400 mJ and 0.3031 mJ |

Nothing is retrained. Where a checkpoint was not archived, the notebook says so and recomputes from the stored predictions rather than re-running the model.

## Verify without Jupyter

```bash
cd test_artifacts && sha256sum -c checksums.sha256   # all digests
python3 ../verify_all_claims.py                     # energy bounds
```

## What is in the release

| Asset | Purpose |
|---|---|
| `mcvc_test_678.zip` | the 678 conference test images |
| `teacher_resnet50.pth`, `assistant_resnet34.pth`, `student_resnet18.pth` | the published MCVC checkpoints |
| `mcvc_mv3_fastkan_emeans_seed42.pth` | the Fast-KAN edge student, seed 42 |
| `teacher.npz`, `student_kd.npz`, `student_nokd.npz`, `student_conv.npz` | per-image logits of the spiking rows |
| `mcvc_conf_verified_results.json`, `mstar_repro_5seed_verified.json`, `mar20_eval_verified.json` | the rerun results the tables cite |
| `snn_*.csv`, `mcvc_seed42_energy.json`, `mstar_seed0_energy.json`, `dynamic_evaluation_summary.csv`, `training_results_manifest.json` | the per-seed, per-class and energy records |
| `checksums.sha256` | digests for everything above |

## Citing

If you use these artifacts, cite the journal article and the conference record above.

# Deletion and rounding in one classifier

Does a weight that is costly to delete also need higher precision? This experiment compares 320 final-layer weights of one digit classifier. Each intervention starts from the same checkpoint, changes one weight and holds the rest fixed. The outcome is forward KL divergence on 360 held-out images, not accuracy loss or the benefit of a bit-allocation policy.

## Verify the published results

From the repository root, use Python 3.13 (the formal run used 3.13.5) in a virtual environment:

```sh
python -m pip install -r requirements.txt
python verify.py --out results
python tables.py results
```

No training or dataset download is needed after installation. `verify.py` independently recomputes the softmax distributions for each deletion and rounding, restores the checkpoint after each intervention, and recomputes the ranks. It does not import the training script or write to `results/`. Expected: `PASS`, 1,280 full-forward checks and restorations, 32 rank statistics and 347/360 correct baseline predictions. The count of 1,280 includes the same 320 deletions at each width. Floating-point differences need not be bit-identical across platforms.

`tables.py` prints the two numerical tables from the full-precision CSV summaries. The correlations between measured deletion and rounding damage are .123 (3 bits) and .235 (4 bits). For weights rounded to a nonzero target they are .088 (273 weights) and .266 (298 weights).

## Reproduce from scratch

```sh
python run.py --out rerun
python verify.py --out rerun
python tables.py rerun
```

Use a new output directory; `run.py` does not overwrite an existing run. The training set, calibration set and evaluation set have 1,077, 360 and 360 images respectively. `protocol.md` and `config.json` specify the split seeds, 240 full-batch Adam updates, fixed quantizers and analysis before training.

| File in `results/` | Contents |
| --- | --- |
| `inputs.npz` | Pixels (0–16), labels and zero-based split indices |
| `model.npz` | Hidden weights `A`, bias `b`, output weights `W` (hidden × class) and bias `v` |
| `weights.csv` | One row per width and eligible weight: `id = 32*k + j` for class `k`, hidden unit `j`; quantized target, residual, scores and measured damage |
| `spearman.csv` | Rank correlations, native-score gains and nonzero-target subset sizes |
| `quality.csv` | Zero counts, ties and ranges |
| `checks.json` | Independent full-forward verification from the formal run |

In the CSVs, `S` is the calibration sensitivity; `U` and `V` are squared deletion and rounding displacements; `P = S*U` and `Q = S*V`. `DP` and `DQ` are measured forward KL in nats per evaluation image.

## Data attribution and reuse

E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `inputs.npz` repackages the 1,797 test-partition samples distributed by [scikit-learn](https://scikit-learn.org/1.9/modules/generated/sklearn.datasets.load_digits.html) and adds this study's train/calibration/evaluation indices. Pixel values and labels are unchanged. The UCI license applies to those data; no separate open-source license is granted here for the study code or checkpoint.

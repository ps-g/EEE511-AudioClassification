# Fine-Tuning Image Models for Spectrogram-Based Audio Classification

**EEE511 (Artificial Neural Computation), Fall 2026, Arizona State University. Team 1:** Samuel McDowell, Preston Garrett, Xin Yen Lim

This repository holds the code for our EEE511 final project. We reproduce the ESC-50 ResNet-50 results of
[*Rethinking CNN Models for Audio Classification*](https://arxiv.org/abs/2007.11154) (Palanisamy, Singhania & Yao, 2020).
We compare an ImageNet-pretrained ResNet-50 that is fine-tuned on log-mel spectrograms against the same network trained from scratch.
For extra credit, we also evaluate a 5-member deep ensemble.

The repository started as a fork of the authors' official code, [kamalesh0406/Audio-Classification](https://github.com/kamalesh0406/Audio-Classification).
We kept their preprocessing, data augmentation, and model definitions. See [Changes from the original repository](#changes-from-the-original-repository) for what we added.

---

## Results reported in our paper

All accuracies are **last-epoch** validation accuracies, using ESC-50's official 5-fold cross-validation.
We do not select the best epoch, because the dataset has no separate test set.

### Fine-tuned (ImageNet init) vs. from scratch (random init), ResNet-50

| Fold | Fine-tuned (70 epochs) | From scratch (450 epochs) |
|---|---|---|
| 1 | 88.50% | 74.25% |
| 2 | 88.25% | 81.25% |
| 3 | 90.25% | 77.75% |
| 4 | 92.50% | 82.00% |
| 5 | 89.00% | 74.50% |
| **Mean ± SD** | **89.70 ± 1.74%** | **77.95 ± 3.64%** |

* Mean improvement: **+11.75 pp**. A paired t-test over folds gives t(4) = 8.47, p ≈ 0.001.
* Fine-tuning reaches this with **6.4× fewer epochs** (70 vs. 450).
* For comparison, the original paper reports 90.65 ± 0.28% (pretrained) and 67.40% (random init).

### Extra credit: deep ensemble (5 fine-tuned members with different seeds, validated on fold 4)

| | Accuracy (%) | ECE (%, 15 bins) | NLL |
|---|---|---|---|
| Single member (mean ± SD) | 92.80 ± 0.45 | 3.25 | 0.264 |
| Soft-vote ensemble | 95.00 | 3.32 | 0.191 |
| Majority vote | 95.25 | – | – |
| Oracle (≥1 member correct) | 98.50 | – | – |

---

## How to verify our results

### Option A: Check our results from the included logs and outputs (no GPU needed)

#### A1. Fine-tuned 5-fold results

`runs/fine-tuned/` contains the TensorBoard event files from our five fine-tuned training runs, one run per fold.
These are the runs behind the "Fine-tuned" column above and behind Fig. 3 in the paper.

```bash
pip install tbparse pandas matplotlib jupyter
jupyter notebook finetuned_analysis.ipynb
```

The notebook loads every run in `runs/fine-tuned/` and prints the per-epoch training loss and validation accuracy for each fold.
The value at **epoch index 69** (the last of 70 epochs) is the per-fold number in the table.
For example, folds 4 and 5 end at 92.50% and 89.00%.

You can also open the logs directly with `tensorboard --logdir runs/fine-tuned`.

> **Note on tag names (inherited from the original code):**
> - The scalar tagged `dataESC/valLoss<n>` is the **validation accuracy** in %, not a loss.
> - `dataESC/trainingLoss<n>` is the mean training cross-entropy for each epoch.

#### A2. From-scratch 5-fold results

`runs/scratch/` contains the logs from our five from-scratch training runs, one per fold. We ran them on ASU's Sol cluster with `slurm/train_esc_resnet_scratch.sbatch`.

| File | Contents |
|---|---|
| `fold1.log` … `fold5.log` | The per-epoch lines from each fold's training log: `Epoch E/450 Loss:<train loss> Valid Acc:<val acc %>` |
| `epochs.csv` | The same data for all folds in one table, with columns `fold, epoch, train_loss, val_acc` |
| `raw/*.out.gz` | The full Slurm output for each job, gzipped |

The `fold*.log` files and `epochs.csv` are the epoch lines pulled from the raw Slurm output, with nothing else changed.

The fold 2 numbers come from a rerun, job `66218908_2`. The first fold 2 job, `66137149_2_cancelled`, was killed by the scheduler at epoch 281 and is not used. Its log is kept for transparency.

To recompute the "From scratch" column, and the paired t-test against the fine-tuned results, run this. It uses only the Python standard library:

```python
import csv, statistics as st, math
rows = list(csv.DictReader(open("runs/scratch/epochs.csv")))
scratch = [float(r["val_acc"]) for r in rows if r["epoch"] == "449"]   # last of 450 epochs, folds 1-5
print("from scratch:", scratch, "mean %.2f ± %.2f" % (st.mean(scratch), st.stdev(scratch)))  # 77.95 ± 3.64
finetuned = [88.50, 88.25, 90.25, 92.50, 89.00]   # from runs/fine-tuned/ (see A1)
d = [a - b for a, b in zip(finetuned, scratch)]
print("mean gain %.2f pp, paired t(4) = %.2f" % (st.mean(d), st.mean(d) / (st.stdev(d) / math.sqrt(len(d)))))  # 11.75, 8.47
```

#### A3. Extra credit: deep ensemble on fold 4

These files are the evidence for the ensemble table:

| File | Contents |
|---|---|
| `results/ensemble/results.json` | Full `ensemble.py` output: each member's accuracy, soft vote, majority vote, oracle, disagreement, NLL, ECE, and the ensemble-size curve |
| `results/ensemble/probs/ft4{1..5}_fold4.npz` | Each member's softmax outputs on the 400 fold-4 validation clips, with the targets |
| `results/ensemble/ensemble_size_curve.png` | Accuracy vs. number of members (Fig. 5 in the paper) |
| `ensemble_manifest.json` | The manifest we ran. Its checkpoint paths point to our local machine. |
| `runs/fold4/` | TensorBoard logs of the five member training runs |

To recompute the headline numbers from the saved predictions, you only need numpy. No checkpoints or data are required:

```python
import numpy as np, glob
fs = sorted(glob.glob("results/ensemble/probs/*_fold4.npz"))
P = np.stack([np.load(f)["probs"] for f in fs]); y = np.load(fs[0])["targets"]
acc = lambda p: 100 * (p.argmax(1) == y).mean()
singles = [float(acc(p)) for p in P]
print("members:", singles, "mean %.2f ± %.2f" % (np.mean(singles), np.std(singles, ddof=1)))  # 92.80 ± 0.45
print("soft-vote ensemble: %.2f" % acc(P.mean(0)))                                         # 95.00
print("oracle: %.2f" % (100 * (P.argmax(2) == y).any(0).mean()))                            # 98.50
```

Each member's final-epoch accuracy is also in its training log:

| Member | Training log (`runs/fold4/…`) | Final-epoch accuracy |
|---|---|---|
| ft41 | `Oct27_11-52-43…` | 92.75% |
| ft42 | `Oct28_13-10-56…` | 93.25% |
| ft43 | `Oct29_12-39-49…` | 92.25% |
| ft44 | `Oct24_23-38-18…` | 93.25% |
| ft45 | `Oct07_01-44-25…` | 92.50% |

- ft45 is the same fold-4 run used in the 5-fold fine-tuned results.
- In these logs, the number in the tag (`valLoss1`, `valLoss2`, …) and in the checkpoint name (`last1.pth.tar`, …) is a **run index, not a fold number**. All five members were trained on folds 1, 2, 3, 5 and validated on fold 4.

### Option B: Reproduce everything from scratch

#### 1. Environment

We used Python 3 with **PyTorch 2.3.1** and the matching torchaudio/torchvision versions, plus a CUDA GPU.

```bash
pip install torch torchvision torchaudio      # we used torch 2.3.1
pip install librosa pandas numpy pillow lmdb tensorboardX tqdm matplotlib tbparse
```

> On a shared cluster, make sure a different torch install under `~/.local` doesn't shadow your environment's torch.
> Our SLURM scripts set `PYTHONNOUSERSITE=1` for this reason.

#### 2. Get ESC-50

```bash
git clone https://github.com/karolpiczak/ESC-50.git
# audio:    ESC-50/audio/*.wav
# metadata: ESC-50/meta/esc50.csv   (contains the official fold assignments)
```

#### 3. Preprocess (audio → 3-channel log-mel spectrograms)

```bash
python preprocessing/preprocessingESC.py \
    --csv_file ESC-50/meta/esc50.csv \
    --data_dir ESC-50/audio/ \
    --store_dir /path/to/esc50_spectrograms/ \
    --sampling_rate 44100
```

For each fold `i`, this writes `training128mel{i}.pkl` and `validation128mel{i}.pkl`.
Each clip turns into three 128-bin log-mel spectrograms:

| Channel | Window | Hop |
|---|---|---|
| 1 | 25 ms | 10 ms |
| 2 | 50 ms | 25 ms |
| 3 | 100 ms | 50 ms |

Each spectrogram is resized to 128 × 250, and the three are stacked into a `(3, 128, 250)` tensor.
The `.pkl` files also keep the raw audio, because training-time augmentation needs it.

> The scripts join paths by plain string concatenation, so **`--store_dir` and `data_dir` must end with `/`**.

#### 4. Train: fine-tuned ResNet-50 (all 5 folds)

Edit `data_dir` and `checkpoint_dir` in `config/esc_resnet.json`, then run:

```bash
python train.py --config_path config/esc_resnet.json
```

Settings in `config/esc_resnet.json`:
- ImageNet-1k weights; the 1000-class head is replaced with a new 2048→50 head
- Adam with lr 1e-4 and weight decay 1e-3
- Batch size 32
- 70 epochs; the learning rate is multiplied by 0.1 every 30 epochs
- Augmentation on: random pitch shift of −2 to +2 semitones and random time stretch of ×0.9 to ×1.2, which doubles the training set

To train a single fold, add `--fold <1-5>`.

#### 5. Train: ResNet-50 from scratch (all 5 folds)

Edit the paths in `config/esc_resnet_scratch.json`, then run:

```bash
python train.py --config_path config/esc_resnet_scratch.json            # all folds, sequentially
# or one fold per job on SLURM (what we did; the job requests up to 4 days per fold):
sbatch slurm/train_esc_resnet_scratch.sbatch
```

This uses the same settings as step 4, except:
- Random initialization
- 450 epochs, with the learning rate multiplied by 0.1 at epochs 300 and 350

`slurm/preprocess_esc.sbatch` is the preprocessing job we ran on the cluster.
Both SLURM scripts contain our own cluster paths, so adjust them before using them.

#### 6. Read off the results

During training, `train.py` prints `Valid Acc` for every epoch and logs it to `runs/`.
**The reported number for each fold is the accuracy at the final epoch.**
On SLURM, the same lines end up in the job's `.out` file, which is where `runs/scratch/` comes from.
Checkpoints are saved to `checkpoint_dir`:
- `last{fold}.pth.tar` is the final epoch. **We use this one.**
- `model_best_{fold}.pth.tar` is the best epoch. It's kept from the original code; **we do not use it**.

#### 7. Extra credit: deep ensemble

First, train five fine-tuned members on fold 4.

Our five members came from five independent fine-tuning runs with the same configuration.
They differ only in the random initialization of the new classification head and in the random order and augmentation of the training data.
To make the runs repeatable, pass `--seed N`; checkpoints then go to `<checkpoint_dir>/seedN/`:

```bash
for s in 0 1 2 3 4; do
  python train.py --config_path config/esc_resnet.json --fold 4 --seed $s
done
```

Next, write a manifest that lists the members.
Our actual manifest is `ensemble_manifest.json`, but its paths point to our local machine.
Here is the same thing using the seed layout above:

```json
{
  "dataset_name": "ESC",
  "data_dir": "/path/to/esc50_spectrograms/",
  "folds": [4],
  "members": [
    {"name": "ft_s0", "model": "resnet", "ckpt": "/path/to/ckpt/seed0/last{fold}.pth.tar"},
    {"name": "ft_s1", "model": "resnet", "ckpt": "/path/to/ckpt/seed1/last{fold}.pth.tar"},
    {"name": "ft_s2", "model": "resnet", "ckpt": "/path/to/ckpt/seed2/last{fold}.pth.tar"},
    {"name": "ft_s3", "model": "resnet", "ckpt": "/path/to/ckpt/seed3/last{fold}.pth.tar"},
    {"name": "ft_s4", "model": "resnet", "ckpt": "/path/to/ckpt/seed4/last{fold}.pth.tar"}
  ],
  "ensembles": {"ft_deep_ensemble": ["ft_s0", "ft_s1", "ft_s2", "ft_s3", "ft_s4"]}
}
```

Finally, run the evaluation:

```bash
python ensemble.py --manifest ensemble_manifest.json --out results/ensemble
```

`ensemble.py` prints the following, which are the values in the ensemble table:
- each member's accuracy and the mean single-model accuracy
- soft-vote accuracy, majority-vote accuracy, and oracle accuracy
- pairwise disagreement
- NLL and ECE (15 bins, in %) for single models vs. the ensemble

It also writes:
- `results/ensemble/results.json`
- `results/ensemble/ensemble_size_curve.png`, which is accuracy vs. number of members (Fig. 5 in the paper)

Majority-vote ties are broken by the averaged softmax probability.

> Member predictions are cached in `<out>/probs/<name>_fold<k>.npz`.
> If a member's cache file already exists, `ensemble.py` uses it and skips that checkpoint.
> To re-run inference from your own checkpoints, use a fresh `--out` directory.
> `ensemble.py` always loads the fold's validation `.pkl`, so step 3 is required even when the caches exist.

---

## Repository layout

```
config/            training configs (esc_resnet.json = fine-tuned, esc_resnet_scratch.json = from scratch)
dataloaders/       datasetaug.py: on-the-fly pitch shift / time stretch, recomputes the 3-channel log-mel
models/            ResNet-50 / DenseNet / Inception wrappers (torchvision backbones, new classification head)
preprocessing/     audio → spectrogram .pkl files (ESC-50, UrbanSound8K, GTZAN)
slurm/             SLURM jobs used for preprocessing and the from-scratch runs
runs/fine-tuned/   TensorBoard logs of our 5 fine-tuned runs (one per fold)
runs/scratch/      per-epoch logs + raw Slurm output of the 5 from-scratch runs (one per fold)
runs/fold4/        TensorBoard logs of the 5 ensemble members (all validated on fold 4)
results/ensemble/  ensemble.py output: results.json, cached member predictions, ensemble-size plot
ensemble_manifest.json      the manifest used for our ensemble run
train.py           training loop (5-fold CV, --fold and --seed options)
validate.py        accuracy evaluation
ensemble.py        deep-ensemble evaluation (soft vote, majority vote, oracle, NLL, ECE, size curve)
finetuned_analysis.ipynb   loads runs/ and reproduces the fine-tuned training curves and per-fold accuracy
```

## Changes from the original repository

- **`--seed` and `--fold` options in `train.py`** for training one fold at a time and for independent ensemble members.
- **`milestones` config option.** This allows a custom learning-rate schedule; the from-scratch run drops the rate at epochs 300 and 350. Without it, the code falls back to the original schedule of ×0.1 every 30 epochs.
- **`config/esc_resnet_scratch.json`**, the from-scratch configuration.
- **`ensemble.py`** and **`ensemble_manifest_example.json`** for the deep-ensemble experiment.
- **`slurm/`** job scripts.
- **`finetuned_analysis.ipynb`** and **`runs/`**, which hold our fine-tuned logs and their analysis.
- **`results/ensemble/`** and **`ensemble_manifest.json`**, which hold our ensemble outputs.
- **Last-epoch reporting.** The original repository saves best-epoch checkpoints. We report last-epoch accuracy so that validation data is never used to pick the model.

## Known differences from the original paper

- **Fine-tuned results.** Our accuracy is 0.95 pp below the paper's, which is within our fold-to-fold SD.
- **From-scratch results.** Ours are 10.55 pp higher than the paper's. The paper reports no SD for this setting, so its number may come from a single run. We also use newer librosa and torchaudio versions.
- **Checkpoint selection.** The original repository uses best-epoch checkpoints, so its reported numbers may be optimistic compared with our last-epoch numbers.

## References

- K. Palanisamy, D. Singhania, A. Yao, "Rethinking CNN Models for Audio Classification," arXiv:2007.11154, 2020.
- K. J. Piczak, "ESC: Dataset for Environmental Sound Classification," ACM Multimedia, 2015.
- K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," CVPR, 2016.
- B. Lakshminarayanan, A. Pritzel, C. Blundell, "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles," NeurIPS, 2017.

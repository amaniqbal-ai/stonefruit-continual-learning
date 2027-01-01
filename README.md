# Paper 2 pipeline: continual learning of stone-fruit crops

**Learning New Crops Without Forgetting Where to Look: Continual Learning for Stone-Fruit Disease Recognition on Edge Devices**

One command runs everything: a self-check, all training, the occlusion maps, INT8 conversion, statistics, the report and the figures.

## 1. Copy the two files to the GPU machine (run this on YOUR computer)

```bash
scp stonefruit_cl.py run_cl.sh bj@58.65.153.184:~/stonefruit/
```

The pipeline uses what is already there:

```
~/stonefruit/
   stonefruit_cl.py  run_cl.sh          <- new
   data/        Apricot/ Peach/ Plum/ Annotation_Photos/ lesion_annotations_fixed.json
   results/     index.csv, boxes.json, cache/   <- from Paper 1: same photos, same leakage-free folds, same boxes
```

If `results/index.csv` from Paper 1 is missing, the index and folds are rebuilt with exactly the Paper-1 procedure.

## 2. Run (one command)

```bash
ssh bj@58.65.153.184
cd ~/stonefruit
bash run_cl.sh
tail -F results_cl/pipeline.log        # Ctrl+C stops watching, not the run
```

What happens:

1. **Preflight (about 15 minutes).** Every method, both backbones, the noise-floor comparison, the ONNX/INT8 conversion
   (plain ViT, L2P, CODA-Prompt, ConvNeXt), the report and the figures are run once on a tiny subset with the real
   pretrained models. If anything is wrong you find out here, not after 10 hours, and the long run is not started.
   The first time, it downloads the ViT-B/16 weights (~350 MB, internet needed).
2. **Full run.** After every finished unit the log shows the elapsed time and the estimated remaining time.
   My estimate is 10–15 hours on the RTX 3060. Check the estimate after the first hour.
3. **Report.** The log ends with **All done**.

You can close the terminal and switch off your own computer: the run continues on the GPU machine.

**If it stops** (power cut, reboot, error): run `bash run_cl.sh` again. Every training step is saved as soon as it
finishes. A restart continues from the last saved step, after checking that the finished results can still be read.
If a unit failed, the log says why, and running again retries only that unit.

## 3. Get the results (run on YOUR computer)

```bash
scp -r bj@58.65.153.184:~/stonefruit/results_cl/report ~/Downloads/stonefruit_cl_report
```

Open `REPORT.md`. Next to it are all numbers as CSV and `figures/` (PNG 300 dpi + PDF):

| Figure | Shows |
|---|---|
| fig1_accuracy_over_steps | Accuracy on the crops seen so far after 1, 2, 3 crops, per method; joint training as a dashed line |
| fig2_forgetting | Forgetting per method (bars = mean, dots = the 9 runs) |
| fig3_accuracy_matrix_collection_order | Apricot → Peach → Plum: accuracy on each crop after each step |
| fig4_explanation_drift_vs_noise_floor | (a) How much the old crop's occlusion maps changed, ÷ retraining noise; (b) share of evidence in the lesion boxes, right after learning vs after the last crop |
| fig5_int8_final_models | FP32 vs INT8 accuracy of the final models |
| fig6_example_maps | One apricot photo: maps right after learning apricot and after adding peach and plum, per method |

Redo only the report and figures (a few minutes): `python stonefruit_cl.py --data data --out results_cl --only report`

## What is run

| | |
|---|---|
| Test photos | fold 0 of the Paper-1 grouped 5-fold split (same inner validation split) |
| Crop orders | 0: Apricot → Peach → Plum (your collection order), 1: Peach → Plum → Apricot, 2: Plum → Apricot → Peach (each crop is first, second and last once) |
| Seeds | 0, 1, 2 |
| Backbones | ViT-B/16 (`vit_base_patch16_224.augreg2_in21k_ft_in1k`), ConvNeXt-B (same weights as Paper 1) |
| Fine-tuning | plain sequential fine-tuning (lower bound) |
| Replay | 20 stored training photos per class of the earlier crops, mixed into training |
| EWC | online Fisher; strength λ chosen on the validation split (order 0, seed 0) from 1, 10, 100, 1000 |
| LwF | distillation on the earlier crops' outputs (T = 2) |
| L2P | frozen ViT, prompt pool 10 × 5 tokens, top 5 (ViT only) |
| CODA-Prompt | frozen ViT, 99 prompt components (33 per crop), prefix layers 0–4 (ViT only) |
| Joint | all three crops at once (upper bound) |
| Training | 10 epochs per crop (prompt methods 15), AdamW, warm-up + cosine, class-balanced sampling, Paper-1 augmentation, bf16 |
| Setting | class-incremental: one 22-class head, the model is not told the crop. "Crop known" accuracy is reported too |
| Explanations | Paper-1 occlusion (12 × 12 grid, blurred patches) on all boxed test photos of the crops seen so far, after every step |
| Noise floor | the same photo's maps from two runs that differ only in the seed, at the step the crop was learned |
| INT8 | ONNX Runtime static INT8, per-channel, MatMul/Gemm/Conv only (the Paper-1 setting that kept the ViTs accurate), seed 0 final models of every method and order. Calibration uses only the photos the method still has at the end (realistic for continual learning) |

Shared step 1: fine-tuning, replay, EWC and LwF all start from the *same* step-1 model (they differ only from the
second crop onward). This saves time and makes the comparison between them cleaner.

## Useful options (add them after `bash run_cl.sh`)

| Option | What it does |
|---|---|
| `--folds 0,1` | also test on fold 1 (≈ +10 h; more boxed photos for the explanation statistics) |
| `--int8-seeds all` | INT8 for all three seeds (≈ +3 h) |
| `--int8-variants sel,tensor` | also the per-tensor INT8 setting of Paper 1 |
| `--max-hours 15` | stop starting new units after 15 h; the report is still written; run again to continue |
| `--keep-checkpoints` | keep all model files (needs ~40 GB) |
| `--skip-preflight` | skip the self-check (not recommended the first time) |

Needs: the `stonefruit` conda environment you already have, an NVIDIA GPU with 12 GB, 15 GB RAM, about 8 GB free disk.

## Follow-up experiments (after the main run)

```bash
bash run_followup.sh
tail -F results_cl_followup/console.log
```

About 5 hours, one command, safe to restart. Each part runs its own short self-check first.

| Part | Question | What runs |
|---|---|---|
| C | Does calibrating INT8 on all three crops fix EWC and L2P? Does INT8 make L2P pick other prompts? | ViT EWC, L2P, CODA-Prompt (seed 0, 3 orders), INT8 calibrated on the last crop vs all crops |
| B | Is λ = 1000 really the best EWC strength for ConvNeXt? | λ grid 1000, 3000, 10000, 30000; then EWC with the chosen λ, 9 runs + INT8 |
| A | How many stored photos does replay need? | Replay with 5 and 10 photos per class, both backbones, 9 runs each |

Result: `results_cl_followup/FOLLOWUP.md` (tables next to the main run's numbers), CSVs in `results_cl_followup/summary/`.
The main results in `results_cl/` are not changed.

#!/usr/bin/env python3
"""Puts the three follow-up experiments next to the main results: results_cl_followup/FOLLOWUP.md (+ CSVs).

  A  Replay memory size: 5 and 10 stored photos per class (follow-up) vs 20 (main run)
  B  EWC strength for ConvNeXt: wider grid (1000 ... 30000) vs the main run's lambda
  C  INT8 calibration: only the photos the method still has vs all three crops (EWC, L2P, CODA);
     for L2P also how often INT8 picks the same prompts as FP32
"""
import argparse
import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

LABEL = {"vit_b": "ViT-B/16", "convnext_b": "ConvNeXt-B"}
MLAB = {"finetune": "Fine-tuning", "replay": "Replay", "replay5": "Replay", "replay10": "Replay", "ewc": "EWC",
        "lwf": "LwF", "l2p": "L2P", "coda": "CODA-Prompt", "joint": "Joint"}


def ms(v, d=3):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return "–"
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v.mean():.{d}f}"


def read(p):
    p = Path(p)
    return pd.read_csv(p) if p.exists() else None


def section_a(main, fu, L, out):
    L += ["## A. Replay: how many stored photos per class are needed?", ""]
    rm = read(main / "report" / "runs_summary.csv")
    rf = read(fu / "replay_memory" / "report" / "runs_summary.csv")
    if rm is None or rf is None:
        L += ["Not available (follow-up A did not finish).", ""]
        return
    idx = pd.read_csv(main / "index.csv")
    classes = json.loads((main / "classes.json").read_text())
    n_cls = {c: sum(1 for k in classes if k.startswith(c + "/")) for c in ("Apricot", "Peach", "Plum")}
    orders = [("Apricot", "Peach", "Plum"), ("Peach", "Plum", "Apricot"), ("Plum", "Apricot", "Peach")]
    earlier = np.mean([n_cls[o[0]] + n_cls[o[1]] for o in orders])
    n_train = int((idx["fold"] != 0).sum())
    rows = []
    for bb in ("vit_b", "convnext_b"):
        for mem, src, m in ((5, rf, "replay5"), (10, rf, "replay10"), (20, rm, "replay"), (None, rm, "joint"),
                            (0, rm, "finetune")):
            t = src[(src.backbone == bb) & (src.method == m)]
            if not len(t):
                continue
            stored = (mem or 0) * earlier if m != "joint" else np.nan
            rows.append(dict(backbone=bb, method=m, mem_per_class=mem, runs=len(t), stored_photos=stored,
                             stored_share=stored / n_train if np.isfinite(stored) else np.nan,
                             final_acc=t.final_acc.mean(), final_acc_sd=t.final_acc.std(ddof=1),
                             forgetting=t.forgetting.mean() if "forgetting" in t else np.nan,
                             new_crop_acc=t.new_crop_acc.mean() if "new_crop_acc" in t else np.nan,
                             final_acc_til=t.final_acc_til.mean(),
                             _fa=t.final_acc.to_numpy(),
                             _fg=t.forgetting.to_numpy() if "forgetting" in t else np.array([np.nan]),
                             _nc=t.new_crop_acc.to_numpy() if "new_crop_acc" in t else np.array([np.nan]),
                             _til=t.final_acc_til.to_numpy()))
    T = pd.DataFrame(rows)
    T.drop(columns=[c for c in T.columns if c.startswith("_")]).to_csv(out / "A_replay_memory.csv", index=False)
    L += [f"Stored photos at the end = photos per class × {earlier:.1f} classes of the two earlier crops "
          f"(mean over the three orders); share = of the {n_train} non-test photos. 20/class is the main run; "
          "0 = fine-tuning. Mean ± SD over 9 runs.", "",
          "| Backbone | Photos per class | Stored photos (share) | Final acc. | Forgetting | New crop | "
          "Final acc. (crop known) |", "|---|---|---|---|---|---|---|"]
    for _, r in T.iterrows():
        what = "Joint (all photos)" if r.method == "joint" else f"{int(r.mem_per_class)}"
        st = "all" if r.method == "joint" else f"{r.stored_photos:.0f} ({100 * r.stored_share:.0f}%)"
        L.append(f"| {LABEL[r.backbone]} | {what} | {st} | {ms(r._fa)} | {ms(r._fg)} | {ms(r._nc)} | {ms(r._til)} |")
    L.append("")


def section_b(main, fu, L, out):
    L += ["## B. EWC strength for ConvNeXt-B: is λ = 1000 really the best?", ""]
    d = fu / "ewc_convnext"
    lm = json.loads((main / "ewc_lambda.json").read_text()) if (main / "ewc_lambda.json").exists() else {}
    lf = json.loads((d / "ewc_lambda.json").read_text()) if (d / "ewc_lambda.json").exists() else {}
    if "convnext_b" not in lf:
        L += ["Not available (follow-up B did not finish).", ""]
        return
    grid = {}
    for src, tag in ((lm, "main run"), (lf, "follow-up")):
        for k, v in src.get("convnext_b_grid", {}).items():
            grid.setdefault(float(k), []).append((tag, v))
    L += ["Mean final accuracy on the inner-validation photos (order 0, seed 0) for each λ:", "",
          "| λ | Validation accuracy | Tuning run |", "|---|---|---|"]
    for k in sorted(grid):
        for tag, v in grid[k]:
            L.append(f"| {k:g} | {v:.3f} | {tag} |")
    old, new = lm.get("convnext_b"), lf["convnext_b"]
    L += ["", f"Chosen: main run λ = {old:g}; wider grid λ = {new:g}."
          + (" The main run's choice is confirmed." if old is not None and float(old) == float(new) else
             " The test results below use the new λ."), ""]
    rm, rf = read(main / "report" / "runs_summary.csv"), read(d / "report" / "runs_summary.csv")
    em, ef = read(main / "report" / "explanation_summary.csv"), read(d / "report" / "explanation_summary.csv")
    if rm is None or rf is None:
        return
    a = rm[(rm.backbone == "convnext_b") & (rm.method == "ewc")]
    b = rf[(rf.backbone == "convnext_b") & (rf.method == "ewc")]
    L += ["| ConvNeXt-B EWC | Runs | Final acc. | Forgetting | New crop | Final acc. (crop known) | "
          "Map change × noise | Share in lesion: learned → final |", "|---|---|---|---|---|---|---|---|"]
    rows = []
    for tag, t, e in ((f"main, λ = {old:g}", a, em), (f"follow-up, λ = {new:g}", b, ef)):
        er = e[(e.backbone == "convnext_b") & (e.method == "ewc")] if e is not None else pd.DataFrame()
        mc = f"{er.map_change_ratio.iloc[0]:.2f}" if len(er) and "map_change_ratio" in er else "–"
        sh = (f"{er.share_learned.iloc[0]:.3f} → {er.share_final.iloc[0]:.3f}" if len(er) else "–")
        L.append(f"| {tag} | {len(t)} | {ms(t.final_acc)} | {ms(t.forgetting)} | {ms(t.new_crop_acc)} | "
                 f"{ms(t.final_acc_til)} | {mc} | {sh} |")
        rows.append(dict(run=tag, runs=len(t), final_acc=t.final_acc.mean(), forgetting=t.forgetting.mean(),
                         new_crop_acc=t.new_crop_acc.mean(), final_acc_til=t.final_acc_til.mean()))
    pd.DataFrame(rows).to_csv(out / "B_ewc_convnext.csv", index=False)
    L.append("")


def section_c(main, fu, L, out):
    L += ["## C. INT8: does calibrating on all three crops fix the fragile models?", ""]
    parts = [read(fu / "int8_calibration" / "report" / "int8_final_models.csv"),
             read(fu / "ewc_convnext" / "report" / "int8_final_models.csv")]
    parts = [p for p in parts if p is not None]
    if not parts:
        L += ["Not available (follow-up C did not finish).", ""]
        return
    Q = pd.concat(parts, ignore_index=True)
    Q.to_csv(out / "C_int8_calibration.csv", index=False)
    L += ["Seed-0 final models, retrained for this test (3 crop orders each). 'Last crop' = calibration on the photos "
          "the method still has at the end (as in the main run); 'all crops' = calibration on the training photos of "
          "all three crops. Agreement = share of test photos with the same prediction in FP32 and INT8. L2P only: "
          "same prompts = share of photos for which INT8 selects exactly the same 5 prompts as FP32; prompt overlap = "
          "mean share of the 5 prompts that stay the same.", "",
          "| Backbone | Method | Calibration | Runs | FP32 acc. | INT8 acc. | Δ | Worst crop Δ | Agreement | "
          "Same prompts | Prompt overlap |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (bb, m), g in Q.groupby(["backbone", "method"], sort=False):
        for v, t in g.groupby("variant", sort=False):
            cal = "all crops" if v == "sel_allcal" else "last crop"
            L.append(f"| {LABEL[bb]} | {MLAB.get(m, m)} | {cal} | {len(t)} | {ms(t.fp32_acc)} | {ms(t.int8_acc)} | "
                     f"{ms(t.d_acc)} | {ms(t.worst_crop_d)} | {ms(t.agreement)} | "
                     f"{ms(t.same_prompts) if 'same_prompts' in t else '–'} | "
                     f"{ms(t.prompt_overlap) if 'prompt_overlap' in t else '–'} |")
    L.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--fu", required=True)
    a = ap.parse_args()
    main_, fu = Path(a.main), Path(a.fu)
    out = fu / "summary"
    out.mkdir(parents=True, exist_ok=True)
    L = ["# Follow-up experiments", ""]
    for fn in (section_a, section_b, section_c):
        try:
            fn(main_, fu, L, out)
        except Exception:
            L += [f"(section failed: {traceback.format_exc().splitlines()[-1]})", ""]
            traceback.print_exc()
    (fu / "FOLLOWUP.md").write_text("\n".join(L) + "\n")
    print("Written", fu / "FOLLOWUP.md")


if __name__ == "__main__":
    main()

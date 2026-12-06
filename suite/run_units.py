#!/usr/bin/env python
"""
Recurrent units (GRU / LSTM / RNN) next to the transformer: original vs. sharing + fusion vs. the full fast path.

For every model the orchestrator runs three jobs of the `main` experiment, one process at a time:
  orig   unmodified upstream code
  sf     query sharing + fused post-processing on the original recurrent engine (no compilation)
  fast   full fast path (for GRU / LSTM / RNN: models/fast_rnn.py; for the transformer: models/fast_recurrent.py)

Models are given as NAME=CHECKPOINT. The default is the checkpoint of suite_config.yaml under the name "transformer".

  python suite/run_units.py --model transformer=pretrained/base.pth gru=PATH lstm=PATH rnn=PATH --part main
  python suite/run_units.py --model ... --part scales --scales 2 3 6 8 12 --n 20
  python suite/run_units.py --model ... --part datasets --datasets div2k_x2 div2k_x3 bsd100 urban100
  python suite/run_units.py --model ... --part exact           # output comparison with the original (units without noise)
  python suite/run_units.py --model ... --part main --tf32 off # NVIDIA_TF32_OVERRIDE=0 for every worker
  python suite/run_units.py --report-only suite/results/<run_id>

Results: suite/results/<run_id>/<part>/<tf32>/<dataset or xSCALE>/<model>/main/{orig,sf,fast}.json and
<run_id>/units_summary.csv. Never run another job on the GPU while this is running (timings).
The GRU / LSTM / RNN checkpoints are not distributed with this repository.
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import suitelib as sl  # noqa: E402
import run_suite as R  # noqa: E402
import run_datasets as D  # noqa: E402
import run_extra as X  # noqa: E402

TS = [4, 8, 16, 32, 64]


def make_cfg(a, ckpt, data_root=None):
    cfg = yaml.safe_load(open(a.config))
    if a.orig_root:
        cfg["paths"]["orig_root"] = a.orig_root
    cfg["gpu"] = a.gpu
    cfg["paths"]["checkpoint"] = ckpt
    if data_root:
        cfg["paths"]["data_root"] = data_root
    return cfg


def main_jobs(a, name, ckpt, run_dir, scale, n, Ts, data_root=None):
    """orig / sf / fast of the `main` experiment for one model."""
    cfg = make_cfg(a, ckpt, data_root)
    P = dict(cfg["presets"]["full"], n_main=n, scale_main=scale, Ts_main=Ts)
    J = {j["name"]: j for j in R.build_jobs(cfg, P, run_dir, False) if j["test"] == "main"}
    J["sf"] = dict(J["fast"], name="sf", spec=dict(J["fast"]["spec"], mode="flags", flags="SF", no_compile=True, label="sf",
                                                   out=os.path.join(run_dir, "main", "sf.json")))
    for j in J.values():
        j["spec"]["reps"] = a.reps
    return [J["orig"], J["sf"], J["fast"]]


def exact_jobs(a, name, ckpt, run_dir):
    """Identical-input comparison with the original for models without random positional noise."""
    cfg = make_cfg(a, ckpt)
    P = dict(X.PRESETS["full"]); P["noise"] = dict(scales=[4], Ts=[4, 16, 64], n_q=20000)
    jobs = {j["name"].rsplit("_x", 1)[0]: j for j in X.build_jobs(cfg, P, run_dir, False) if j["group"] == "noise"}
    out = [jobs["orig"], jobs["fast_SF"]]
    for flags in ("SFE", "SFEC", "SFECG"):
        s = dict(jobs["fast_SF"]["spec"], flags=flags, label="fast_" + flags, no_compile="C" not in flags,
                 out=jobs["fast_SF"]["spec"]["out"].replace("fast_SF", "fast_" + flags))
        out.append(dict(jobs["fast_SF"], name=f"fast_{flags}_x4", spec=s))
    return out


def summarise(run_dir):
    """One row per (part, tf32, setting, model, T): times, speed-ups with paired-bootstrap CI, PSNR / LPIPS, peak memory."""
    rows, rng = [], np.random.default_rng(0)
    for orig in sorted(glob.glob(os.path.join(run_dir, "*", "*", "*", "*", "main", "orig.json"))):
        d = os.path.dirname(orig)
        if not all(os.path.exists(os.path.join(d, k + ".json")) for k in ("sf", "fast")):
            continue
        part, tf32, setting, model = os.path.relpath(d, run_dir).split(os.sep)[:4]
        R_ = {k: sl.read_json(os.path.join(d, k + ".json"))["records"] for k in ("orig", "sf", "fast")}
        for T in sorted({r["T"] for r in R_["orig"]}):
            by = {k: {r["image"]: r for r in R_[k] if r["T"] == T and "time_s" in r and not r.get("oom")} for k in R_}
            ids = sorted(set(by["orig"]) & set(by["sf"]) & set(by["fast"]))
            if not ids:
                continue
            t = {k: np.array([by[k][i]["time_s"] for i in ids]) for k in by}
            idx = rng.integers(0, len(ids), (2000, len(ids)))
            row = dict(part=part, tf32=tf32, setting=setting, model=model, T=T, images=len(ids))
            for k in by:
                row[f"time_{k}_s"] = round(float(t[k].mean()), 4)
                allr = [by[k][i].get("time_all", []) for i in ids]
                if all(len(x) > 1 for x in allr):    # coefficient of variation over the repetitions, mean over images
                    row[f"cv_{k}"] = round(float(np.mean([np.std(x, ddof=1) / np.mean(x) for x in allr])), 4)
                for m in ("psnr", "lpips"):
                    row[f"{m}_{k}"] = round(float(np.mean([by[k][i][m] for i in ids])), 4)
                row[f"peak_mb_{k}"] = round(max(by[k][i]["peak_mb"] for i in ids))
            for k in ("sf", "fast"):
                row[f"speedup_{k}"] = round(float(t["orig"].sum() / t[k].sum()), 3)
                lo, hi = np.percentile(t["orig"][idx].sum(1) / t[k][idx].sum(1), [2.5, 97.5])
                row[f"speedup_{k}_lo"], row[f"speedup_{k}_hi"] = round(float(lo), 3), round(float(hi), 3)
                row[f"max_abs_dpsnr_{k}"] = round(max(abs(by[k][i]["psnr"] - by["orig"][i]["psnr"]) for i in ids), 5)
            rows.append(row)
    ex = {}
    for f in glob.glob(os.path.join(run_dir, "exact", "*", "*", "report", "noise_equivalence.csv")):
        tf32, model = os.path.relpath(f, run_dir).split(os.sep)[1], os.path.basename(os.path.dirname(os.path.dirname(f))).rsplit("_img", 1)[0]
        for r in csv.DictReader(open(f)):
            v = ex.setdefault((tf32, model, r["test"]), [0.0, 0.0, 0.0])
            for j, c in enumerate(("gen_max", "phase_fused_max", "rgb_max_8bit")):
                x = float(r[c] or "nan")
                v[j] = max(v[j], x) if x == x else v[j]
    if ex:
        out = os.path.join(run_dir, "units_exactness.csv")
        with open(out, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["tf32", "model", "config", "generator_max", "phase_max", "rgb_max_8bit"])
            for k, v in sorted(ex.items()):
                w.writerow(list(k) + [f"{v[0]:.2e}", f"{v[1]:.2e}", f"{v[2]:.4f}"])
        print(f"saved {out}")
    if rows:
        out = os.path.join(run_dir, "units_summary.csv")
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"saved {out} ({len(rows)} rows)")
        for r in rows:
            print(f"{r['part']:8s} {r['tf32']:7s} {r['setting']:9s} {r['model']:12s} T={r['T']:2d} n={r['images']:3d} "
                  f"orig {r['time_orig_s']:.3f}s  sf x{r['speedup_sf']:.2f}  fast x{r['speedup_fast']:.2f} "
                  f"[{r['speedup_fast_lo']:.2f}, {r['speedup_fast_hi']:.2f}]  dPSNR<= {r['max_abs_dpsnr_fast']:.4f}")
    else:
        print("no finished model found under", run_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "suite_config.yaml"))
    ap.add_argument("--model", nargs="*", default=None, help="NAME=CHECKPOINT (default: transformer=<checkpoint of the config>)")
    ap.add_argument("--part", nargs="*", default=["main"], choices=["main", "scales", "datasets", "exact"])
    ap.add_argument("--tf32", nargs="*", default=["default"], choices=["default", "off"], help="off = NVIDIA_TF32_OVERRIDE=0")
    ap.add_argument("--n", type=int, default=None, help="images (main: 100; scales: 20; datasets: all)")
    ap.add_argument("--Ts", nargs="*", type=int, default=None)
    ap.add_argument("--reps", type=int, default=1, help="timed repetitions per image (the median is reported; the spread goes to cv_*)")
    ap.add_argument("--scales", nargs="*", type=int, default=[2, 3, 6, 8, 12])
    ap.add_argument("--datasets", nargs="*", default=["div2k_x2", "div2k_x3", "bsd100", "urban100"])
    ap.add_argument("--orig-root", default=None, help="original-code repository (default: orig_root of the config); for feat_unfold checkpoints "
                    "use third_party/CQ-controllable-SR_featunfold (see tools/make_featunfold_baseline.sh)")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-only", default=None)
    a = ap.parse_args()
    if a.report_only:
        return summarise(a.report_only)
    cfg0 = yaml.safe_load(open(a.config))
    a.gpu = str(a.gpu if a.gpu is not None else cfg0.get("gpu", "0"))
    models = dict(m.split("=", 1) for m in a.model) if a.model else {"transformer": cfg0["paths"]["checkpoint"]}
    models = {k: sl.expand(v) for k, v in models.items()}
    missing = [f"{k}: {v}" for k, v in models.items() if not os.path.exists(v)]
    if missing and not a.dry_run:
        sys.exit("checkpoint not found:\n  " + "\n  ".join(missing))
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    run_id = a.run_id or f"units_{time.strftime('%Y%m%d_%H%M')}_gpu{a.gpu}"
    base = os.path.join(HERE, "results", run_id)

    todo = []   # (tf32 mode, job)
    for tf in a.tf32:
        for name, ckpt in models.items():
            if "main" in a.part:
                todo += [(tf, j) for j in main_jobs(a, name, ckpt, os.path.join(base, "main", tf, "x4", name), 4, a.n or 100, a.Ts or TS)]
            if "scales" in a.part:
                for s in a.scales:
                    todo += [(tf, j) for j in main_jobs(a, name, ckpt, os.path.join(base, "scales", tf, f"x{s}", name), s, a.n or 20, a.Ts or TS)]
            if "datasets" in a.part:
                for ds in a.datasets:
                    path, s = D.DATASETS[ds]
                    path = sl.expand(path)
                    n_img = len([f for f in os.listdir(path) if f.lower().endswith(".png")]) if os.path.isdir(path) else 0
                    if n_img == 0:
                        print(f"[skip] {ds}: no .png files in {path}"); continue
                    todo += [(tf, j) for j in main_jobs(a, name, ckpt, os.path.join(base, "datasets", tf, ds, name), s,
                                                        a.n or n_img, a.Ts or [4, 16, 64], data_root=path)]
    print(f"run {run_id}: {len(todo)} jobs + exact={'exact' in a.part}, gpu {a.gpu}")
    if a.dry_run:
        for tf, j in todo:
            s = j["spec"]; print(f"  [{tf:7s}] {os.path.relpath(s['out'], base):62s} scale={s['scale']} Ts={s['Ts']} n={s['n_images']}")
        return
    env = sl.env_info()
    sl.write_json(os.path.join(base, "env.json"), dict(env=env, models={k: dict(path=v, sha256=sl.sha256_file(v)) for k, v in models.items()},
                                                      git=sl.git_info(sl.REPO_ROOT), parts=a.part, tf32=a.tf32))

    def busy():
        out = subprocess.check_output(["nvidia-smi", "-i", a.gpu, "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
        return bool(out.strip())

    def run(job, tf, script="worker.py"):
        out = job["spec"]["out"]; sp = out[:-5] + ".spec.json"
        sl.write_json(sp, job["spec"])
        while busy():                                      # never share the GPU with another job
            print("GPU busy, waiting", flush=True); time.sleep(300)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu)
        env.pop("NVIDIA_TF32_OVERRIDE", None)
        if tf == "off":
            env["NVIDIA_TF32_OVERRIDE"] = "0"
        t0 = time.time()
        with open(out[:-5] + ".log", "w") as lf:
            rc = subprocess.run([sys.executable, os.path.join(HERE, script), job["cmd"], sp], stdout=lf,
                                stderr=subprocess.STDOUT, env=env).returncode
        print(f"{os.path.relpath(out, base)}: {'ok' if rc == 0 else 'FAILED rc=%d' % rc} in {time.time() - t0:.0f}s", flush=True)
        return rc != 0

    bad = 0
    for tf, j in todo:
        bad += run(j, tf)
    if "exact" in a.part:
        for tf in a.tf32:
            for name, ckpt in models.items():
                if name == "transformer":      # random positional noise: use run_extra.py (noise group) instead
                    continue
                for img in (0, 1, 2):
                    rd = os.path.join(base, "exact", tf, name + f"_img{img}")
                    for j in exact_jobs(a, name, ckpt, rd):
                        j["spec"].update(image=img, dump_dir=os.path.join(rd, "noise", "dump_x4"))
                        bad += run(j, tf, "worker_extra.py")
                    subprocess.run([sys.executable, os.path.join(HERE, "extra_report.py"), rd], stdout=subprocess.DEVNULL)
    print(f"done, {bad} failed", flush=True)
    summarise(base)


if __name__ == "__main__":
    main()

"""Render the README figures from the benchmark CSVs, the LoRA training log and the saved samples.

    python scripts/make_figures.py        # writes docs/figures/*.png and artifacts/summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from worldgen.conditioning import DepthEstimator, canny_edges  # noqa: E402
from worldgen.prompts import SCENE_CATEGORIES  # noqa: E402

from worldgen.benchmark import run_name  # noqa: E402
from worldgen.config import GenerationConfig  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "artifacts" / "benchmark"
DEFAULT = run_name(GenerationConfig(), "optimized", "canny+depth")
DEFAULT_BASE = run_name(GenerationConfig(), "base", "canny+depth")
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
summary: dict = {}


def load(name: str) -> pd.DataFrame | None:
    p = BENCH / name / "benchmark.csv"
    return pd.read_csv(p) if p.exists() else None


def gallery():
    """Layout sketch -> edges -> depth -> generation for six scenes."""
    run = BENCH / "prompt_styles" / DEFAULT
    if not run.exists():
        return
    cats = ["medieval_castle", "cyberpunk_street", "underwater_city", "floating_sky_islands", "volcanic_wasteland", "dwarven_mine"]
    cats = [c for c in cats if (run / f"{c}_00.png").exists()]
    depth = DepthEstimator(device="cpu")
    fig, axes = plt.subplots(len(cats), 4, figsize=(8, 2 * len(cats)))
    for r, cat in enumerate(cats):
        layout = Image.open(ROOT / "data" / "layouts" / f"{cat}_00.png").convert("RGB")
        panels = [layout, canny_edges(layout), depth(layout), Image.open(run / f"{cat}_00.png")]
        for c, img in enumerate(panels):
            axes[r, c].imshow(img)
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            for s in axes[r, c].spines.values():
                s.set_visible(False)
        axes[r, 0].set_ylabel(cat.replace("_", "\n"), rotation=0, ha="right", va="center", fontsize=8)
    for c, t in enumerate(["layout sketch", "Canny edges", "depth (Depth Anything)", "WorldGen output"]):
        axes[0, c].set_title(t, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "gallery.png")
    plt.close(fig)


def twelve_scenes():
    run = BENCH / "prompt_styles" / DEFAULT
    if not run.exists():
        return
    cats = list(SCENE_CATEGORIES)
    fig, axes = plt.subplots(3, 4, figsize=(9, 7))
    for ax, cat in zip(axes.ravel(), cats):
        p = run / f"{cat}_00.png"
        if p.exists():
            ax.imshow(Image.open(p))
        ax.set_title(cat.replace("_", " "), fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "twelve_scenes.png")
    plt.close(fig)


def prompt_styles():
    df = load("prompt_styles")
    if df is None:
        return
    g = df.groupby("prompt_style")[["clip_score_mean", "clip_score_std", "diversity", "edge_f1", "depth_corr"]].mean()
    summary["prompt_styles"] = g.to_dict(orient="index")
    if {"base", "optimized"} <= set(g.index):
        summary["prompt_styles"]["clip_gain"] = float(g.loc["optimized", "clip_score_mean"] / g.loc["base", "clip_score_mean"] - 1)
    fig, ax = plt.subplots(figsize=(4.2, 3))
    order = [s for s in ("base", "optimized") if s in g.index]
    ax.bar(order, g.loc[order, "clip_score_mean"], yerr=g.loc[order, "clip_score_std"], color=["#9aa5b1", "#2f6f9f"], capsize=4)
    for i, s in enumerate(order):
        ax.text(i, g.loc[s, "clip_score_mean"] + 0.3, f"{g.loc[s, 'clip_score_mean']:.1f}", ha="center")
    ax.set_ylabel("CLIPScore (ViT-B/32, x100)")
    ax.set_title("Prompt template: base vs optimized")
    ax.set_ylim(0, g["clip_score_mean"].max() * 1.25)
    fig.tight_layout()
    fig.savefig(FIG / "prompt_styles.png")
    plt.close(fig)

    # side by side example
    base_run = BENCH / "prompt_styles" / DEFAULT_BASE
    opt_run = BENCH / "prompt_styles" / DEFAULT
    cats = ["enchanted_forest", "sci_fi_space_station", "haunted_graveyard", "tropical_beach_cove"]
    if base_run.exists() and opt_run.exists():
        fig, axes = plt.subplots(2, len(cats), figsize=(2.2 * len(cats), 4.6))
        for c, cat in enumerate(cats):
            for r, run in enumerate((base_run, opt_run)):
                p = run / f"{cat}_00.png"
                if p.exists():
                    axes[r, c].imshow(Image.open(p))
                axes[r, c].axis("off")
            axes[0, c].set_title(cat.replace("_", " "), fontsize=8)
        axes[0, 0].text(-0.05, 0.5, "base prompt", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right")
        axes[1, 0].text(-0.05, 0.5, "optimized prompt", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right")
        fig.tight_layout()
        fig.savefig(FIG / "prompt_styles_examples.png")
        plt.close(fig)


def conditioning():
    df = load("modes")
    if df is None:
        return
    cols = [c for c in ("clip_score_mean", "diversity", "edge_f1", "depth_corr", "sec_per_image") if c in df]
    t = df.set_index("control_mode")[cols]
    summary["conditioning"] = t.to_dict(orient="index")
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3))
    modes = [m for m in ("none", "canny", "depth", "canny+depth") if m in t.index]
    axes[0].bar(modes, t.loc[modes, "edge_f1"], color="#2f6f9f")
    axes[0].set_title("Edge F1 vs conditioning edges")
    axes[0].set_ylim(0, 1)
    axes[1].bar(modes, t.loc[modes, "depth_corr"], color="#c0622b")
    axes[1].set_title("Depth correlation vs conditioning depth")
    axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=15)
    fig.suptitle("Structural consistency by control mode (12 scenes x 2 seeds)")
    fig.tight_layout()
    fig.savefig(FIG / "conditioning.png")
    plt.close(fig)

    run_of = {m: BENCH / "modes" / run_name(GenerationConfig(), "optimized", m) for m in modes}
    cat = "snowy_mountain_village"
    if all(r.exists() for r in run_of.values()):
        fig, axes = plt.subplots(1, len(modes) + 1, figsize=(2.2 * (len(modes) + 1), 2.5))
        axes[0].imshow(Image.open(ROOT / "data" / "layouts" / f"{cat}_00.png"))
        axes[0].set_title("layout", fontsize=8)
        for ax, m in zip(axes[1:], modes):
            ax.imshow(Image.open(run_of[m] / f"{cat}_00.png"))
            ax.set_title(m, fontsize=8)
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(FIG / "conditioning_examples.png")
        plt.close(fig)


def samplers():
    df = load("samplers")
    if df is None:
        return
    report_p = BENCH / "samplers" / "report.json"
    if report_p.exists():
        rep = json.loads(report_p.read_text())
        summary["samplers"] = {k: v for k, v in rep.get("latency", {}).items() if k != "table"}
    fig, ax = plt.subplots(figsize=(6.5, 4))
    markers = {15: "o", 25: "s", 50: "^"}
    for sch, g in df.groupby("scheduler"):
        g = g.sort_values("num_inference_steps")
        ax.plot(g["sec_per_image"], g["clip_score_mean"], "-", color="#bbb", lw=0.8, zorder=1)
        for _, r in g.iterrows():
            ax.scatter(r["sec_per_image"], r["clip_score_mean"], marker=markers.get(int(r["num_inference_steps"]), "o"), s=45, label=sch, zorder=2)
    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        seen.setdefault(l, h)
    ax.legend(seen.values(), seen.keys(), fontsize=7, title="scheduler", title_fontsize=7, loc="lower right")
    ax.set_xlabel("seconds per 512x512 image (M4 Pro, MPS, fp16, two ControlNets)")
    ax.set_ylabel("CLIPScore")
    ax.set_title("Latency vs alignment: circles 15 steps, squares 25, triangles 50")
    fig.tight_layout()
    fig.savefig(FIG / "samplers.png")
    plt.close(fig)


def lora():
    hist_p = ROOT / "artifacts" / "lora" / "train_summary.json"
    df = load("lora")
    if hist_p.exists():
        rec = json.loads(hist_p.read_text())
        summary["lora_train"] = rec["summary"]
        hist = pd.DataFrame(rec["history"])
        if not hist.empty:
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.plot(hist["step"], hist["loss"], color="#2f6f9f")
            ax.plot(hist["step"], hist["loss"].rolling(5, min_periods=1).mean(), color="#c0622b", lw=2, label="5-step mean")
            ax.set_xlabel("optimizer step")
            ax.set_ylabel("min-SNR weighted MSE")
            ax.set_title(f"LoRA training loss ({rec['summary']['params_trainable']/1e6:.2f}M of {rec['summary']['params_total']/1e6:.0f}M params trainable)")
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(FIG / "lora_loss.png")
            plt.close(fig)
    if df is not None:
        cols = [c for c in ("clip_score_mean", "diversity", "edge_f1", "depth_corr", "sec_per_image") if c in df]
        t = df.set_index("lora_scale")[cols]
        summary["lora_eval"] = {str(k): v for k, v in t.to_dict(orient="index").items()}
        runs = {s: BENCH / "lora" / n for s, n in zip(df["lora_scale"], df["run_name"])}
        cats = ["desert_ruins", "cyberpunk_street", "enchanted_forest"]
        fig, axes = plt.subplots(len(cats), len(runs), figsize=(2.3 * len(runs), 2.3 * len(cats)))
        for r, cat in enumerate(cats):
            for c, (s, run) in enumerate(sorted(runs.items())):
                p = run / f"{cat}_00.png"
                if p.exists():
                    axes[r, c].imshow(Image.open(p))
                axes[r, c].axis("off")
                if r == 0:
                    axes[r, c].set_title(f"LoRA scale {s:g}", fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "lora_scales.png")
        plt.close(fig)


def guidance():
    g = load("guidance")
    c = load("control_scale")
    out = {}
    if g is not None:
        out["guidance"] = g.set_index("guidance_scale")[["clip_score_mean", "edge_f1", "depth_corr"]].to_dict(orient="index")
    if c is not None:
        out["control_scale"] = c.set_index("controlnet_conditioning_scale")[["clip_score_mean", "edge_f1", "depth_corr"]].to_dict(orient="index")
    if out:
        summary["sweeps"] = {k: {str(kk): vv for kk, vv in v.items()} for k, v in out.items()}


if __name__ == "__main__":
    for fn in (gallery, twelve_scenes, prompt_styles, conditioning, samplers, lora, guidance):
        try:
            fn()
        except Exception as e:  # keep going: a missing phase should not block the other figures
            print(f"{fn.__name__}: skipped ({e})")
    runs_p = ROOT / "artifacts" / "mlflow_runs.csv"
    if runs_p.exists():
        summary["n_mlflow_runs"] = int(len(pd.read_csv(runs_p)))
    (ROOT / "artifacts" / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))

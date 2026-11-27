"""Command-line entry point: `worldgen <command>` (or `python -m worldgen`).

  download        fetch model weights
  layouts         write procedural layout sketches for every scene category
  generate        render every layout under a control mode and prompt style, with metadata
  evaluate        CLIPScore / diversity / structural consistency for a generated folder
  train           LoRA fine-tuning on a captioned image folder
  benchmark       MLflow sweep over schedulers, steps, guidance, control scale, LoRA scale and prompt style
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

from dataclasses import replace

from .config import CONTROL_MODES, GenerationConfig, LoRAConfig, TrainConfig
from .prompts import PROMPT_STYLES, SCENE_CATEGORIES, build_prompt, caption_for


def _category_of(path: Path) -> str:
    return path.stem.rsplit("_", 1)[0]


def cmd_download(args):
    from .download import download

    download(args.only)


def cmd_layouts(args):
    from .data import make_layouts

    paths = make_layouts(args.out, per_category=args.per_category, size=args.size, seed=args.seed)
    print(f"wrote {len(paths)} layouts to {args.out}")


def _load_pipe(args):
    from .pipeline import WorldGenPipeline

    pipe = WorldGenPipeline(device=args.device, dtype=args.dtype)
    if getattr(args, "lora", None):
        pipe.load_lora(args.lora)
    return pipe


def _cases(layout_dir: Path, modes: list[str], size: int):
    from .benchmark import BenchmarkCase
    from .conditioning import canny_edges, default_depth_estimator, resize_square

    need_depth = any("depth" in m for m in modes)
    need_canny = any("canny" in m for m in modes)
    est = default_depth_estimator() if need_depth else None
    cases = []
    for p in sorted(layout_dir.glob("*.png")):
        img = resize_square(Image.open(p).convert("RGB"), size)
        cases.append(
            BenchmarkCase(
                category=_category_of(p),
                layout=img,
                canny=canny_edges(img) if need_canny else None,
                depth=est(img) if need_depth else None,
            )
        )
    return cases


def cmd_generate(args):
    from .conditioning import save_images

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = _cases(Path(args.layouts), [args.mode], args.size)
    pipe = _load_pipe(args)
    cfg = GenerationConfig(
        scheduler=args.scheduler, num_inference_steps=args.steps, guidance_scale=args.guidance,
        width=args.size, height=args.size, controlnet_conditioning_scale=args.control_scale,
        control_guidance_end=args.control_end, canny_scale=args.canny_scale, lora_scale=args.lora_scale, seed=args.seed,
    )
    meta_path = out / "metadata.jsonl"
    with meta_path.open("a") as meta:
        for i, case in enumerate(cases):
            prompt = build_prompt(case.category, args.style)
            res = pipe.generate(prompt.text, cfg=replace(cfg, seed=cfg.seed + i), negative_prompt=prompt.negative,
                                control_images=case.control_images(args.mode) or None, control_mode=args.mode, num_images=args.n)
            stem = f"{case.category}_{args.mode}_{args.style}_seed{cfg.seed + i}"
            paths = save_images(res.images, out, stem)
            ctrl_paths = []
            for j, c in enumerate(case.control_images(args.mode)):
                cp = out / "control" / f"{stem}_ctrl{j}.png"
                cp.parent.mkdir(exist_ok=True)
                c.save(cp)
                ctrl_paths.append(str(cp.relative_to(out)))
            for p in paths:
                meta.write(json.dumps({
                    "file": p.name, "category": case.category, "style": args.style, "mode": args.mode,
                    "prompt": prompt.text, "negative": prompt.negative, "control": ctrl_paths,
                    "sec_per_image": res.seconds_per_image, **cfg.to_dict(),
                }) + "\n")
            print(f"{case.category:26s} {res.seconds_per_image:6.1f}s/img  -> {paths[0].name}", flush=True)


def cmd_evaluate(args):
    from .conditioning import default_depth_estimator
    from .evaluation import CLIPScorer, evaluate_set

    folder = Path(args.generated)
    rows = [json.loads(l) for l in (folder / "metadata.jsonl").read_text().splitlines() if l.strip()]
    if args.style:
        rows = [r for r in rows if r["style"] == args.style]
    if args.mode:
        rows = [r for r in rows if r["mode"] == args.mode]
    images = [Image.open(folder / r["file"]).convert("RGB") for r in rows]
    prompts = [r["prompt"] for r in rows]
    edges = depths = None
    if rows and "canny" in rows[0]["mode"]:
        edges = [Image.open(folder / r["control"][0]) for r in rows]
    if rows and "depth" in rows[0]["mode"]:
        idx = 1 if "canny" in rows[0]["mode"] else 0
        depths = [Image.open(folder / r["control"][idx]) for r in rows]
    scorer = CLIPScorer()
    summary = evaluate_set(images, prompts, scorer.image_embeds, scorer.text_embeds, condition_edges=edges,
                           condition_depths=depths, depth_estimator=default_depth_estimator() if depths else None,
                           reference_texts=[caption_for(r["category"]) for r in rows])
    result = {**summary.as_dict(), "sec_per_image_mean": sum(r["sec_per_image"] for r in rows) / len(rows), "folder": str(folder),
              "style": args.style, "mode": args.mode}
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))


def cmd_train(args):
    from .train import train_lora

    cfg = TrainConfig(
        data_dir=args.data, output_dir=args.out, resolution=args.resolution, batch_size=args.batch_size,
        gradient_accumulation=args.grad_accum, max_steps=args.steps, learning_rate=args.lr,
        snr_gamma=None if args.no_min_snr else args.snr_gamma, gradient_checkpointing=not args.no_checkpointing,
        seed=args.seed, log_every=args.log_every, save_every=args.save_every, mlflow_experiment=args.experiment,
        lora=LoRAConfig(rank=args.rank, alpha=args.alpha, dropout=args.dropout, preset=args.preset),
    )
    result = train_lora(cfg, log_mlflow=not args.no_mlflow)
    print(json.dumps(result["summary"], indent=2))
    Path(args.out, "train_summary.json").write_text(json.dumps(result, indent=2))


def cmd_benchmark(args):
    from .benchmark import config_grid, prompt_style_gain, run_benchmark, summarize, write_json
    from .conditioning import default_depth_estimator
    from .evaluation import CLIPScorer

    cases = _cases(Path(args.layouts), args.modes, args.size)
    if args.categories:
        cases = [c for c in cases if c.category in args.categories]
    pipe = _load_pipe(args)
    scorer = CLIPScorer()
    configs = config_grid(args.schedulers, args.steps, args.guidance, args.control_scales, args.lora_scales,
                          base=GenerationConfig(width=args.size, height=args.size, seed=args.seed), control_ends=args.control_ends,
                          canny_scales=args.canny_scales)
    print(f"{len(configs)} configs x {len(args.styles)} styles x {len(args.modes)} modes x {len(cases)} cases")
    df = run_benchmark(pipe, cases, configs, scorer.image_embeds, scorer.text_embeds, styles=args.styles, control_modes=args.modes,
                       images_per_case=args.n, depth_estimator=default_depth_estimator() if any("depth" in m for m in args.modes) else None,
                       tracking_uri=args.tracking_uri, experiment=args.experiment, out_dir=args.out)
    report = {"n_runs": len(df), "prompt_styles": prompt_style_gain(df) if len(args.styles) > 1 else {}}
    if args.baseline and args.baseline in set(df["run_name"]):
        report["latency"] = summarize(df, args.baseline, quality_tolerance=args.quality_tolerance)
    write_json(report, Path(args.out) / "report.json")
    print(df[["run_name", "sec_per_image", "clip_score_mean", "diversity"] + [c for c in ("edge_f1", "depth_corr") if c in df]].to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="worldgen", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("download", help="fetch model weights")
    d.add_argument("--only", nargs="*")
    d.set_defaults(func=cmd_download)

    l = sub.add_parser("layouts", help="write procedural layout sketches")
    l.add_argument("--out", default="data/layouts")
    l.add_argument("--per-category", type=int, default=1)
    l.add_argument("--size", type=int, default=512)
    l.add_argument("--seed", type=int, default=0)
    l.set_defaults(func=cmd_layouts)

    def model_args(sp):
        sp.add_argument("--device", default="auto")
        sp.add_argument("--dtype", default="auto", choices=["auto", "float16", "float32", "bfloat16"])
        sp.add_argument("--lora", default=None, help="directory with pytorch_lora_weights.safetensors")
        sp.add_argument("--size", type=int, default=512)
        sp.add_argument("--seed", type=int, default=0)

    g = sub.add_parser("generate", help="render layouts")
    model_args(g)
    g.add_argument("--layouts", default="data/layouts")
    g.add_argument("--out", default="data/generated")
    g.add_argument("--mode", default="canny", choices=CONTROL_MODES)
    g.add_argument("--style", default="optimized", choices=sorted(PROMPT_STYLES))
    g.add_argument("--scheduler", default="dpmpp_2m")
    g.add_argument("--steps", type=int, default=25)
    g.add_argument("--guidance", type=float, default=7.0)
    g.add_argument("--control-scale", type=float, default=GenerationConfig.controlnet_conditioning_scale)
    g.add_argument("--control-end", type=float, default=GenerationConfig.control_guidance_end)
    g.add_argument("--canny-scale", type=float, default=None)
    g.add_argument("--lora-scale", type=float, default=0.0)
    g.add_argument("--n", type=int, default=1, help="images per layout")
    g.set_defaults(func=cmd_generate)

    e = sub.add_parser("evaluate", help="score a generated folder")
    e.add_argument("--generated", default="data/generated")
    e.add_argument("--style", default=None)
    e.add_argument("--mode", default=None)
    e.add_argument("--out", default=None)
    e.set_defaults(func=cmd_evaluate)

    t = sub.add_parser("train", help="LoRA fine-tuning")
    t.add_argument("--data", default="data/train")
    t.add_argument("--out", default="artifacts/lora")
    t.add_argument("--resolution", type=int, default=512)
    t.add_argument("--batch-size", type=int, default=1)
    t.add_argument("--grad-accum", type=int, default=4)
    t.add_argument("--steps", type=int, default=1000)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--rank", type=int, default=8)
    t.add_argument("--alpha", type=int, default=16)
    t.add_argument("--dropout", type=float, default=0.0)
    t.add_argument("--preset", default="attention", choices=["attention", "attention+ff"])
    t.add_argument("--snr-gamma", type=float, default=5.0)
    t.add_argument("--no-min-snr", action="store_true")
    t.add_argument("--no-checkpointing", action="store_true")
    t.add_argument("--no-mlflow", action="store_true")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--log-every", type=int, default=10)
    t.add_argument("--save-every", type=int, default=250)
    t.add_argument("--experiment", default="worldgen-lora")
    t.set_defaults(func=cmd_train)

    b = sub.add_parser("benchmark", help="MLflow sweep")
    model_args(b)
    b.add_argument("--layouts", default="data/layouts")
    b.add_argument("--categories", nargs="*", default=None, choices=sorted(SCENE_CATEGORIES))
    b.add_argument("--out", default="artifacts/benchmark")
    b.add_argument("--modes", nargs="+", default=["canny"], choices=CONTROL_MODES)
    b.add_argument("--styles", nargs="+", default=["optimized"], choices=sorted(PROMPT_STYLES))
    b.add_argument("--schedulers", nargs="+", default=["dpmpp_2m"])
    b.add_argument("--steps", nargs="+", type=int, default=[25])
    b.add_argument("--guidance", nargs="+", type=float, default=[7.0])
    b.add_argument("--control-scales", nargs="+", type=float, default=[GenerationConfig.controlnet_conditioning_scale])
    b.add_argument("--control-ends", nargs="+", type=float, default=None, help="control_guidance_end values (fraction of steps the ControlNets steer)")
    b.add_argument("--canny-scales", nargs="+", type=float, default=None, help="edge-ControlNet weights to try (default: same as the depth one)")
    b.add_argument("--lora-scales", nargs="+", type=float, default=[0.0])
    b.add_argument("--n", type=int, default=1)
    b.add_argument("--baseline", default=None, help="run_name to compare against (see benchmark.run_name)")
    b.add_argument("--quality-tolerance", type=float, default=0.5)
    b.add_argument("--tracking-uri", default=None)
    b.add_argument("--experiment", default="worldgen-benchmark")
    b.set_defaults(func=cmd_benchmark)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    t0 = time.perf_counter()
    args.func(args)
    print(f"done in {time.perf_counter() - t0:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()

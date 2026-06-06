#!/usr/bin/env python3
"""
Entry point for SFT fine-tuning experiments. SFT only — GRPO removed.

Usage:
    python run_finetune.py --type sft --exp exp_001
    python run_finetune.py --type sft --exp exp_001 --gpus 0,1,2,3   # 4 GPUs, 4 procs
    python run_finetune.py --type sft --exp exp_001 --num-processes 4
    python run_finetune.py --type sft --exp exp_001 --dry-run
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path


def find_exp_dir(exp_id: str) -> Path:
    root = Path(__file__).parent
    matches = sorted(root.glob(f"experiments/{exp_id}*/"))
    if not matches:
        raise FileNotFoundError(
            f"No experiment folder matching 'experiments/{exp_id}*/'\n"
            f"Available: {[p.name for p in sorted(root.glob('experiments/exp_*/'))[:5]]}"
        )
    if len(matches) > 1:
        raise ValueError(f"Ambiguous match for '{exp_id}': {[m.name for m in matches]}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description="Launch fine-tuning via accelerate")
    parser.add_argument("--type", choices=["sft"], required=True,
                        help="Training method (SFT only — GRPO removed)")
    parser.add_argument("--exp", required=True,
                        help="Experiment prefix, e.g. exp_005")
    parser.add_argument("--num-processes", type=int, default=None,
                        help="Override num_processes (default: number of --gpus, else fsdp.yaml)")
    parser.add_argument("--gpus", "-g", default=None,
                        help="Comma-separated GPU ids to use, e.g. 0,1,2,3. Sets "
                             "CUDA_VISIBLE_DEVICES; num_processes defaults to the count.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print command without executing")
    args = parser.parse_args()

    root = Path(__file__).parent
    exp_dir = find_exp_dir(args.exp)
    fsdp_config = root / "finetune" / args.type / "fsdp.yaml"
    train_script = root / "finetune" / args.type / "train.py"

    for path, label in [(fsdp_config, "fsdp.yaml"), (train_script, "train.py")]:
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}")

    # GPU selection: restrict visible GPUs and, unless overridden, run one process
    # per visible GPU (FSDP shards the model across them — the way to beat OOM).
    env = os.environ.copy()
    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()] if args.gpus else []
    if gpu_list:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_list)
    num_processes = args.num_processes or (len(gpu_list) if gpu_list else None)

    cmd = [sys.executable, "-m", "accelerate.commands.launch",
           "--config_file", str(fsdp_config)]

    if num_processes:
        cmd += ["--num_processes", str(num_processes)]

    cmd += [str(train_script), "--exp", str(exp_dir)]

    print(f"Experiment  : {exp_dir.name}")
    print(f"Method      : {args.type.upper()}")
    print(f"FSDP config : finetune/{args.type}/fsdp.yaml")
    if gpu_list:
        print(f"GPUs        : {env['CUDA_VISIBLE_DEVICES']}")
    if num_processes:
        print(f"Num procs   : {num_processes}")
    print(f"Command     : {' '.join(cmd)}\n")

    if args.dry_run:
        return

    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()

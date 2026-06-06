import logging
import os
import sys
from pathlib import Path

import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import StateDictType, FullStateDictConfig

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

from utils.config import merge_configs  # noqa: E402


def setup_env():
    """NCCL/CUDA environment hardening for multi-GPU training."""
    os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    # Cluster has no NVLink — P2P causes deadlocks/timeouts without it.
    os.environ["NCCL_P2P_DISABLE"] = "1"
    os.environ["NCCL_IB_DISABLE"] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def load_experiment_config(exp_dir: Path, method: str) -> dict:
    """
    Three-layer config merge (each layer overrides the previous):
      1. finetune/base_config.yaml        — common defaults
      2. finetune/{method}/config.yaml    — method-specific defaults (sft / grpo)
      3. {exp_dir}/training.yaml          — experiment overrides
    """
    finetune_root = REPO_ROOT / "finetune"
    cfg = merge_configs(
        finetune_root / "base_config.yaml",
        finetune_root / method / "config.yaml",
    )
    return merge_configs(cfg, exp_dir / "training.yaml")


def get_model_size(model_id: str) -> str:
    """Infer model size string from HuggingFace model ID, e.g. '7B'."""
    for size in ["1.5B", "3B", "7B", "9B", "32B"]:
        if size in model_id:
            return size
    raise ValueError(f"Cannot infer model size from model_id: {model_id!r}")


def calculate_grad_accumulation(target_global: int, per_device: int, num_devices: int) -> int:
    return max(target_global // (per_device * num_devices), 1)


def save_model_fsdp(trainer, model, accelerator, output_dir: str, tokenizer):
    """
    FSDP-safe model save: all ranks join the All-Gather, only rank 0 writes to disk.
    Call after accelerator.wait_for_everyone().
    """
    logger = logging.getLogger(__name__)
    logger.info("Consolidating FSDP shards and saving model...")
    save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
        trainer.save_model(output_dir)
    if accelerator.is_main_process:
        tokenizer.save_pretrained(output_dir)
        logger.info(f"Model saved to: {output_dir}")

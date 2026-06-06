import argparse
import logging
import sys
from datetime import timedelta
from pathlib import Path

# Put THIS repo's root at the front of sys.path BEFORE importing any of its own
# packages, so the appliedml `finetune`/`utils`/`tokenization` packages win over a
# same-named package elsewhere on the path (e.g. the cluster venv lives under another
# project named `fine-tuning-llms` that also ships a `finetune` package — without this
# line, `from finetune.utils import REPO_ROOT` imports THAT one and every relative data
# path resolves against the wrong repo root).
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from accelerate import Accelerator, InitProcessGroupKwargs
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from finetune.utils import (
    REPO_ROOT,
    calculate_grad_accumulation,
    get_model_size,
    load_experiment_config,
    save_model_fsdp,
    setup_env,
)

setup_env()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def to_prompt_completion(example):
    """Split a chat example into TRL prompt-completion format.

    The JSONL stores ``{"messages": [user, assistant]}``. By handing TRL a
    ``prompt`` (everything up to the assistant turn) and a ``completion`` (the
    assistant turn) separately, SFTTrainer masks the prompt tokens and computes
    the loss only on the completion when ``completion_only_loss`` is enabled.
    """
    messages = example["messages"]
    return {"prompt": messages[:-1], "completion": [messages[-1]]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, required=True,
                        help="Path to experiment directory")
    args = parser.parse_args()

    exp_dir = Path(args.exp)
    timeout_kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=7200))
    accelerator = Accelerator(kwargs_handlers=[timeout_kwargs])

    if not accelerator.is_main_process:
        logger.setLevel(logging.WARNING)

    cfg = load_experiment_config(exp_dir, method="sft")
    t = cfg["training"]

    model_id = cfg["model_id"]
    model_size = get_model_size(model_id)
    hw = cfg["hardware"][model_size]
    per_device_bs = hw["per_device_train_batch_size"]
    per_device_eval_bs = hw["per_device_eval_batch_size"]
    grad_accum = calculate_grad_accumulation(
        t["target_global_batch_size"], per_device_bs, accelerator.num_processes
    )

    output_dir = str(REPO_ROOT / cfg["experiment"]["output_root"] / exp_dir.name)

    if accelerator.is_main_process:
        logger.info("--- SFT TRAINING ---")
        logger.info(f"Experiment  : {exp_dir.name}")
        logger.info(f"Model       : {model_id}")
        logger.info(f"Output      : {output_dir}")
        logger.info(f"Context     : {cfg['experiment']['max_seq_length']}")
        logger.info(f"GPUs: {accelerator.num_processes} | Per-device batch: {per_device_bs} | Grad accum: {grad_accum}")

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    with accelerator.main_process_first():
        data_files = {
            "train": str(REPO_ROOT / cfg["data"]["train"]),
            "validation": str(REPO_ROOT / cfg["data"]["val"]),
        }
        dataset = load_dataset("json", data_files=data_files)
        train_ds = dataset["train"].map(
            to_prompt_completion, remove_columns=dataset["train"].column_names
        )
        eval_ds = dataset["validation"].map(
            to_prompt_completion, remove_columns=dataset["validation"].column_names
        )

    lc = cfg["lora"]
    peft_config = LoraConfig(
        r=lc["r"],
        lora_alpha=lc["lora_alpha"],
        lora_dropout=lc["lora_dropout"],
        bias=lc["bias"],
        task_type=lc["task_type"],
        target_modules=lc["target_modules"],
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        low_cpu_mem_usage=True,
        device_map=None,
    )

    training_args = SFTConfig(
        output_dir=output_dir,
        run_name=exp_dir.name,
        report_to=t["report_to"],
        num_train_epochs=t["num_epochs"],
        per_device_train_batch_size=per_device_bs,
        per_device_eval_batch_size=per_device_eval_bs,
        gradient_accumulation_steps=grad_accum,
        learning_rate=t["learning_rate"],
        lr_scheduler_type=t.get("lr_scheduler", "cosine"),
        warmup_ratio=t.get("warmup_ratio", 0.05),
        max_grad_norm=t.get("max_grad_norm", 1.0),
        weight_decay=t.get("weight_decay", 0.01),
        logging_steps=t["logging_steps"],
        eval_strategy=t["eval_strategy"],
        save_strategy=t["save_strategy"],
        save_total_limit=t["save_total_limit"],
        bf16=t["bf16"],
        bf16_full_eval=t.get("bf16_full_eval", True),
        optim=t.get("optim", "adamw_torch_fused"),
        dataloader_num_workers=t.get("dataloader_num_workers", 4),
        packing=t["packing"],
        completion_only_loss=t.get("completion_only_loss", True),
        load_best_model_at_end=t.get("load_best_model_at_end", True),
        metric_for_best_model=t.get("metric_for_best_model", "eval_loss"),
        greater_is_better=t.get("greater_is_better", False),
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        ddp_timeout=5400,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=cfg["experiment"]["max_seq_length"],
        seed=cfg["experiment"]["seed"],
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainer.train()
    accelerator.wait_for_everyone()
    save_model_fsdp(trainer, trainer.model, accelerator, output_dir, tokenizer)


if __name__ == "__main__":
    main()

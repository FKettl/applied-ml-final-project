#!/usr/bin/env python3
"""
run_experiment.py — Molecular property prediction evaluation runner.

Each experiment lives in its own folder with three config files (tokenization, training,
evaluation). This script loads all three, runs inference, computes regression metrics
(RMSE, MAE, R²), saves results, and appends a row to the shared tracking.xlsx spreadsheet.

Usage:
    python experiments/run_experiment.py experiments/exp_001_esol_canonical/
    python experiments/run_experiment.py experiments/exp_001_esol_canonical/ --dry-run
    python experiments/run_experiment.py experiments/exp_001_esol_canonical/ --limit 20
    python experiments/run_experiment.py experiments/exp_001_esol_canonical/ --notes "baseline run"
"""

import sys
import argparse
import json
import re
import gc
from math import sqrt
from pathlib import Path
from datetime import datetime

# Make repo root importable regardless of working directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed, BitsAndBytesConfig
from peft import PeftModel
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment
from openpyxl.utils import get_column_letter

from utils.config import merge_configs


# ==============================================================================
# CONFIG LOADING
# ==============================================================================

def load_configs(exp_dir: Path) -> dict:
    """
    Load all three experiment configs using base_configs as defaults.
    Each config is a deep merge of base_configs/{name}.yaml + exp_dir/{name}.yaml.
    Experiments only need to specify keys that differ from the base.
    """
    base_dir = Path(__file__).parent / "base_configs"
    cfg = {}
    for name in ("tokenization", "training", "evaluation"):
        base_path = base_dir / f"{name}.yaml"
        override_path = exp_dir / f"{name}.yaml"
        if not base_path.exists() and not override_path.exists():
            raise FileNotFoundError(
                f"Missing config '{name}.yaml' — not found in base_configs/ or {exp_dir.name}/"
            )
        cfg[name] = merge_configs(base_path, override_path)
    return cfg


# ==============================================================================
# MODEL LOADING
# ==============================================================================

def load_model(cfg: dict):
    """
    Load Qwen model + tokenizer. Applies LoRA checkpoint if method == 'sft' and
    checkpoint_path is set. Supports optional 4-bit quantization via BitsAndBytesConfig.

    Returns (model, tokenizer).
    """
    train_cfg = cfg["training"]
    eval_cfg = cfg["evaluation"]
    model_id = train_cfg["model_id"]
    method = train_cfg.get("method", "base")
    ckpt = train_cfg.get("checkpoint_path")
    quant_cfg = train_cfg.get("quantization")
    device = eval_cfg["inference"]["device"]

    print(f"[+] Loading model: {model_id}  method={method}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = None
    if quant_cfg:
        import bitsandbytes  # noqa: F401 — raises ImportError early if missing
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=quant_cfg.get("load_in_4bit", True),
            bnb_4bit_use_double_quant=quant_cfg.get("bnb_4bit_use_double_quant", True),
            bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map=device,
        quantization_config=bnb_config,
        attn_implementation="flash_attention_2",
        trust_remote_code=True,
    )

    if method == "sft" and ckpt:
        print(f"    -> Applying LoRA from: {ckpt}")
        model = PeftModel.from_pretrained(model, ckpt)
        model = model.merge_and_unload()
    elif method == "sft" and not ckpt:
        print("    [!] WARNING: method is sft but checkpoint_path is null — using base weights")

    model.eval()
    return model, tokenizer


# ==============================================================================
# PROMPT BUILDING
# ==============================================================================

_PROPERTY_DESCRIPTIONS = {
    "esol": "aqueous solubility (logS, measured in log mol/L)",
    "lipo": "lipophilicity (logD at pH 7.4)",
}

_FORMAT_DESCRIPTIONS = {
    "canonical": "canonical SMILES",
    "tokensmiles": "TokenSMILES (grammar-driven standardization, Gonzalez-Ortiz et al. 2026)",
    "selfies": "SELFIES (Self-Referencing Embedded Strings)",
}

_PROMPT_TEMPLATE = (
    "You are an expert chemist. Predict the {property_description} of the following molecule.\n\n"
    "Format: {format_description}\n"
    "Molecule: {representation}\n"
    "{descriptors}"
    "Respond with only a single decimal number. No units, no explanation."
)


def build_prompt(smiles: str, tokenization_type: str, dataset: str) -> str:
    """
    Build user message for a single molecule. Applies the specified tokenization,
    computes RDKit descriptors, and formats the prompt.

    Args:
        smiles: Raw SMILES string.
        tokenization_type: One of "canonical", "tokensmiles", "selfies".
        dataset: One of "esol", "lipo".

    Returns:
        User message string ready for apply_chat_template.
    """
    from tokenization import tokenize
    from utils.descriptors import compute_descriptors, descriptors_to_text

    representation = tokenize(smiles, tokenization_type)
    property_description = _PROPERTY_DESCRIPTIONS.get(
        dataset, f"molecular property for dataset '{dataset}'"
    )
    format_description = _FORMAT_DESCRIPTIONS.get(
        tokenization_type, tokenization_type
    )
    desc = compute_descriptors(smiles)
    descriptors_block = (descriptors_to_text(desc) + "\n") if desc else "\n"
    return _PROMPT_TEMPLATE.format(
        property_description=property_description,
        format_description=format_description,
        representation=representation,
        descriptors=descriptors_block,
    )


# ==============================================================================
# OUTPUT PARSING
# ==============================================================================

def parse_float(text: str):
    """
    Extract first float from generated text.

    Returns float on success, None if no match.
    """
    m = re.search(r"-?\d+\.?\d*", text.strip())
    return float(m.group()) if m else None


# ==============================================================================
# INFERENCE
# ==============================================================================

def run_inference(model, tokenizer, df_test: pd.DataFrame, cfg: dict) -> list:
    """
    Batched inference over the test set.

    Returns list of (true_val, pred_val, raw_text, smiles, prompt, parse_ok).
    pred_val is NaN when parse_float fails; parse_ok flags whether the model's
    output contained a parseable number (False -> the prediction was a failure).
    """
    eval_cfg = cfg["evaluation"]
    train_cfg = cfg["training"]
    tok_cfg = cfg["tokenization"]

    batch_size = eval_cfg["inference"]["batch_size"]
    max_new_tokens = eval_cfg["inference"]["max_new_tokens"]
    max_seq_len = train_cfg["hyperparams"]["max_seq_length"]
    device = eval_cfg["inference"]["device"]

    tokenization_type = tok_cfg["tokenization_type"]
    dataset = tok_cfg["dataset"]
    smiles_col = eval_cfg["data"]["smiles_col"]
    target_col = eval_cfg["data"]["target_col"]

    smiles_list = df_test[smiles_col].tolist()
    targets = df_test[target_col].tolist()

    results = []
    for i in tqdm(range(0, len(smiles_list), batch_size), desc="Inference"):
        batch_smiles = smiles_list[i:i + batch_size]
        batch_targets = targets[i:i + batch_size]

        prompts = [build_prompt(s, tokenization_type, dataset) for s in batch_smiles]

        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in prompts
        ]

        inputs = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_len,
        ).to(device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        for j, (inp_ids, out_ids) in enumerate(zip(inputs.input_ids, output_ids)):
            new_tokens = out_ids[len(inp_ids):]
            raw = tokenizer.decode(new_tokens, skip_special_tokens=True)
            pred = parse_float(raw)
            true_val = float(batch_targets[j])
            parse_ok = pred is not None
            pred_val = pred if parse_ok else float("nan")
            results.append((true_val, pred_val, raw, batch_smiles[j], prompts[j], parse_ok))

    return results


# ==============================================================================
# METRICS
# ==============================================================================

def compute_metrics(predictions: list, impute_value: float | None = None) -> dict:
    """
    Compute RMSE, MAE, R² from prediction tuples (true_val, pred_val, ...).

    A model that fails to emit a parseable number is still a wrong prediction, so
    dropping those rows would score each condition on a *different* subset and bias
    the comparison in favour of models that fail more often (typically zero-shot).
    Instead, when ``impute_value`` is given (the training-set target mean), failed
    predictions are replaced by it and metrics are computed over the FULL test set.
    ``n_failed`` is always reported so the imputation rate is transparent.

    If ``impute_value`` is None, the legacy behaviour is used (failures dropped).

    Returns dict with rmse, mae, r2, n_samples, n_failed, impute_value.
    """
    import math

    n_samples = len(predictions)
    raw_true = [rec[0] for rec in predictions]
    raw_pred = [rec[1] for rec in predictions]
    n_failed = sum(1 for p in raw_pred if math.isnan(p))

    if impute_value is not None:
        # Score every molecule; failures take the (train-mean) fallback prediction.
        y_true = raw_true
        y_pred = [impute_value if math.isnan(p) else p for p in raw_pred]
    else:
        pairs = [(t, p) for t, p in zip(raw_true, raw_pred) if not math.isnan(p)]
        y_true = [t for t, _ in pairs]
        y_pred = [p for _, p in pairs]

    if not y_true:
        return {
            "rmse": None, "mae": None, "r2": None,
            "n_samples": n_samples, "n_failed": n_failed,
            "impute_value": impute_value,
        }

    mse = mean_squared_error(y_true, y_pred)
    return {
        "rmse": round(sqrt(mse), 4),
        "mae": round(mean_absolute_error(y_true, y_pred), 4),
        "r2": round(r2_score(y_true, y_pred), 4),
        "n_samples": n_samples,
        "n_failed": n_failed,
        "impute_value": round(float(impute_value), 4) if impute_value is not None else None,
    }


# ==============================================================================
# TRACKING SPREADSHEET
# ==============================================================================

_TRACKING_HEADERS = [
    "ID", "Name", "Dataset", "Tokenization", "Split Type",
    "Model", "Method", "Checkpoint", "LoRA r",
    "RMSE", "MAE", "R2", "N Samples", "N Failed",
    "Date Run", "Notes",
]

_HEADER_FILL = PatternFill("solid", fgColor="1F4E79")
_HEADER_FONT = Font(color="FFFFFF", bold=True, size=10)
_ALT_FILL = PatternFill("solid", fgColor="D6E4F7")


def _init_tracking(xlsx_path: Path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws.append(_TRACKING_HEADERS)
    for col, _ in enumerate(_TRACKING_HEADERS, 1):
        cell = ws.cell(row=1, column=col)
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
        cell.alignment = Alignment(horizontal="center", wrap_text=True)
    ws.row_dimensions[1].height = 30
    ws.freeze_panes = "A2"

    for ws_sheet in [ws]:
        for col in ws_sheet.columns:
            max_len = max((len(str(c.value or "")) for c in col), default=10)
            ws_sheet.column_dimensions[get_column_letter(col[0].column)].width = min(max_len + 4, 50)

    wb.save(xlsx_path)
    print(f"[+] Created tracking spreadsheet: {xlsx_path}")


def update_tracking(xlsx_path: Path, exp_id: str, exp_name: str,
                    cfg: dict, metrics: dict, notes: str = ""):
    """Append a results row to the tracking spreadsheet, creating it if needed."""
    if not xlsx_path.exists():
        _init_tracking(xlsx_path)

    wb = openpyxl.load_workbook(xlsx_path)
    ws = wb["Summary"]

    train_cfg = cfg["training"]
    tok_cfg = cfg["tokenization"]

    lora_r = train_cfg.get("lora", {}).get("r", "-")
    ckpt = train_cfg.get("checkpoint_path") or ""

    row = [
        exp_id,
        exp_name,
        tok_cfg.get("dataset", ""),
        tok_cfg.get("tokenization_type", ""),
        tok_cfg.get("split_type", ""),
        train_cfg.get("model_id", ""),
        train_cfg.get("method", ""),
        ckpt,
        lora_r,
        metrics.get("rmse"),
        metrics.get("mae"),
        metrics.get("r2"),
        metrics.get("n_samples"),
        metrics.get("n_failed"),
        datetime.now().strftime("%Y-%m-%d %H:%M"),
        notes,
    ]

    next_row = ws.max_row + 1
    ws.append(row)

    if next_row % 2 == 0:
        for col in range(1, len(_TRACKING_HEADERS) + 1):
            ws.cell(row=next_row, column=col).fill = _ALT_FILL

    wb.save(xlsx_path)
    print(f"[+] Appended results to {xlsx_path} (row {next_row})")


# ==============================================================================
# MAIN
# ==============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Run a single molecular property prediction experiment"
    )
    p.add_argument(
        "exp_dir",
        help="Path to the experiment folder (e.g. experiments/exp_001_esol_canonical/)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Build one tokenized prompt and exit without running inference",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only N test samples (for debugging)",
    )
    p.add_argument(
        "--notes",
        default="",
        help="Notes to append to the tracking spreadsheet",
    )
    return p.parse_args()


def main():
    args = parse_args()
    exp_dir = Path(args.exp_dir).resolve()
    if not exp_dir.is_dir():
        raise SystemExit(f"Experiment directory not found: {exp_dir}")

    # Derive exp_id (e.g. "exp_001") and exp_name (e.g. "esol_canonical")
    parts = exp_dir.name.split("_")
    exp_id = "_".join(parts[:2]) if len(parts) >= 2 else exp_dir.name
    exp_name = "_".join(parts[2:]) if len(parts) > 2 else ""

    print(f"\n{'='*60}")
    print(f"  Experiment: {exp_id} — {exp_name}")
    print(f"  Directory:  {exp_dir}")
    print(f"{'='*60}\n")

    # ── Load configs ───────────────────────────────────────────────────────────
    cfg = load_configs(exp_dir)
    eval_cfg = cfg["evaluation"]
    tok_cfg = cfg["tokenization"]

    seed = eval_cfg["inference"]["seed"]
    set_seed(seed)

    # ── Load test data ─────────────────────────────────────────────────────────
    raw_test_path = eval_cfg["data"]["raw_test_path"]
    smiles_col = eval_cfg["data"]["smiles_col"]
    target_col = eval_cfg["data"]["target_col"]
    print(f"[+] Loading test data: {raw_test_path}")
    df_test = pd.read_csv(raw_test_path)
    print(f"    {len(df_test)} samples found")

    # Subsample if requested
    test_size = args.limit or eval_cfg["inference"].get("test_size")
    if test_size and len(df_test) > test_size:
        df_test = df_test.sample(n=test_size, random_state=seed).reset_index(drop=True)
        print(f"[+] Subsampled to {test_size} samples (seed={seed})")

    # ── Dry run ────────────────────────────────────────────────────────────────
    if args.dry_run:
        print("\n[DRY RUN] Building one tokenized prompt to verify configuration...\n")
        sample_smiles = df_test[smiles_col].iloc[0]
        prompt = build_prompt(sample_smiles, tok_cfg["tokenization_type"], tok_cfg["dataset"])
        print(prompt)
        print("\n... (dry run complete, no inference run)")
        return

    # ── Load model ─────────────────────────────────────────────────────────────
    model, tokenizer = load_model(cfg)

    # ── Run inference ──────────────────────────────────────────────────────────
    predictions = run_inference(model, tokenizer, df_test, cfg)

    del model, tokenizer
    torch.cuda.empty_cache()
    gc.collect()

    # ── Compute metrics ────────────────────────────────────────────────────────
    # Impute parse-failures with the TRAIN target mean so every condition is scored
    # on the full test set (A2). The train mean is the natural "no-information"
    # fallback — the same value a mean baseline would predict.
    repo_root = Path(__file__).resolve().parent.parent
    split_type = tok_cfg.get("split_type", "random")
    dataset_name = tok_cfg.get("dataset", "")
    train_csv = repo_root / "dataset" / "raw" / f"{dataset_name}_{split_type}_train.csv"
    impute_value = None
    if train_csv.exists():
        impute_value = float(pd.read_csv(train_csv)[target_col].mean())
        print(f"[+] Train-mean impute value for failures: {impute_value:.4f}  ({train_csv.name})")
    else:
        print(f"[!] Train CSV not found ({train_csv.name}); failures will be dropped, not imputed.")

    metrics = compute_metrics(predictions, impute_value=impute_value)

    # ── Save outputs ───────────────────────────────────────────────────────────
    results_dir = exp_dir / "results"
    results_dir.mkdir(exist_ok=True)

    # C9: persist the full prompt and a parse_ok flag for every molecule so the
    # evaluation is fully auditable/debuggable. imputed_prediction shows the value
    # actually scored (train mean where the model failed to emit a number).
    pred_rows = [
        {
            smiles_col: smiles,
            "target": true_val,
            "prediction": pred_val,
            "parse_ok": parse_ok,
            "imputed_prediction": (
                impute_value if (not parse_ok and impute_value is not None) else pred_val
            ),
            "raw_output": raw,
            "prompt": prompt,
        }
        for true_val, pred_val, raw, smiles, prompt, parse_ok in predictions
    ]
    preds_csv = results_dir / "predictions.csv"
    pd.DataFrame(pred_rows).to_csv(preds_csv, index=False, encoding="utf-8")

    metrics_json = results_dir / "metrics.json"
    with open(metrics_json, "w") as f:
        json.dump({"experiment": exp_id, "name": exp_name, **metrics}, f, indent=2)

    # ── Update tracking spreadsheet ────────────────────────────────────────────
    xlsx_path = exp_dir.parent / "tracking.xlsx"
    update_tracking(xlsx_path, exp_id, exp_name, cfg, metrics, notes=args.notes)

    # ── Print summary ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Results — {exp_id} ({exp_name})")
    print(f"{'='*60}")
    print(f"  Samples evaluated : {metrics['n_samples']}")
    print(f"  Failed (unparsed) : {metrics['n_failed']}")
    if metrics["rmse"] is not None:
        print(f"  RMSE              : {metrics['rmse']:.4f}")
        print(f"  MAE               : {metrics['mae']:.4f}")
        print(f"  R²                : {metrics['r2']:.4f}")
    else:
        print("  [!] No valid predictions — all outputs failed to parse")
    print(f"{'='*60}")
    print(f"  predictions.csv → {preds_csv}")
    print(f"  metrics.json    → {metrics_json}")
    print(f"  tracking.xlsx   → {xlsx_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

"""
Config merging utilities — shared across the entire project.

Core function: merge_configs(base, override)

Both arguments accept either a dict or a path to a YAML file.
  - Keys present in only one config are included as-is.
  - When a key exists in both, override wins.
  - Nested dicts are merged recursively.
  - A missing/None argument is treated as an empty dict.

Typical usage patterns:

  # Two YAML files
  cfg = merge_configs("experiments/base_configs/training.yaml",
                      "experiments/exp_005_sft_7b/training.yaml")

  # Already-loaded dict as override
  cfg = merge_configs("finetune/base_config.yaml", {"training": {"num_epochs": 10}})

  # Three-layer merge (base → method defaults → experiment)
  cfg = merge_configs(merge_configs(base_path, method_path), exp_path)
"""
import copy
from pathlib import Path
from typing import Union

import yaml

ConfigSource = Union[dict, str, Path, None]


def load_yaml(path: Union[str, Path]) -> dict:
    """Load a YAML file. Returns {} if the file does not exist."""
    p = Path(path)
    if not p.exists():
        return {}
    with open(p) as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: dict, override: dict) -> dict:
    """Recursive dict merge — override values win on key conflicts."""
    result = copy.deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def merge_configs(base: ConfigSource, override: ConfigSource) -> dict:
    """
    Merge two configs. Each argument can be a dict, a file path (str/Path), or None.

    Merge semantics:
      - All keys from both sides are included.
      - When the same key exists in both, override wins.
      - Nested dicts are merged recursively (not replaced wholesale).
      - Missing files and None are treated as empty dicts.
    """
    base_dict = load_yaml(base) if isinstance(base, (str, Path)) else (base or {})
    over_dict = load_yaml(override) if isinstance(override, (str, Path)) else (override or {})
    return deep_merge(base_dict, over_dict)

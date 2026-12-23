"""Loads JSON configuration files from the project's config/ directory."""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "config"


def load_json(name, config_dir=CONFIG_DIR):
    path = Path(config_dir) / name
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_simulation_config(config_dir=CONFIG_DIR):
    return load_json("simulation.json", config_dir)


def load_material_config(config_dir=CONFIG_DIR):
    return load_json("material.json", config_dir)

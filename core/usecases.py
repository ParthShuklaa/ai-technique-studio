"""Load a use case folder: config.yaml, docs/*.md, train.jsonl, eval.jsonl."""
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from core.config import USECASE_DIR


@dataclass
class UseCase:
    key: str
    title: str
    industry: str
    problem: str
    labels: list
    few_shot_cues: dict
    zero_shot_cues: dict
    default_label: str
    generic_answer: str
    docs: dict = field(default_factory=dict)      # file name -> text
    train: list = field(default_factory=list)     # {"question", "label"}
    eval: list = field(default_factory=list)      # {"question", "label", "fact", "source"}


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def list_usecases():
    return sorted(p.name for p in USECASE_DIR.iterdir() if (p / "config.yaml").exists())


def load_usecase(key: str) -> UseCase:
    folder = USECASE_DIR / key
    cfg = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
    docs = {p.name: p.read_text(encoding="utf-8") for p in sorted((folder / "docs").glob("*.md"))}
    return UseCase(key=key, docs=docs, train=_read_jsonl(folder / "train.jsonl"),
                   eval=_read_jsonl(folder / "eval.jsonl"), **cfg)

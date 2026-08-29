from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class IdolContext:
    group_name: str
    group_romanization: str
    minimal_prompt: str
    translation_hints: tuple[tuple[str, str], ...]
    raw: dict[str, Any]


def load_idol_context(path: str | Path) -> IdolContext:
    context_path = Path(path)
    with context_path.open(encoding="utf-8") as context_file:
        raw = yaml.safe_load(context_file)

    group = raw["group"]
    members = raw.get("members", []) + raw.get("former_members", [])
    hints: list[tuple[str, str]] = [
        (group["canonical_name"], group["romanization"]),
    ]
    hints.extend(
        (member["canonical"], _title_case_romanization(member["romanization"]))
        for member in members
    )
    hints.extend(
        (alias, group["romanization"])
        for alias in group.get("aliases", [])
    )

    return IdolContext(
        group_name=group["canonical_name"],
        group_romanization=group["romanization"],
        minimal_prompt=raw["minimal_prompt"]["text"].strip(),
        translation_hints=tuple(hints),
        raw=raw,
    )


def _title_case_romanization(value: str) -> str:
    return " ".join(part.capitalize() for part in value.split())


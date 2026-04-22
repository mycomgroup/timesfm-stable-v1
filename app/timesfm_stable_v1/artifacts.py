"""Artifact validation and manifest helpers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import RuntimeConfig


@dataclass(frozen=True)
class ArtifactManifest:
    path: Path
    payload: dict[str, Any]


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> ArtifactManifest:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"artifact manifest 格式错误: {path}")
    return ArtifactManifest(path=path, payload=payload)


def validate_runtime_artifacts(cfg: RuntimeConfig) -> list[str]:
    errors: list[str] = []
    required_paths = {
        "artifact_manifest": cfg.artifact_manifest,
        "config_json": cfg.config_json,
        "batch_dir": cfg.batch_dir,
        "group_definitions_dir": cfg.group_definitions_dir,
        "model_dir": cfg.model_dir,
        "stage2_best_groups_csv": cfg.batch_dir / "stage2_best_groups.csv",
        "timesfm_src_dir": cfg.project_root / "artifacts" / "vendor" / "timesfm-master" / "src",
    }
    for name, path in required_paths.items():
        if not path.exists():
            errors.append(f"missing:{name}:{path}")

    if cfg.group_definitions_dir.exists():
        group_files = list(cfg.group_definitions_dir.glob("*.json"))
        if not group_files:
            errors.append(f"empty_group_definitions:{cfg.group_definitions_dir}")

    if cfg.artifact_manifest.exists():
        try:
            manifest = load_manifest(cfg.artifact_manifest)
            required_keys = ["artifact_version", "frozen", "vendor", "selection"]
            for key in required_keys:
                if key not in manifest.payload:
                    errors.append(f"manifest_missing_key:{key}")
        except Exception as exc:
            errors.append(f"manifest_invalid:{exc}")

    return errors


def build_runtime_manifest(cfg: RuntimeConfig) -> dict[str, Any]:
    return {
        "artifact_manifest": {
            "path": str(cfg.artifact_manifest),
            "sha256": compute_sha256(cfg.artifact_manifest),
        },
        "config_json": {
            "path": str(cfg.config_json),
            "sha256": compute_sha256(cfg.config_json),
        },
        "stage2_best_groups_csv": {
            "path": str(cfg.batch_dir / "stage2_best_groups.csv"),
            "sha256": compute_sha256(cfg.batch_dir / "stage2_best_groups.csv"),
        },
        "group_definitions_dir": {
            "path": str(cfg.group_definitions_dir),
            "file_count": len(list(cfg.group_definitions_dir.glob("*.json"))),
        },
        "model_dir": {
            "path": str(cfg.model_dir),
        },
    }


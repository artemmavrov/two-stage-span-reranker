from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download

from price_from_dialogue.registry import (
    ArtifactSpec,
    ModelRegistry,
    format_registry_table,
    load_registry,
    resolve_profile,
)


def is_artifact_present(artifact: ArtifactSpec, models_dir: Path) -> bool:
    target_dir = models_dir / artifact.artifact_id
    if not target_dir.is_dir():
        return False
    return all((target_dir / rel).is_file() for rel in artifact.required_files)


def resolve_required_artifact_ids(
    model_selection: str,
    registry: ModelRegistry,
) -> list[str]:
    if model_selection.lower() == "all":
        return list(registry.artifacts.keys())
    profile = resolve_profile(model_selection, registry=registry)
    return profile.required_artifacts()


def download_artifacts(
    model_selection: str | None = None,
    models_dir: Path | str | None = None,
    registry: ModelRegistry | None = None,
    repo_id: str | None = None,
    hf_token: str | None = None,
    force: bool = False,
) -> dict[str, Path]:
    """Download required model checkpoints/adapters from Hugging Face into models_dir."""
    reg = registry or load_registry()
    selection = model_selection or os.getenv("PRICE_MODEL_PROFILE") or reg.default_profile
    target_root = Path(models_dir or reg.default_models_dir)
    target_root.mkdir(parents=True, exist_ok=True)
    effective_repo = repo_id or os.getenv("PRICE_HF_REPO_ID") or reg.hf_repo_id
    token = hf_token or os.getenv("HF_TOKEN") or None

    artifact_ids = resolve_required_artifact_ids(selection, reg)
    to_fetch: list[str] = []
    for aid in artifact_ids:
        spec = reg.artifacts[aid]
        if force or not is_artifact_present(spec, target_root):
            to_fetch.append(aid)

    if to_fetch:
        patterns = [f"{aid}/*" for aid in to_fetch]
        snapshot_download(
            repo_id=effective_repo,
            repo_type="model",
            local_dir=str(target_root),
            allow_patterns=patterns,
            token=token,
            force_download=force,
        )

    resolved: dict[str, Path] = {}
    for aid in artifact_ids:
        spec = reg.artifacts[aid]
        if not is_artifact_present(spec, target_root):
            missing = [f for f in spec.required_files if not (target_root / aid / f).is_file()]
            raise FileNotFoundError(
                f"Artifact {aid!r} incomplete after download in {target_root / aid}; "
                f"missing files: {missing}"
            )
        resolved[aid] = target_root / aid
    return resolved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download pretrained checkpoints and LoRA adapters for inference."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model profile name (qwen-reranker, ensemble-champion, encoder-fast) or 'all'.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Local directory to store downloaded model artifacts (default: models/).",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=None,
        help="Path to models.yaml registry file.",
    )
    parser.add_argument("--repo-id", type=str, default=None, help="Override Hugging Face repo ID.")
    parser.add_argument("--hf-token", type=str, default=None, help="Optional Hugging Face token.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download artifacts even if already present locally.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available model profiles and exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    registry = load_registry(args.registry)
    if args.list:
        print(format_registry_table(registry))
        return

    selection = args.model or os.getenv("PRICE_MODEL_PROFILE") or registry.default_profile
    resolved = download_artifacts(
        model_selection=selection,
        models_dir=args.models_dir,
        registry=registry,
        repo_id=args.repo_id,
        hf_token=args.hf_token,
        force=args.force,
    )
    print(f"Artifacts ready for '{selection}':")
    for aid, path in resolved.items():
        print(f"  - {aid}: {path}")


if __name__ == "__main__":
    main()

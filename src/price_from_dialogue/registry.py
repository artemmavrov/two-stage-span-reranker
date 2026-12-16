from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY_PATH = PROJECT_ROOT / "configs" / "models.yaml"


@dataclass(frozen=True)
class ArtifactSpec:
    artifact_id: str
    kind: str
    description: str
    required_files: tuple[str, ...]
    base_model: str | None = None


@dataclass(frozen=True)
class LLMBranchSpec:
    name: str
    encoder_artifact: str
    llm_base_model: str
    llm_adapter_artifact: str
    load_in_4bit: bool = False
    drop_vision_tower: bool = True
    use_seq_buckets: bool = True
    tta_reverse: bool = True
    max_candidates: int = 5
    max_seq_len: int = 1536
    eval_batch_size: int = 16
    weight: float = 1.0


@dataclass(frozen=True)
class ModelProfile:
    name: str
    kind: str  # "encoder_only" | "two_stage_llm" | "ensemble_llm"
    display_name: str
    description: str
    val_macro_f1: float | None = None
    test_macro_f1: float | None = None
    encoder_artifact: str | None = None
    threshold: float = 0.0
    cls_score_weight: float = 0.0
    branches: tuple[LLMBranchSpec, ...] = field(default_factory=tuple)

    def required_artifacts(self) -> list[str]:
        seen: list[str] = []
        if self.encoder_artifact and self.encoder_artifact not in seen:
            seen.append(self.encoder_artifact)
        for br in self.branches:
            if br.encoder_artifact not in seen:
                seen.append(br.encoder_artifact)
            if br.llm_adapter_artifact not in seen:
                seen.append(br.llm_adapter_artifact)
        return seen


@dataclass(frozen=True)
class ModelRegistry:
    hf_repo_id: str
    default_profile: str
    default_models_dir: str
    artifacts: dict[str, ArtifactSpec]
    profiles: dict[str, ModelProfile]


def load_registry(config_path: Path | str | None = None) -> ModelRegistry:
    path = Path(config_path) if config_path is not None else DEFAULT_REGISTRY_PATH
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    artifacts: dict[str, ArtifactSpec] = {}
    for aid, spec in (raw.get("artifacts") or {}).items():
        artifacts[str(aid)] = ArtifactSpec(
            artifact_id=str(aid),
            kind=str(spec["kind"]),
            description=str(spec.get("description", "")),
            required_files=tuple(spec.get("required_files") or ()),
            base_model=spec.get("base_model"),
        )

    profiles: dict[str, ModelProfile] = {}
    for pname, pspec in (raw.get("profiles") or {}).items():
        branches = tuple(
            LLMBranchSpec(
                name=str(b["name"]),
                encoder_artifact=str(b["encoder_artifact"]),
                llm_base_model=str(b["llm_base_model"]),
                llm_adapter_artifact=str(b["llm_adapter_artifact"]),
                load_in_4bit=bool(b.get("load_in_4bit", False)),
                drop_vision_tower=bool(b.get("drop_vision_tower", True)),
                use_seq_buckets=bool(b.get("use_seq_buckets", True)),
                tta_reverse=bool(b.get("tta_reverse", True)),
                max_candidates=int(b.get("max_candidates", 5)),
                max_seq_len=int(b.get("max_seq_len", 1536)),
                eval_batch_size=int(b.get("eval_batch_size", 16)),
                weight=float(b.get("weight", 1.0)),
            )
            for b in (pspec.get("branches") or [])
        )
        profile = ModelProfile(
            name=str(pname),
            kind=str(pspec["kind"]),
            display_name=str(pspec.get("display_name", pname)),
            description=str(pspec.get("description", "")),
            val_macro_f1=(
                None if pspec.get("val_macro_f1") is None else float(pspec["val_macro_f1"])
            ),
            test_macro_f1=(
                None if pspec.get("test_macro_f1") is None else float(pspec["test_macro_f1"])
            ),
            encoder_artifact=pspec.get("encoder_artifact"),
            threshold=float(pspec.get("threshold", 0.0)),
            cls_score_weight=float(pspec.get("cls_score_weight", 0.0)),
            branches=branches,
        )
        for aid in profile.required_artifacts():
            if aid not in artifacts:
                raise ValueError(f"Profile {pname!r} references unknown artifact {aid!r}.")
        profiles[str(pname)] = profile

    default_profile = str(raw.get("default_profile", ""))
    if default_profile not in profiles:
        raise ValueError(f"Default profile {default_profile!r} not found in registry.")

    return ModelRegistry(
        hf_repo_id=str(raw["hf_repo_id"]),
        default_profile=default_profile,
        default_models_dir=str(raw.get("default_models_dir", "models")),
        artifacts=artifacts,
        profiles=profiles,
    )


def resolve_profile(
    name: str | None = None,
    registry: ModelRegistry | None = None,
) -> ModelProfile:
    reg = registry or load_registry()
    selected = name or os.getenv("PRICE_MODEL_PROFILE") or reg.default_profile
    if selected not in reg.profiles:
        valid = ", ".join(sorted(reg.profiles))
        raise ValueError(f"Unknown model profile {selected!r}. Available profiles: {valid}")
    return reg.profiles[selected]


def format_registry_table(registry: ModelRegistry) -> str:
    lines = [
        f"Hugging Face artifact repo: {registry.hf_repo_id}",
        f"Default profile: {registry.default_profile}",
        "",
        "Available model profiles:",
    ]
    for pname, prof in registry.profiles.items():
        marker = " [default]" if pname == registry.default_profile else ""
        val_s = f"{prof.val_macro_f1:.5f}" if prof.val_macro_f1 is not None else "n/a"
        test_s = f"{prof.test_macro_f1:.5f}" if prof.test_macro_f1 is not None else "n/a"
        arts = ", ".join(prof.required_artifacts())
        lines.append(f"  - {pname}{marker}: {prof.display_name}")
        lines.append(f"    type={prof.kind} | val_f1={val_s} | test_f1={test_s}")
        lines.append(f"    artifacts: {arts}")
        lines.append(f"    {prof.description}")
    return "\n".join(lines)

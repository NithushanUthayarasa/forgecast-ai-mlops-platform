"""MLflow Model Registry, metadata, alias, promotion, and rollback utilities (V3 Phase 4)."""

from datetime import datetime, timezone
from typing import Any

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
import mlflow.pyfunc

from forgecast_ai.tracking.config import MLflowConfig
from forgecast_ai.tracking.tracker import configure_mlflow

CANDIDATE_ALIAS = "candidate"
CHAMPION_ALIAS = "champion"
ALLOWED_ALIASES = (CANDIDATE_ALIAS, CHAMPION_ALIAS)


def _format_utc_ms(timestamp_ms: int | None) -> str | None:
    """Convert an epoch-millisecond timestamp into an ISO-8601 UTC string."""
    if timestamp_ms is None:
        return None
    return datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc).isoformat()


def _model_version_to_dict(mv: Any, model_name: str) -> dict[str, Any]:
    """Serialize an MLflow ModelVersion entity into a plain dictionary."""
    return {
        "model_name": model_name,
        "version": str(mv.version),
        "run_id": mv.run_id,
        "source": mv.source,
        "status": mv.status,
        "creation_timestamp": mv.creation_timestamp,
        "registered_at_utc": _format_utc_ms(mv.creation_timestamp),
        "last_updated_timestamp": mv.last_updated_timestamp,
        "description": mv.description,
        "tags": dict(mv.tags) if mv.tags else {},
        "aliases": list(mv.aliases) if mv.aliases else [],
    }


def _resolve_model_uri_for_run(client: MlflowClient, run_id: str) -> tuple[str, Any]:
    """Fetch run entity and resolve its logged MLflow model URI."""
    try:
        run = client.get_run(run_id)
    except MlflowException as exc:
        raise ValueError(f"MLflow run '{run_id}' was not found: {exc}") from exc

    logged_uri = run.data.tags.get("logged_model_uri") if run.data.tags else None
    if logged_uri:
        return logged_uri, run

    model_outputs = getattr(getattr(run, "outputs", None), "model_outputs", None) or []
    if model_outputs:
        return f"models:/{model_outputs[0].model_id}", run

    raise ValueError(f"MLflow run '{run_id}' does not contain a logged model.")


def _extract_version_metadata_from_run(run: Any) -> dict[str, str]:
    """Extract standardized registry metadata tags from a candidate MLflow run."""
    params = run.data.params or {}
    metrics = run.data.metrics or {}
    tags = run.data.tags or {}

    metadata: dict[str, str] = {
        "project": tags.get("project", "ForgeCast AI"),
        "version": tags.get("version", "V3"),
        "dataset": tags.get("dataset", "ai4i2020"),
        "source_run_id": run.info.run_id,
    }

    if "model_key" in tags:
        metadata["model_key"] = str(tags["model_key"])
    elif "model_key" in params:
        metadata["model_key"] = str(params["model_key"])

    if "model_display_name" in tags:
        metadata["model_display_name"] = str(tags["model_display_name"])
    elif "model_display_name" in params:
        metadata["model_display_name"] = str(params["model_display_name"])

    if "imbalance_strategy" in tags:
        metadata["imbalance_strategy"] = str(tags["imbalance_strategy"])

    for metric_key in ("val_pr_auc", "val_roc_auc", "val_f1", "selected_threshold"):
        if metric_key in metrics:
            metadata[metric_key] = f"{float(metrics[metric_key]):.6f}"

    if "logged_model_id" in tags:
        metadata["logged_model_id"] = str(tags["logged_model_id"])

    return metadata


def register_candidate_run(
    config: MLflowConfig,
    run_id: str,
    model_name: str | None = None,
    description: str | None = None,
    extra_tags: dict[str, str] | None = None,
    assign_candidate_alias: bool = False,
) -> dict[str, Any]:
    """Register a logged candidate model from an MLflow run into the Model Registry.

    Creates the registered model entry if it does not yet exist, records run/metric/threshold
    metadata tags and a descriptive summary, and never automatically promotes to ``champion``.

    Args:
        config: MLflow configuration pointing to the SQLite tracking/registry store.
        run_id: Source MLflow run ID containing a logged PyFunc model.
        model_name: Optional override for registered model name.
        description: Optional custom version description.
        extra_tags: Optional additional string tags to attach to the registered version.
        assign_candidate_alias: Whether to explicitly assign the ``candidate`` alias upon registration.

    Returns:
        Dictionary describing the newly created registered model version.
    """
    configure_mlflow(config)
    client = MlflowClient(tracking_uri=config.tracking_uri)
    resolved_name = model_name or config.registered_model_name

    model_uri, run = _resolve_model_uri_for_run(client, run_id)
    version_tags = _extract_version_metadata_from_run(run)
    if extra_tags:
        version_tags.update({str(k): str(v) for k, v in extra_tags.items()})

    mv = mlflow.register_model(
        model_uri=model_uri,
        name=resolved_name,
        tags=version_tags,
    )

    registered_at_utc = _format_utc_ms(mv.creation_timestamp)
    if registered_at_utc:
        client.set_model_version_tag(
            name=resolved_name,
            version=str(mv.version),
            key="registered_at_utc",
            value=registered_at_utc,
        )

    auto_description = (
        description
        if description is not None
        else (
            f"ForgeCast AI {version_tags.get('version', 'V3')} candidate "
            f"({version_tags.get('model_display_name', version_tags.get('model_key', 'unknown'))}) | "
            f"run_id={run_id} | "
            f"val_pr_auc={version_tags.get('val_pr_auc', 'n/a')} | "
            f"val_roc_auc={version_tags.get('val_roc_auc', 'n/a')} | "
            f"val_f1={version_tags.get('val_f1', 'n/a')} | "
            f"threshold={version_tags.get('selected_threshold', 'n/a')}"
        )
    )
    client.update_model_version(
        name=resolved_name,
        version=str(mv.version),
        description=auto_description,
    )

    if assign_candidate_alias:
        client.set_registered_model_alias(
            name=resolved_name,
            alias=CANDIDATE_ALIAS,
            version=str(mv.version),
        )

    refreshed = client.get_model_version(name=resolved_name, version=str(mv.version))
    return _model_version_to_dict(refreshed, resolved_name)


def get_model_version_details(
    config: MLflowConfig,
    version: str | int,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Retrieve metadata and alias state for a specific registered model version.

    Args:
        config: MLflow configuration.
        version: Model version number (positive integer or string representation).
        model_name: Optional registered model name override.

    Returns:
        Dictionary of version metadata and tags.

    Raises:
        ValueError: If the version identifier is invalid or does not exist.
    """
    version_str = str(version).strip()
    if not version_str.isdigit() or int(version_str) <= 0:
        raise ValueError(f"Invalid model version '{version}'. Version must be a positive integer.")

    mlflow.set_tracking_uri(config.tracking_uri)
    client = MlflowClient(tracking_uri=config.tracking_uri)
    resolved_name = model_name or config.registered_model_name

    try:
        mv = client.get_model_version(name=resolved_name, version=version_str)
    except MlflowException as exc:
        raise ValueError(
            f"Registered model '{resolved_name}' version '{version_str}' does not exist."
        ) from exc
    return _model_version_to_dict(mv, resolved_name)


def list_registered_versions(
    config: MLflowConfig,
    model_name: str | None = None,
) -> list[dict[str, Any]]:
    """List all versions of the registered model sorted by version number ascending."""
    mlflow.set_tracking_uri(config.tracking_uri)
    client = MlflowClient(tracking_uri=config.tracking_uri)
    resolved_name = model_name or config.registered_model_name

    versions = client.search_model_versions(f"name='{resolved_name}'")
    sorted_versions = sorted(versions, key=lambda mv: int(mv.version))
    return [_model_version_to_dict(mv, resolved_name) for mv in sorted_versions]


def get_alias_info(
    config: MLflowConfig,
    alias: str,
    model_name: str | None = None,
) -> dict[str, Any] | None:
    """Retrieve model version details associated with a given alias, or ``None`` if unset.

    Args:
        config: MLflow configuration.
        alias: Registry alias (e.g., ``"candidate"`` or ``"champion"``).
        model_name: Optional registered model name override.

    Returns:
        Version details dict if the alias exists, otherwise ``None``.
    """
    mlflow.set_tracking_uri(config.tracking_uri)
    client = MlflowClient(tracking_uri=config.tracking_uri)
    resolved_name = model_name or config.registered_model_name

    try:
        mv = client.get_model_version_by_alias(name=resolved_name, alias=alias)
    except MlflowException:
        return None
    return _model_version_to_dict(mv, resolved_name)


def assign_candidate_alias(
    config: MLflowConfig,
    version: str | int,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Explicitly assign the ``candidate`` alias to an existing registered version.

    Never touches the ``champion`` alias.
    """
    details = get_model_version_details(config, version=version, model_name=model_name)
    resolved_name = details["model_name"]
    client = MlflowClient(tracking_uri=config.tracking_uri)

    client.set_registered_model_alias(
        name=resolved_name,
        alias=CANDIDATE_ALIAS,
        version=details["version"],
    )
    return get_model_version_details(config, version=details["version"], model_name=resolved_name)


def promote_to_champion(
    config: MLflowConfig,
    version: str | int,
    approved: bool = False,
    model_name: str | None = None,
    approval_note: str | None = None,
) -> dict[str, Any]:
    """Promote a registered model version to ``champion`` only with explicit approval.

    Records the previous champion version (if one existed) before reassigning the alias.

    Args:
        config: MLflow configuration.
        version: Target registered model version to promote.
        approved: Must be explicitly ``True``; otherwise raises ``PermissionError``.
        model_name: Optional registered model name override.
        approval_note: Optional human approval note stored on the promoted version.

    Returns:
        Structured promotion summary including ``previous_champion_version``.

    Raises:
        PermissionError: If ``approved`` is not explicitly ``True``.
        ValueError: If the target version is invalid or missing.
    """
    if approved is not True:
        raise PermissionError(
            "Explicit approval (approved=True) is required to assign or replace the 'champion' alias."
        )

    target = get_model_version_details(config, version=version, model_name=model_name)
    resolved_name = target["model_name"]
    target_version = target["version"]
    client = MlflowClient(tracking_uri=config.tracking_uri)

    current_champion = get_alias_info(config, alias=CHAMPION_ALIAS, model_name=resolved_name)
    previous_version = current_champion["version"] if current_champion is not None else None
    promoted_at = datetime.now(timezone.utc).isoformat()

    if previous_version is not None and previous_version != target_version:
        client.set_model_version_tag(
            name=resolved_name,
            version=previous_version,
            key="lifecycle_status",
            value="previous_champion",
        )
        client.set_model_version_tag(
            name=resolved_name,
            version=previous_version,
            key="superseded_by_version",
            value=target_version,
        )
        client.set_model_version_tag(
            name=resolved_name,
            version=target_version,
            key="previous_champion_version",
            value=previous_version,
        )

    client.set_model_version_tag(
        name=resolved_name,
        version=target_version,
        key="promotion_approved",
        value="true",
    )
    client.set_model_version_tag(
        name=resolved_name,
        version=target_version,
        key="promoted_at_utc",
        value=promoted_at,
    )
    client.set_model_version_tag(
        name=resolved_name,
        version=target_version,
        key="lifecycle_status",
        value="champion",
    )
    if approval_note:
        client.set_model_version_tag(
            name=resolved_name,
            version=target_version,
            key="approval_note",
            value=approval_note,
        )

    client.set_registered_model_alias(
        name=resolved_name,
        alias=CHAMPION_ALIAS,
        version=target_version,
    )

    updated = get_model_version_details(config, version=target_version, model_name=resolved_name)
    return {
        "model_name": resolved_name,
        "alias": CHAMPION_ALIAS,
        "promoted_version": target_version,
        "previous_champion_version": previous_version,
        "approved": True,
        "promoted_at_utc": promoted_at,
        "model_uri": f"models:/{resolved_name}@{CHAMPION_ALIAS}",
        "version_details": updated,
    }


def rollback_champion(
    config: MLflowConfig,
    target_version: str | int,
    approved: bool = False,
    model_name: str | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    """Roll back the ``champion`` alias to a specified earlier model version.

    Requires explicit approval (``approved=True``) and records rollback metadata.

    Args:
        config: MLflow configuration.
        target_version: Registered version number to restore as ``champion``.
        approved: Must be explicitly ``True``; otherwise raises ``PermissionError``.
        model_name: Optional registered model name override.
        reason: Optional rollback reason tag.

    Returns:
        Structured rollback summary dictionary.

    Raises:
        PermissionError: If ``approved`` is not explicitly ``True``.
        ValueError: If ``target_version`` does not exist.
    """
    if approved is not True:
        raise PermissionError(
            "Explicit approval (approved=True) is required to roll back the 'champion' alias."
        )

    target = get_model_version_details(config, version=target_version, model_name=model_name)
    resolved_name = target["model_name"]
    restored_version = target["version"]
    client = MlflowClient(tracking_uri=config.tracking_uri)

    current_champion = get_alias_info(config, alias=CHAMPION_ALIAS, model_name=resolved_name)
    rolled_back_from = current_champion["version"] if current_champion is not None else None
    rolled_back_at = datetime.now(timezone.utc).isoformat()

    if rolled_back_from is not None and rolled_back_from != restored_version:
        client.set_model_version_tag(
            name=resolved_name,
            version=rolled_back_from,
            key="lifecycle_status",
            value="rolled_back",
        )
        client.set_model_version_tag(
            name=resolved_name,
            version=rolled_back_from,
            key="rolled_back_to_version",
            value=restored_version,
        )
        client.set_model_version_tag(
            name=resolved_name,
            version=restored_version,
            key="rollback_from_version",
            value=rolled_back_from,
        )

    client.set_model_version_tag(
        name=resolved_name,
        version=restored_version,
        key="rolled_back_at_utc",
        value=rolled_back_at,
    )
    client.set_model_version_tag(
        name=resolved_name,
        version=restored_version,
        key="lifecycle_status",
        value="champion",
    )
    if reason:
        client.set_model_version_tag(
            name=resolved_name,
            version=restored_version,
            key="rollback_reason",
            value=reason,
        )

    client.set_registered_model_alias(
        name=resolved_name,
        alias=CHAMPION_ALIAS,
        version=restored_version,
    )

    updated = get_model_version_details(config, version=restored_version, model_name=resolved_name)
    return {
        "model_name": resolved_name,
        "alias": CHAMPION_ALIAS,
        "restored_version": restored_version,
        "rolled_back_from_version": rolled_back_from,
        "approved": True,
        "rolled_back_at_utc": rolled_back_at,
        "model_uri": f"models:/{resolved_name}@{CHAMPION_ALIAS}",
        "version_details": updated,
    }


def load_registered_model(
    config: MLflowConfig,
    alias: str = CHAMPION_ALIAS,
    model_name: str | None = None,
) -> Any:
    """Load a registered PyFunc model version via its MLflow Registry alias.

    Args:
        config: MLflow configuration pointing to the local SQLite registry.
        alias: Registry alias to load (e.g., ``"champion"`` or ``"candidate"``).
        model_name: Optional registered model name override.

    Returns:
        Loaded MLflow PyFuncModel ready for raw DataFrame prediction.
    """
    mlflow.set_tracking_uri(config.tracking_uri)
    resolved_name = model_name or config.registered_model_name
    alias_info = get_alias_info(config, alias=alias, model_name=resolved_name)
    if alias_info is None:
        raise ValueError(f"Alias '{alias}' is not assigned on registered model '{resolved_name}'.")
    return mlflow.pyfunc.load_model(f"models:/{resolved_name}@{alias}")

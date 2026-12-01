"""CLI entrypoint for ForgeCast AI V3 MLflow Model Registry lifecycle operations."""

import argparse
from collections.abc import Sequence
import json
import sys

from forgecast_ai.tracking.config import DEFAULT_REGISTERED_MODEL_NAME, get_mlflow_config
from forgecast_ai.tracking.registry import (
    CANDIDATE_ALIAS,
    assign_candidate_alias,
    get_alias_info,
    list_registered_versions,
    promote_to_champion,
    register_candidate_run,
    rollback_champion,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for Model Registry lifecycle commands."""
    parser = argparse.ArgumentParser(
        prog="forgecast-registry",
        description="Manage ForgeCast AI MLflow Model Registry versions, aliases, promotion, and rollback.",
    )
    parser.add_argument("--tracking-db", default=None, help="Optional override path to SQLite tracking DB.")
    parser.add_argument("--artifact-root", default=None, help="Optional override path to MLflow artifact root.")
    parser.add_argument(
        "--model-name",
        default=DEFAULT_REGISTERED_MODEL_NAME,
        help="Registered model name.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    p_register = subparsers.add_parser("register", help="Register a logged model from an MLflow run.")
    p_register.add_argument("--run-id", required=True, help="Source MLflow run ID.")
    p_register.add_argument(
        "--assign-candidate",
        action="store_true",
        help="Explicitly assign the 'candidate' alias upon registration.",
    )
    p_register.add_argument("--description", default=None, help="Optional custom version description.")

    p_candidate = subparsers.add_parser("assign-candidate", help="Assign 'candidate' alias to a version.")
    p_candidate.add_argument("--version", required=True, help="Registered model version number.")

    p_alias = subparsers.add_parser("alias-info", help="Inspect the version assigned to an alias.")
    p_alias.add_argument("--alias", default=CANDIDATE_ALIAS, help="Alias name (e.g., candidate or champion).")

    subparsers.add_parser("list-versions", help="List all registered versions for the model.")

    p_promote = subparsers.add_parser(
        "promote",
        help="Explicitly promote a registered model version to 'champion'.",
    )
    p_promote.add_argument("--version", required=True, help="Registered model version to promote.")
    p_promote.add_argument(
        "--approve",
        action="store_true",
        help="Required explicit approval flag to assign or replace the 'champion' alias.",
    )
    p_promote.add_argument("--note", default=None, help="Optional approval note.")

    p_rollback = subparsers.add_parser(
        "rollback",
        help="Roll back the 'champion' alias to a previous registered version.",
    )
    p_rollback.add_argument("--version", required=True, help="Target registered version to restore.")
    p_rollback.add_argument(
        "--approve",
        action="store_true",
        help="Required explicit approval flag to roll back the 'champion' alias.",
    )
    p_rollback.add_argument("--reason", default=None, help="Optional rollback reason.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute a Model Registry CLI subcommand and print JSON output."""
    parser = build_parser()
    args = parser.parse_args(argv)

    config = get_mlflow_config(
        tracking_db_path=args.tracking_db,
        artifact_root=args.artifact_root,
        registered_model_name=args.model_name,
        ensure_dirs=False,
    )

    try:
        if args.command == "register":
            result = register_candidate_run(
                config=config,
                run_id=args.run_id,
                model_name=args.model_name,
                description=args.description,
                assign_candidate_alias=args.assign_candidate,
            )
        elif args.command == "assign-candidate":
            result = assign_candidate_alias(
                config=config,
                version=args.version,
                model_name=args.model_name,
            )
        elif args.command == "alias-info":
            result = get_alias_info(
                config=config,
                alias=args.alias,
                model_name=args.model_name,
            )
        elif args.command == "list-versions":
            result = list_registered_versions(
                config=config,
                model_name=args.model_name,
            )
        elif args.command == "promote":
            result = promote_to_champion(
                config=config,
                version=args.version,
                approved=bool(args.approve),
                model_name=args.model_name,
                approval_note=args.note,
            )
        elif args.command == "rollback":
            result = rollback_champion(
                config=config,
                target_version=args.version,
                approved=bool(args.approve),
                model_name=args.model_name,
                reason=args.reason,
            )
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
    except (PermissionError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

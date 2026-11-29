"""Compare a retrained candidate with the deployed model, then promote or roll back."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

CANDIDATE_MODEL = Path("models/candidates/candidate.joblib")
CANDIDATE_REPORT = Path("reports/candidate_validation.json")
DEPLOYED_DIR = Path("models/deployed")
ARCHIVE_DIR = Path("models/archive")
DECISION_PATH = Path("reports/promotion_decision.json")
TOLERANCE = 0.001


def read_metrics(report_path: Path) -> dict:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    selected = report["selected_model"]
    name = selected["model_name"]
    validation = report["validation_comparison"][name]["validation"]
    return {
        "version": selected["model_version"],
        "model": name,
        "recall": validation["recall"],
        "false_positive_rate": validation["false_positive_rate"],
        "pr_auc": validation["pr_auc"],
    }


def install(model: Path, report: Path) -> None:
    DEPLOYED_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model, DEPLOYED_DIR / "model.joblib")
    shutil.copy2(report, DEPLOYED_DIR / "report.json")


def cmd_init(_: argparse.Namespace) -> int:
    install(CANDIDATE_MODEL, CANDIDATE_REPORT)
    version = read_metrics(DEPLOYED_DIR / "report.json")["version"]
    print(f"Deployed baseline set to {version}")
    return 0


def cmd_promote(args: argparse.Namespace) -> int:
    deployed = read_metrics(DEPLOYED_DIR / "report.json")
    candidate = read_metrics(CANDIDATE_REPORT)
    gates = {
        "fpr_within_cap": candidate["false_positive_rate"] <= args.max_fpr,
        "recall_not_worse": candidate["recall"] >= deployed["recall"] - TOLERANCE,
        "fpr_not_worse": candidate["false_positive_rate"]
        <= deployed["false_positive_rate"] + TOLERANCE,
        "pr_auc_not_worse": candidate["pr_auc"] >= deployed["pr_auc"] - TOLERANCE,
    }
    promote = all(gates.values())
    decision = {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "deployed": deployed,
        "candidate": candidate,
        "max_fpr": args.max_fpr,
        "gates": gates,
        "decision": "promoted" if promote else "rejected",
    }
    DECISION_PATH.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))
    if not promote:
        print("Candidate rejected. Deployed model unchanged.")
        return 1
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    backup = ARCHIVE_DIR / f"{stamp}-{deployed['version']}"
    backup.mkdir(parents=True, exist_ok=True)
    shutil.copy2(DEPLOYED_DIR / "model.joblib", backup / "model.joblib")
    shutil.copy2(DEPLOYED_DIR / "report.json", backup / "report.json")
    install(CANDIDATE_MODEL, CANDIDATE_REPORT)
    print(f"Promoted {candidate['version']}. Previous version archived in {backup}")
    return 0


def cmd_rollback(_: argparse.Namespace) -> int:
    backups = sorted(p for p in ARCHIVE_DIR.glob("*") if p.is_dir())
    if not backups:
        print("No archived version to roll back to.")
        return 1
    latest = backups[-1]
    install(latest / "model.joblib", latest / "report.json")
    version = read_metrics(DEPLOYED_DIR / "report.json")["version"]
    print(f"Rolled back to {version} from {latest}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init").set_defaults(func=cmd_init)
    promote = sub.add_parser("promote")
    promote.add_argument("--max-fpr", type=float, default=0.10)
    promote.set_defaults(func=cmd_promote)
    sub.add_parser("rollback").set_defaults(func=cmd_rollback)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
"""Validate the Member 1 DVC contract used by Member 2 automation."""

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_STAGES = ("validate", "preprocess", "prepare_feast", "train_candidate")
EXPECTED_COMMANDS = {
    "validate": "python -m src.data.validation",
    "preprocess": "python -m src.features.preprocessing",
    "prepare_feast": "python -m feature_store.materialize --prepare-only",
    "train_candidate": "python -m src.models.candidate",
}
FORBIDDEN_OUTPUTS = {
    "models/phishguard_v1.joblib",
    "reports/model_evaluation.json",
    "mlflow_local/tracking.db",
}


def main() -> None:
    pipeline = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))
    stages = pipeline.get("stages", {})
    if tuple(stages) != EXPECTED_STAGES:
        raise SystemExit(f"Unexpected DVC stages or order: {tuple(stages)}")

    for name, command in EXPECTED_COMMANDS.items():
        if stages[name].get("cmd") != command:
            raise SystemExit(f"Unexpected command for {name}: {stages[name].get('cmd')!r}")

    previous_outputs: set[str] = set()
    for name in EXPECTED_STAGES:
        dependencies = set(stages[name].get("deps", []))
        if previous_outputs and not previous_outputs.intersection(dependencies):
            raise SystemExit(f"Stage {name} does not depend on the preceding stage outputs.")
        previous_outputs = set(stages[name].get("outs", []))

    outputs = {item for stage in stages.values() for item in stage.get("outs", [])}
    forbidden = outputs.intersection(FORBIDDEN_OUTPUTS)
    if forbidden:
        raise SystemExit(f"Candidate pipeline must not produce final-evaluation artifacts: {forbidden}")

    print("DVC pipeline contract is valid.")


if __name__ == "__main__":
    main()

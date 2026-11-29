from kfp import dsl


@dsl.component(base_image="python:3.11-slim")
def evaluate_op(
    model_ref: str,
    min_pr_auc: float = 0.80,
    max_fpr: float = 0.10,
    project_dir: str = "/app",
) -> str:
    import json
    from pathlib import Path

    report = json.loads(
        (Path(project_dir) / "reports/candidate_validation.json").read_text(encoding="utf-8")
    )
    name = report["selected_model"]["model_name"]
    metrics = report["validation_comparison"][name]["validation"]
    if metrics["pr_auc"] < min_pr_auc or metrics["false_positive_rate"] > max_fpr:
        raise RuntimeError(f"Quality gate failed for {name}: {metrics}")
    return (
        f"approved:{name}:pr_auc={metrics['pr_auc']:.4f}"
        f":fpr={metrics['false_positive_rate']:.4f}:artifact={model_ref}"
    )
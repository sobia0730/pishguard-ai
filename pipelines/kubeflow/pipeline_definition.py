from kfp import dsl
from pipelines.kubeflow.components.preprocess_component import preprocess_op
from pipelines.kubeflow.components.train_component import train_op
from pipelines.kubeflow.components.evaluate_component import evaluate_op

@dsl.pipeline(
    name="phishguard-ai-kfp-pipeline",
    description="PhishGuard AI Kubeflow Pipeline for preprocessing, training, and candidate evaluation."
)
def phishguard_kfp_pipeline(
    raw_data_path: str = "data/raw/url_features_extracted1.csv",
    max_depth: int = 12,
    n_estimators: int = 200,
    min_pr_auc: float = 0.80,
) -> None:
    prep = preprocess_op(raw_data_path=raw_data_path)
    train = train_op(processed_ref=prep.output, max_depth=max_depth, n_estimators=n_estimators)
    train.set_retry(num_retries=2)
    evaluate_op(model_ref=train.output, min_pr_auc=min_pr_auc)

from kfp import local

from pipelines.kubeflow.pipeline_definition import phishguard_kfp_pipeline

local.init(runner=local.SubprocessRunner(use_venv=False))
result = phishguard_kfp_pipeline()
print("Pipeline finished:", result)
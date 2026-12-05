import boto3
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.parameters import ParameterString, ParameterFloat
from sagemaker.workflow.steps import ProcessingStep, TrainingStep
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.functions import JsonGet, Join
from sagemaker.workflow.model_step import ModelStep
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.sklearn.model import SKLearnModel
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.inputs import TrainingInput
from sagemaker.model_metrics import ModelMetrics, MetricsSource

FRAMEWORK_VERSION = "1.2-1"
MODEL_GROUP = "mlops-model-group"


def get_pipeline(role, bucket, region, pipeline_name="mlops-iris-pipeline"):
    session = PipelineSession(
        boto_session=boto3.Session(region_name=region),
        default_bucket=bucket,
    )

    # Parameters (can be changed per run)
    input_data = ParameterString(
        name="InputData", default_value=f"s3://{bucket}/data/raw/"
    )
    acc_threshold = ParameterFloat(name="AccuracyThreshold", default_value=0.85)

    # Step 1: Preprocess
    processor = SKLearnProcessor(
        framework_version=FRAMEWORK_VERSION,
        role=role,
        instance_type="ml.m5.large",
        instance_count=1,
        sagemaker_session=session,
    )
    step_preprocess = ProcessingStep(
        name="Preprocess",
        step_args=processor.run(
            code="src/preprocess.py",
            inputs=[ProcessingInput(
                source=input_data, destination="/opt/ml/processing/input")],
            outputs=[
                ProcessingOutput(output_name="train",
                                 source="/opt/ml/processing/train"),
                ProcessingOutput(output_name="test",
                                 source="/opt/ml/processing/test"),
            ],
        ),
    )

    # Step 2: Train
    estimator = SKLearn(
        entry_point="src/train.py",
        framework_version=FRAMEWORK_VERSION,
        py_version="py3",
        role=role,
        instance_type="ml.m5.large",
        instance_count=1,
        output_path=f"s3://{bucket}/models/",
        sagemaker_session=session,
    )
    step_train = TrainingStep(
        name="Train",
        step_args=estimator.fit({
            "train": TrainingInput(
                s3_data=step_preprocess.properties.ProcessingOutputConfig
                .Outputs["train"].S3Output.S3Uri,
                content_type="text/csv",
            )
        }),
    )

    # Step 3: Evaluate
    eval_report = PropertyFile(
        name="EvaluationReport",
        output_name="evaluation",
        path="evaluation.json",
    )
    step_eval = ProcessingStep(
        name="Evaluate",
        step_args=processor.run(
            code="src/evaluate.py",
            inputs=[
                ProcessingInput(
                    source=step_train.properties.ModelArtifacts.S3ModelArtifacts,
                    destination="/opt/ml/processing/model"),
                ProcessingInput(
                    source=step_preprocess.properties.ProcessingOutputConfig
                    .Outputs["test"].S3Output.S3Uri,
                    destination="/opt/ml/processing/test"),
            ],
            outputs=[ProcessingOutput(
                output_name="evaluation",
                source="/opt/ml/processing/evaluation")],
        ),
        property_files=[eval_report],
    )

    # Step 4: Register model (only runs if accuracy is high enough)
    model = SKLearnModel(
        model_data=step_train.properties.ModelArtifacts.S3ModelArtifacts,
        role=role,
        entry_point="src/inference.py",
        framework_version=FRAMEWORK_VERSION,
        py_version="py3",
        sagemaker_session=session,
    )
    model_metrics = ModelMetrics(
        model_statistics=MetricsSource(
            s3_uri=Join(on="/", values=[
                step_eval.properties.ProcessingOutputConfig
                .Outputs["evaluation"].S3Output.S3Uri,
                "evaluation.json",
            ]),
            content_type="application/json",
        )
    )
    step_register = ModelStep(
        name="RegisterModel",
        step_args=model.register(
            content_types=["text/csv"],
            response_types=["text/csv"],
            inference_instances=["ml.m5.large"],
            transform_instances=["ml.m5.large"],
            model_package_group_name=MODEL_GROUP,
            approval_status="PendingManualApproval",
            model_metrics=model_metrics,
        ),
    )

    step_cond = ConditionStep(
        name="CheckAccuracy",
        conditions=[ConditionGreaterThanOrEqualTo(
            left=JsonGet(step_name=step_eval.name,
                         property_file=eval_report,
                         json_path="metrics.accuracy.value"),
            right=acc_threshold,
        )],
        if_steps=[step_register],
        else_steps=[],
    )

    return Pipeline(
        name=pipeline_name,
        parameters=[input_data, acc_threshold],
        steps=[step_preprocess, step_train, step_eval, step_cond],
        sagemaker_session=session,
    )

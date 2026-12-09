import os
import time
import boto3

REGION = "ap-south-1"
GROUP = "mlops-model-group"
ENDPOINT = "iris-endpoint"

sm = boto3.client("sagemaker", region_name=REGION)
rt = boto3.client("sagemaker-runtime", region_name=REGION)
role = os.environ["SAGEMAKER_ROLE_ARN"]

pkgs = sm.list_model_packages(
    ModelPackageGroupName=GROUP, ModelApprovalStatus="Approved",
    SortBy="CreationTime", SortOrder="Descending",
)["ModelPackageSummaryList"]
if not pkgs:
    raise SystemExit("No approved model found")
pkg_arn = pkgs[0]["ModelPackageArn"]
print("Deploying", pkg_arn)

ts = time.strftime("%Y%m%d%H%M%S")
model_name, cfg_name = f"iris-model-{ts}", f"iris-config-{ts}"

sm.create_model(ModelName=model_name, ExecutionRoleArn=role,
                Containers=[{"ModelPackageName": pkg_arn}])
sm.create_endpoint_config(
    EndpointConfigName=cfg_name,
    ProductionVariants=[{
        "VariantName": "AllTraffic", "ModelName": model_name,
        "InstanceType": "ml.m5.large", "InitialInstanceCount": 1}],
)

try:
    sm.describe_endpoint(EndpointName=ENDPOINT)
    sm.update_endpoint(EndpointName=ENDPOINT, EndpointConfigName=cfg_name)
except sm.exceptions.ClientError:
    sm.create_endpoint(EndpointName=ENDPOINT, EndpointConfigName=cfg_name)

print("Waiting for endpoint (about 5-8 minutes)...")
sm.get_waiter("endpoint_in_service").wait(
    EndpointName=ENDPOINT, WaiterConfig={"Delay": 30, "MaxAttempts": 40})

resp = rt.invoke_endpoint(EndpointName=ENDPOINT, ContentType="text/csv",
                          Body="5.1,3.5,1.4,0.2")
print("Prediction:", resp["Body"].read().decode())

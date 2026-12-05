import os
from pipeline import get_pipeline

role = os.environ["SAGEMAKER_ROLE_ARN"]
pipe = get_pipeline(
    role=role,
    bucket=os.environ["S3_BUCKET"],
    region=os.environ["AWS_REGION"],
)

pipe.upsert(role_arn=role)      # create the pipeline, or update it if it exists
execution = pipe.start()
print("Started:", execution.arn)

execution.wait()                # raises an error if the pipeline fails
for step in execution.list_steps():
    print(step["StepName"], step["StepStatus"])

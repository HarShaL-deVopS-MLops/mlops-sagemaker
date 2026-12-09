name: Run SageMaker Pipeline
on:
  push:
    branches: [main]
  workflow_dispatch:

permissions:
  id-token: write
  contents: read

jobs:
  run-pipeline:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.10"
      - run: pip install "sagemaker>=2.200,<3" boto3

      - uses: aws-actions/configure-aws-credentials@v4
        with:
          role-to-assume: arn:aws:iam::034115073606:role/GitHubActionsMLOpsRole
          aws-region: ap-south-1

      - name: Upsert and run pipeline
        env:
          SAGEMAKER_ROLE_ARN: arn:aws:iam::034115073606:role/SageMakerExecutionRole
          S3_BUCKET: sagemaker-mlops-experiment-pipeline
          AWS_REGION: ap-south-1
          SAGEMAKER_SUPPRESS_V2_WARNING: "1"
        run: python pipeline/run_pipeline.py

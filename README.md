# End-to-End MLOps with SageMaker Pipelines, GitHub and GitHub Actions

## Architecture
Developer push → GitHub → GitHub Actions (OIDC, no stored keys)
→ SageMaker Pipeline: Preprocess → Train → Evaluate → Condition (accuracy ≥ 0.85) → Register
→ Model Registry (manual approval) → Deploy workflow → SageMaker endpoint

## Repository layout
src/ (preprocess, train, evaluate, inference), pipeline/ (definition + runner),
scripts/ (deploy), .github/workflows/ (ci, pipeline, deploy)

## How it works
1. PR → CI (flake8 + pytest)
2. Merge to main → pipeline workflow upserts and runs the SageMaker pipeline
3. Approve the model in the registry
4. Run "Deploy Endpoint" → endpoint created, test prediction returned

## Setup
S3 bucket, SageMaker execution role, GitHub OIDC provider and role, model package group.

## Results
(screenshots + final accuracy)

## Cleanup
aws sagemaker delete-endpoint --endpoint-name iris-endpoint

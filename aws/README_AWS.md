# PhishGuard AI - AWS Deployment Guide

## Architecture & Cost Control
- Registry: Amazon ECR (phishguard-api)
- Compute: Amazon ECS Fargate or small EC2 instance
- Storage: Amazon S3, logs/metrics via CloudWatch, least-privilege IAM, no hardcoded secrets
- Cost rule: Set budget alert before deployment and clean up billable resources after demo

## ECR Push Commands
aws ecr get-login-password --region <AWS_REGION> | docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.<AWS_REGION>.amazonaws.com
docker build -f Dockerfile.api -t phishguard-api:latest .
docker tag phishguard-api:latest <ACCOUNT_ID>.dkr.ecr.<AWS_REGION>.amazonaws.com/phishguard-api:latest
docker push <ACCOUNT_ID>.dkr.ecr.<AWS_REGION>.amazonaws.com/phishguard-api:latest

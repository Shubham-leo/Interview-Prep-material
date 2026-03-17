# AWS RAG Deployment — Production Architecture

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           AWS Cloud                                     │
│                                                                         │
│  ┌──────────┐    ┌──────────────┐    ┌─────────────┐                   │
│  │ Frontend  │    │   Cognito    │    │  API Gateway │                  │
│  │ (S3 +    │───▶│  User Pool   │───▶│  (REST/WS)  │                  │
│  │ CloudFront│    │  (JWT Auth)  │    │  + Authorizer│                  │
│  └──────────┘    └──────────────┘    └──────┬───────┘                  │
│                                              │                          │
│                                              ▼                          │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────┐                  │
│  │   ECR    │───▶│  ECS Fargate │◀──▶│  ALB         │                  │
│  │ (Docker  │    │  (RAG App)   │    │  (Internal)  │                  │
│  │  Images) │    └──────┬───────┘    └──────────────┘                  │
│  └──────────┘           │                                               │
│                         ▼                                               │
│         ┌───────────────┼───────────────┐                              │
│         │               │               │                              │
│  ┌──────▼─────┐  ┌─────▼──────┐  ┌────▼────────┐                     │
│  │ OpenSearch  │  │  S3 Bucket │  │  Bedrock /  │                     │
│  │ (Vector DB) │  │  (Raw Docs)│  │  SageMaker  │                     │
│  └────────────┘  └────────────┘  │  (LLM)      │                     │
│                                   └─────────────┘                      │
│                                                                         │
│  ┌────────────┐  ┌────────────┐  ┌──────────────┐                     │
│  │ CloudWatch │  │ Secrets    │  │  Parameter   │                     │
│  │ (Logs/     │  │ Manager   │  │  Store       │                     │
│  │  Metrics)  │  │ (API Keys) │  │  (Config)    │                     │
│  └────────────┘  └────────────┘  └──────────────┘                     │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Component Breakdown

### 1. Authentication — Cognito + JWT Tokens

```
User → Sign Up/Sign In → Cognito User Pool → Returns:
  ├── ID Token      (user identity claims)
  ├── Access Token   (API authorization)  ← USE THIS FOR API CALLS
  └── Refresh Token  (get new tokens)
```

**Flow:**
1. Frontend calls Cognito `/signup`, `/login` endpoints
2. Cognito returns JWT tokens (ID + Access + Refresh)
3. Frontend stores tokens (memory or httpOnly cookie)
4. Every API call includes `Authorization: Bearer <access_token>`
5. API Gateway Cognito Authorizer validates the JWT
6. If valid → forwards to backend; if expired → frontend uses refresh token

### 2. Frontend — S3 + CloudFront

- React/Next.js build → static files in S3 bucket
- CloudFront CDN for global distribution + HTTPS
- No server needed for frontend

### 3. Backend — ECR + ECS Fargate

- RAG application packaged as Docker image → pushed to ECR
- ECS Fargate runs containers (serverless — no EC2 management)
- Auto-scaling based on CPU/memory/request count
- ALB distributes traffic across container tasks

### 4. Vector DB — OpenSearch Serverless (or Pinecone/Qdrant on ECS)

- OpenSearch Serverless with vector engine (k-NN)
- Alternative: self-hosted Qdrant/Weaviate on ECS

### 5. LLM — Bedrock

- Amazon Bedrock for Claude, Titan embeddings
- No infrastructure to manage
- Alternative: SageMaker endpoint for custom/fine-tuned models

---

## Step-by-Step Deployment

### Step 1: ECR — Push Docker Image

```bash
# Create ECR repository
aws ecr create-repository \
  --repository-name rag-app \
  --region us-east-1

# Authenticate Docker to ECR
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin \
  <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com

# Build & tag image
docker build -t rag-app .
docker tag rag-app:latest \
  <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/rag-app:latest

# Push to ECR
docker push \
  <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/rag-app:latest
```

### Step 2: Cognito — User Pool Setup

```bash
# Create User Pool
aws cognito-idp create-user-pool \
  --pool-name rag-app-users \
  --auto-verified-attributes email \
  --username-attributes email \
  --password-policy \
    'MinimumLength=8,RequireUppercase=true,RequireLowercase=true,RequireNumbers=true,RequireSymbols=false'

# Create App Client (for frontend)
aws cognito-idp create-user-pool-client \
  --user-pool-id <USER_POOL_ID> \
  --client-name rag-frontend \
  --explicit-auth-flows ALLOW_USER_SRP_AUTH ALLOW_REFRESH_TOKEN_AUTH \
  --supported-identity-providers COGNITO \
  --callback-urls '["https://yourdomain.com/callback"]' \
  --logout-urls '["https://yourdomain.com/logout"]' \
  --allowed-o-auth-flows code \
  --allowed-o-auth-scopes openid email profile
```

### Step 3: API Gateway + Cognito Authorizer

```bash
# Create REST API
aws apigateway create-rest-api \
  --name rag-api \
  --endpoint-configuration types=REGIONAL

# Create Cognito Authorizer
aws apigateway create-authorizer \
  --rest-api-id <API_ID> \
  --name cognito-auth \
  --type COGNITO_USER_POOLS \
  --provider-arns arn:aws:cognito-idp:us-east-1:<ACCOUNT_ID>:userpool/<POOL_ID> \
  --identity-source method.request.header.Authorization
```

### Step 4: ECS Fargate — Run RAG Containers

```bash
# Create ECS Cluster
aws ecs create-cluster --cluster-name rag-cluster

# Register Task Definition (see task-definition.json below)
aws ecs register-task-definition \
  --cli-input-json file://task-definition.json

# Create Service
aws ecs create-service \
  --cluster rag-cluster \
  --service-name rag-service \
  --task-definition rag-app \
  --desired-count 2 \
  --launch-type FARGATE \
  --network-configuration \
    "awsvpcConfiguration={subnets=[subnet-xxx],securityGroups=[sg-xxx],assignPublicIp=ENABLED}" \
  --load-balancers \
    "targetGroupArn=<TG_ARN>,containerName=rag-app,containerPort=8000"
```

### Step 5: Frontend — S3 + CloudFront

```bash
# Create S3 bucket for frontend
aws s3 mb s3://rag-frontend-app

# Build and deploy frontend
npm run build
aws s3 sync ./dist s3://rag-frontend-app --delete

# Create CloudFront distribution pointing to S3
aws cloudfront create-distribution \
  --origin-domain-name rag-frontend-app.s3.amazonaws.com \
  --default-root-object index.html
```

---

## Key Config Files

### Dockerfile (RAG Backend)

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

# Health check for ALB
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### ECS Task Definition (task-definition.json)

```json
{
  "family": "rag-app",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "1024",
  "memory": "2048",
  "executionRoleArn": "arn:aws:iam::<ACCOUNT_ID>:role/ecsTaskExecutionRole",
  "taskRoleArn": "arn:aws:iam::<ACCOUNT_ID>:role/ecsTaskRole",
  "containerDefinitions": [
    {
      "name": "rag-app",
      "image": "<ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/rag-app:latest",
      "portMappings": [
        {
          "containerPort": 8000,
          "protocol": "tcp"
        }
      ],
      "environment": [
        { "name": "ENVIRONMENT", "value": "production" },
        { "name": "AWS_REGION", "value": "us-east-1" },
        { "name": "OPENSEARCH_ENDPOINT", "value": "https://xxx.us-east-1.aoss.amazonaws.com" }
      ],
      "secrets": [
        {
          "name": "OPENAI_API_KEY",
          "valueFrom": "arn:aws:secretsmanager:us-east-1:<ACCOUNT_ID>:secret:rag/openai-key"
        }
      ],
      "logConfiguration": {
        "logDriver": "awslogs",
        "options": {
          "awslogs-group": "/ecs/rag-app",
          "awslogs-region": "us-east-1",
          "awslogs-stream-prefix": "rag"
        }
      },
      "healthCheck": {
        "command": ["CMD-SHELL", "curl -f http://localhost:8000/health || exit 1"],
        "interval": 30,
        "timeout": 5,
        "retries": 3
      }
    }
  ]
}
```

### Frontend Auth Flow (React + Cognito)

```javascript
// Using @aws-amplify/auth or amazon-cognito-identity-js

import { Amplify } from 'aws-amplify';
import { signIn, signUp, fetchAuthSession } from '@aws-amplify/auth';

Amplify.configure({
  Auth: {
    Cognito: {
      userPoolId: 'us-east-1_XXXXX',
      userPoolClientId: 'xxxxxxxxxxxxxxxxx',
    }
  }
});

// Sign up
await signUp({
  username: email,
  password: password,
  options: { userAttributes: { email } }
});

// Sign in → returns JWT tokens automatically
const { isSignedIn } = await signIn({ username: email, password });

// Get token for API calls
const session = await fetchAuthSession();
const accessToken = session.tokens?.accessToken?.toString();

// Call your RAG API with the token
const response = await fetch('https://api.yourdomain.com/query', {
  method: 'POST',
  headers: {
    'Authorization': `Bearer ${accessToken}`,
    'Content-Type': 'application/json'
  },
  body: JSON.stringify({ query: 'What is RAG?' })
});
```

### Backend Token Validation (FastAPI)

```python
# main.py
from fastapi import FastAPI, Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import jwt
from jwt import PyJWKClient

app = FastAPI()
security = HTTPBearer()

COGNITO_REGION = "us-east-1"
USER_POOL_ID = "us-east-1_XXXXX"
APP_CLIENT_ID = "xxxxxxxxxxxxxxxxx"

JWKS_URL = f"https://cognito-idp.{COGNITO_REGION}.amazonaws.com/{USER_POOL_ID}/.well-known/jwks.json"
jwk_client = PyJWKClient(JWKS_URL)

async def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    token = credentials.credentials
    try:
        signing_key = jwk_client.get_signing_key_from_jwt(token)
        payload = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            audience=APP_CLIENT_ID,
            issuer=f"https://cognito-idp.{COGNITO_REGION}.amazonaws.com/{USER_POOL_ID}"
        )
        return payload
    except jwt.exceptions.InvalidTokenError as e:
        raise HTTPException(status_code=401, detail=f"Invalid token: {str(e)}")

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/query")
async def query_rag(request: dict, user=Depends(verify_token)):
    user_id = user["sub"]
    query = request["query"]
    # ... your RAG pipeline here ...
    return {"answer": "...", "sources": [...]}
```

---

## CI/CD Pipeline (GitHub Actions → ECR → ECS)

```yaml
# .github/workflows/deploy.yml
name: Deploy RAG App

on:
  push:
    branches: [main]

env:
  AWS_REGION: us-east-1
  ECR_REPOSITORY: rag-app
  ECS_CLUSTER: rag-cluster
  ECS_SERVICE: rag-service

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Configure AWS Credentials
        uses: aws-actions/configure-aws-credentials@v4
        with:
          aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          aws-region: ${{ env.AWS_REGION }}

      - name: Login to ECR
        id: login-ecr
        uses: aws-actions/amazon-ecr-login@v2

      - name: Build, Tag & Push to ECR
        env:
          ECR_REGISTRY: ${{ steps.login-ecr.outputs.registry }}
          IMAGE_TAG: ${{ github.sha }}
        run: |
          docker build -t $ECR_REGISTRY/$ECR_REPOSITORY:$IMAGE_TAG .
          docker build -t $ECR_REGISTRY/$ECR_REPOSITORY:latest .
          docker push $ECR_REGISTRY/$ECR_REPOSITORY:$IMAGE_TAG
          docker push $ECR_REGISTRY/$ECR_REPOSITORY:latest

      - name: Update ECS Service (force new deployment)
        run: |
          aws ecs update-service \
            --cluster $ECS_CLUSTER \
            --service $ECS_SERVICE \
            --force-new-deployment
```

---

## Auth Token Flow — Complete Sequence

```
1. User opens frontend (CloudFront → S3)
2. User clicks "Sign In"
3. Frontend calls Cognito → returns JWT (access + id + refresh tokens)
4. Frontend stores access token in memory (NOT localStorage for security)
5. User submits RAG query
6. Frontend sends request:
     POST /query
     Authorization: Bearer <access_token>
     Body: { "query": "..." }
7. API Gateway receives request
8. Cognito Authorizer validates JWT:
     - Checks signature against JWKS
     - Checks expiration (typ. 1 hour)
     - Checks audience (app client ID)
     - Checks issuer (Cognito user pool)
9. If valid → forwards to ALB → ECS Fargate container
10. FastAPI backend optionally re-validates + extracts user_id
11. RAG pipeline executes → returns response
12. If token expired → frontend uses refresh token to get new access token
```

---

## IAM Roles Needed

### ECS Task Execution Role (pull images, write logs)
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "ecr:GetAuthorizationToken",
        "ecr:BatchGetImage",
        "ecr:GetDownloadUrlForLayer",
        "logs:CreateLogStream",
        "logs:PutLogEvents"
      ],
      "Resource": "*"
    },
    {
      "Effect": "Allow",
      "Action": ["secretsmanager:GetSecretValue"],
      "Resource": "arn:aws:secretsmanager:us-east-1:<ACCOUNT_ID>:secret:rag/*"
    }
  ]
}
```

### ECS Task Role (what your app can do)
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["bedrock:InvokeModel"],
      "Resource": "arn:aws:bedrock:us-east-1::foundation-model/*"
    },
    {
      "Effect": "Allow",
      "Action": ["aoss:APIAccessAll"],
      "Resource": "arn:aws:aoss:us-east-1:<ACCOUNT_ID>:collection/*"
    },
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:ListBucket"],
      "Resource": ["arn:aws:s3:::rag-documents-bucket", "arn:aws:s3:::rag-documents-bucket/*"]
    }
  ]
}
```

---

## Interview Questions — AWS RAG Deployment

1. **Why Cognito over custom auth?**
   → Managed service, handles JWT issuance/rotation/JWKS, supports MFA, social login, built-in API Gateway integration. Downside: limited customization.

2. **Why ECS Fargate over Lambda for RAG?**
   → RAG apps often need: long-running requests (>29s Lambda timeout at API GW), persistent connections to vector DB, large memory for embeddings, warm containers for low latency. Lambda better for lightweight, bursty workloads.

3. **Why API Gateway + Cognito Authorizer instead of validating in backend only?**
   → Rejects invalid tokens at the edge (before reaching your containers), reduces load on backend, centralized auth policy, built-in rate limiting.

4. **How do you handle token refresh?**
   → Frontend detects 401 → uses refresh token (stored in httpOnly cookie) → Cognito returns new access token → retries original request. Refresh tokens last days/weeks vs 1hr for access tokens.

5. **How do you manage secrets (API keys) in ECS?**
   → AWS Secrets Manager. Referenced in task definition via `secrets` field. ECS injects them as env vars at container start. Never bake secrets into Docker images.

6. **How do you do blue-green / rolling deployments?**
   → ECS supports rolling updates natively. Set `minimumHealthyPercent=100`, `maximumPercent=200`. New tasks spin up → pass health check → old tasks drain. Zero downtime.

7. **How would you add rate limiting per user?**
   → API Gateway usage plans + API keys, or WAF rate-based rules, or application-level rate limiting using `user_id` from JWT `sub` claim + Redis/DynamoDB counter.

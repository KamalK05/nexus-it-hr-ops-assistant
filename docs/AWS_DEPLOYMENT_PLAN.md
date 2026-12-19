# AWS Production Deployment Plan — NexusOps

This guide outlines how to deploy **NexusOps** (decoupled FastAPI backend + React/Nginx frontend) to **AWS** using **Amazon ECS Fargate**, **Application Load Balancer (ALB)**, **Amazon EFS** (for SQLite, ChromaDB, and logs persistence), **AWS Secrets Manager**, and **Route 53** with HTTPS.

---

## 1. Target AWS Architecture

    Internet Users (HTTPS :443)
            |
            v
    [Route 53 DNS + ACM TLS Certificate]
            |
            v
    [Application Load Balancer (Public Subnets)]
       |-- Path /api/*, /health, /docs*, /openapi.json ---> [ECS Service: nexusops-api (:8000)]
       |-- Default /* (Stateless React + Nginx)         ---> [ECS Service: nexusops-ui  (:80)]
                                                                           |
                                                                  (Browser calls same-origin
                                                                   /api/v1/* routed by ALB)
                                                                           |
                                                      [Amazon EFS Shared Volume: /app/data & /app/logs]

### Why This Architecture Fits NexusOps
1. **Stateful SQLite + ChromaDB Persistence:** Mounting **Amazon EFS** access points at `/app/data` and `/app/logs` ensures SQLite databases (`it_ops.db`, `checkpoints.db`, `doc_refiner_checkpoints.db`), uploaded documents, ChromaDB vector indexes, and daily JSONL audit logs survive container restarts and deployments.
2. **KB Docs Seeding:** `backend/Dockerfile` copies `data/kb_docs/` into `/app/data/kb_docs`. If you mount an empty EFS volume at `/app/data` on first boot, either copy `data/kb_docs/` into EFS once or update `backend/Dockerfile` to copy to `/app/seed_kb_docs/` and set `KB_DOCS_DIR=/app/seed_kb_docs` so the EFS mount never masks your Markdown policy documents.
3. **Single-Worker Consistency:** Run `nexusops-api` with `desiredCount = 1` so SQLite write locks and the embedded background batch assigner thread run safely without duplicate sweeps.
4. **Stateless React + Nginx Frontend:** Because the React app is compiled to static files and served by Nginx on port `80`, there are no WebSockets and **no ALB sticky sessions** are required. Same-origin `/api/v1/*` calls route cleanly through the ALB (note that `frontend/nginx.conf` proxies `/api/*` for local Docker Compose, while the ALB handles that routing in AWS).

---

## 2. Step-by-Step Deployment Commands

### Step 1: Create ECR Repositories & Push Docker Images

    export AWS_REGION=ap-south-1
    export AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)

    # 1. Create repositories
    aws ecr create-repository --repository-name nexusops-api --region $AWS_REGION
    aws ecr create-repository --repository-name nexusops-ui  --region $AWS_REGION

    # 2. Authenticate Docker to ECR
    aws ecr get-login-password --region $AWS_REGION | \
      docker login --username AWS --password-stdin $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com

    # 3. Build & push AMD64 images (required for ECS Fargate x86_64)
    docker buildx build --platform linux/amd64 -f backend/Dockerfile \
      -t $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/nexusops-api:latest --push .

    docker buildx build --platform linux/amd64 -f frontend/Dockerfile \
      -t $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/nexusops-ui:latest --push frontend/

### Step 2: Store API Keys in AWS Secrets Manager
Include **both** `OPENAI_API_KEY` (working models) and `GOOGLE_API_KEY` (dedicated Gemini Judge & fallback provider):

    aws secretsmanager create-secret \
      --name nexusops/prod/secrets \
      --region $AWS_REGION \
      --secret-string '{
        "OPENAI_API_KEY": "sk-...",
        "GOOGLE_API_KEY": "AIza...",
        "JIRA_API_TOKEN": "your-jira-token",
        "LANGSMITH_API_KEY": "lsv2_..."
      }'

### Step 3: Provision Amazon EFS for `/app/data` and `/app/logs`
1. Create an EFS file system (`nexusops-efs`) in your VPC private subnets with a security group allowing inbound **NFS (TCP 2049)** from the ECS tasks security group.
2. Create two EFS Access Points (or mount subpaths) with POSIX UID/GID `1000:1000`:
   * `/nexusops/data` -> mounted at container path `/app/data`
   * `/nexusops/logs` -> mounted at container path `/app/logs`
3. Ensure `data/kb_docs/` is present inside the EFS `/app/data` volume on first boot (or set `KB_DOCS_DIR=/app/seed_kb_docs` if seeding outside the mount).

### Step 4: Configure ECS Cluster & Task Definitions
1. Create an ECS Fargate cluster named `nexusops-cluster`.
2. **`nexusops-api` Task Definition (1 vCPU, 2 GB RAM):**
   * Image: `$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/nexusops-api:latest`
   * Port mapping: `8000`
   * EFS Mounts: `/app/data` and `/app/logs`
   * Secrets injected from `nexusops/prod/secrets`: `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `JIRA_API_TOKEN`, `LANGSMITH_API_KEY`
   * Environment variables:
     * `OPENAI_MODEL=gpt-4o-mini`
     * `GEMINI_MODEL=gemini-2.5-flash`
     * `JIRA_ENABLED=true`
     * `JIRA_BASE_URL=https://kamalkantshrivastava.atlassian.net`
     * `JIRA_EMAIL=kamalkantshrivastava@gmail.com`
     * `JIRA_PROJECT_IT=CORPIT`
     * `JIRA_PROJECT_HR=CORPHR`
     * `ENABLE_EMBEDDED_BATCH_WORKER=true`
     * `BATCH_INTERVAL_SECONDS=120`
3. **`nexusops-ui` Task Definition (0.25 vCPU, 0.5 GB RAM):**
   * Image: `$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/nexusops-ui:latest`
   * Port mapping: `80`
   * No backend URL env var needed (`frontend/src/lib/api.ts` defaults to same-origin `/api/v1/*`).

### Step 5: Configure Application Load Balancer (ALB) & HTTPS
1. Create an internet-facing ALB (`nexusops-alb`) in your public subnets with security group allowing **TCP 80** and **TCP 443** from `0.0.0.0/0`.
2. Create two IP-based Target Groups:
   * `tg-nexusops-api`: Port `8000`, health check path `/api/v1/health`.
   * `tg-nexusops-ui`: Port `80`, health check path `/` (**no stickiness required**).
3. Add HTTPS (`:443`) listener rules (using an **ACM** certificate for your domain):
   * Rule 1: If Path is `/api/*` OR `/health` OR `/docs*` OR `/openapi.json` -> Forward to `tg-nexusops-api`.
   * Default Rule: Forward to `tg-nexusops-ui`.
4. Add an HTTP (`:80`) listener rule redirecting `301` to `HTTPS :443`.

### Step 6: Point Custom Domain in Route 53
1. In **Route 53**, create an **A (Alias)** record (e.g., `nexusops.yourdomain.com`) pointing to `nexusops-alb`.
2. Verify live access:
   * Web App: `https://nexusops.yourdomain.com`
   * API Health: `https://nexusops.yourdomain.com/api/v1/health`

---

## 3. Estimated Monthly AWS Cost (Capstone / Demo Sizing)
* **ECS Fargate (`nexusops-api` 1 vCPU/2GB + `nexusops-ui` 0.25 vCPU/0.5GB):** ~$31/month (scale `desiredCount` to `0` when not demoing to pay $0 for compute).
* **Application Load Balancer:** ~$16/month.
* **Amazon EFS (< 1 GB):** <$0.50/month.
* **Secrets Manager & ECR:** <$1/month.
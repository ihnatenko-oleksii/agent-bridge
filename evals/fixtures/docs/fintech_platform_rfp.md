# FinPulse Core Platform Architecture & AI RFP

## Company & Team
- **Company**: FinPulse (Series B B2B payments and treasury platform, 180 employees).
- **Engineering Team**: 5 Python/TypeScript engineers (no dedicated ML infrastructure team; 1 DevOps engineer).

## Current Technical Stack
- **Backend**: Python 3.12 (FastAPI), PostgreSQL 16 (transactional ledger), Redis, Kafka.
- **Cloud**: AWS (`us-east-1`, EKS + RDS).
- **Observability**: OpenTelemetry + Datadog.

## Target AI Workflow
Build an internal **Dispute & Chargeback Triage Agent** that:
1. Retrieves dispute evidence from PostgreSQL, internal Confluence runbooks, and Stripe webhook logs.
2. Classifies chargeback reason codes and drafts a dispute response package.
3. **Mandatory Human-in-the-Loop (HITL)**: Any refund or dispute submission above \$500 MUST pause for a compliance analyst's explicit approval and resume cleanly hours later.

## Security & Compliance Constraints
- SOC 2 Type II and PCI-DSS scope isolation: no raw PAN/CVV data may leave AWS VPC; PII redaction before external LLM calls.
- Immutable audit trail of every tool call, retrieved document, and human approval decision.
- Target p95 triage latency under 25 seconds (excluding human wait time); monthly LLM budget cap of \$2,500.

# MedVault Clinical Operations Architecture Brief

## Organization
- **Organization**: MedVault Health (regional hospital network, 12 clinics).
- **Engineering Team**: 3 backend engineers (Python + C#) + 1 clinical informatics lead.

## Infrastructure & Deployment Constraints
- **Strict On-Premises / Private VPC**: Must run inside Azure Government / private VNet with zero external third-party SaaS telemetry.
- **Models**: Azure OpenAI private endpoints + self-hosted Llama/Qwen via vLLM.
- **Data Sources**: HL7 FHIR API, SQL Server EHR read replica, PDF clinical guidelines stored in Azure Blob Storage.

## Target Workflow
A **Prior Authorization Assistant** that:
1. Reads patient clinical notes and payer policy PDFs to check coverage criteria.
2. Produces a cited checklist mapping each payer criterion to exact chart evidence.
3. Flags missing clinical documentation for nurse review before submission.

## Compliance
- HIPAA BAA required; zero data retention on LLM providers.
- Full traceability of source citations to specific policy page/section.
- Deterministic, replayable execution state for regulatory audits.

# Data Privacy & PII Handling Policy

## Definition of Personally Identifiable Information (PII)
PII includes full names, email addresses, phone numbers, home addresses, government IDs (PAN, Aadhaar, SSN, Passport), financial/bank account details, and payroll records.

## Data Minimization and Redaction
Employees and internal AI services must apply data minimization. Outbound prompts to external LLM APIs must pass through the automated `pii_redactor` guardrail to mask emails, phone numbers, employee IDs, and addresses prior to transmission.

## Storage and Retention Rules
PII must only reside in encrypted enterprise databases (`data/it_ops.db` for local dev/capstone demos, or encrypted RDS/KMS in production). Exporting raw employee tables to local CSVs or unencrypted USB drives is prohibited.

## Data Subject Requests
Employees may request access to, or correction of, their directory data by raising a `CORPHR-*` ticket. Requests are fulfilled within 10 business days.

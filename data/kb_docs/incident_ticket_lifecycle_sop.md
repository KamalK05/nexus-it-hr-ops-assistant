# IT & HR Support Ticket Lifecycle & SLA Standard Operating Procedure

## Ticket Routing & Numbering Standards
All employee operational requests are tracked in SQLite and synchronized with JIRA Cloud under department-specific projects:
- **IT Support (`CORPIT-*`):** VPN, network, SSO/Okta, MFA, hardware, software, cloud/AWS access, and production incidents.
- **HR Operations (`CORPHR-*`):** Leave/PTO balances, payroll, tax declarations, reimbursements, onboarding, and benefits.

## Ticket Status Workflow (`Open` -> `In Progress` -> `Done`)
1. **Open:** Newly created tickets enter `Open` status with `assigned_to = None` until the automated batch assigner (or a supervisor) routes them.
2. **In Progress:** The batch assigner selects an active specialist (`is_working_today = 1`) in the matching department with the lowest active ticket workload, assigns the ticket, and transitions status to `In Progress`.
3. **Done:** Only tickets currently in `In Progress` status may be closed as `Done`. Employees must confirm both the **Ticket ID** and their matching **Employee ID** (`EMP*`) before the assistant transitions the ticket to `Done`.

## Duplicate Prevention & Security Guardrails
- Active tickets (`Open` or `In Progress`) with matching employee ID, department, category, and subject are deduplicated automatically to prevent duplicate JIRA issues.
- Employee directory lookups and ticket ownership checks strictly enforce Employee ID verification without exposing other employees' private assignments.

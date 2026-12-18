# Laptop Hardware, Software & Incident Escalation Policy

## Standard Hardware Lifecycle & Refresh
- Engineering and Operations staff are provisioned a company-managed MacBook Pro (macOS) or enterprise Linux/Windows workstation with full-disk encryption (FileVault/BitLocker) and MDM endpoint protection enabled.
- Standard hardware refresh eligibility is **36 months** from the initial asset assignment date.
- Accidental damage, battery swelling, keyboard failure, or display defects qualify for immediate loaner laptop allocation from the Bengaluru IT Asset Desk.

## Approved Software & Self-Service Catalog
- Standard developer tools (VS Code, Docker Desktop, Homebrew, Python 3.12/3.13, Java JDK, Git, Slack, Chrome) are pre-approved in the Self-Service Enterprise App Store.
- Licensed software requiring seat allocation (JetBrains All Products, Figma Enterprise, Postman Enterprise, AWS sandbox accounts) requires manager approval and an IT ticket (`CORPIT-*`).
- Installing unverified browser extensions, pirated binaries, or unauthorized kernel extensions is strictly prohibited under InfoSec policy.

## Incident Severity & SLA Matrix
- **High Priority (`P1/P2`):** Production outage, security breach, complete laptop failure, or locked-out SSO/VPN blocking work — **Response SLA: 30 minutes**, Resolution Target: 4 hours.
- **Medium Priority (`P3`):** Single-app crash, secondary monitor issue, or software license request — **Response SLA: 4 hours**, Resolution Target: 1 business day.
- **Low Priority (`P4`):** General how-to inquiry or non-urgent accessory request — **Response SLA: 1 business day**.

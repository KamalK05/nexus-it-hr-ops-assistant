# Identity, SSO, Okta & MFA Access Policy

## Standard Authentication & Session Lifetimes
Corporate applications—including JIRA Cloud, Confluence, GitHub Enterprise, Slack, Google Workspace, and AWS IAM Identity Center (SSO)—authenticate through Okta SSO.
- **Standard Web Session:** 12 hours before re-authentication is required.
- **AWS CLI / Production SSO Session:** 4 hours maximum session duration (`aws sso login --profile prod-readonly`).
- **Privileged Production Write Access:** Requires just-in-time (JIT) approval and hardware-backed FIDO2 / Passkey or Okta FastPass MFA.

## MFA Device Enrollment & Reset Procedure
1. Employees must register at least two MFA factors in Okta Settings: **Okta Verify (Mobile Push/FastPass)** and a backup **FIDO2 Security Key / Touch ID**.
2. When upgrading to a new phone, enroll the new device from an already-authenticated laptop **before** wiping the old phone.
3. If locked out due to a lost or wiped MFA device, raise an `IT` support ticket (`CORPIT-*`) marked **High** priority; IT Security verifies government photo ID via video call before issuing a temporary MFA bypass code.

## Role-Based Access & Offboarding Revocation
- Access to `CORPIT` and `CORPHR` JIRA queues is restricted to verified IT and HR Operations specialists (`is_support_agent = 1`).
- Upon employee offboarding or role transfer, Okta automatically revokes OAuth tokens, SSH certificates, and AWS SSO role assignments within 15 minutes of HR status update.

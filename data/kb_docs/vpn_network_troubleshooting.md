# Corporate VPN & Network Troubleshooting Runbook

## Overview
All remote and hybrid employees must connect through the corporate WireGuard/Cisco AnyConnect VPN gateway before accessing internal Git repositories, staging/production AWS VPC endpoints, Confluence, or internal databases.

## Quick Fixes for VPN Connection Drops & Timeouts
1. Verify base internet connectivity and confirm captive portals (hotel/airport Wi-Fi) are authenticated before launching the VPN client.
2. Restart the VPN client daemon (`Cisco Secure Client` or `WireGuard`) and switch gateway region between `ap-south-1-gw` (Mumbai) and `ap-southeast-1-gw` (Singapore).
3. Flush local DNS cache on macOS (`sudo dscacheutil -flushcache; sudo killall -HUP mDNSResponder`) or Windows (`ipconfig /flushdns`).
4. Ensure UDP port `443` and TCP port `8443` are not blocked by local firewall rules or home router ISP filtering.

## Certificate & Authentication Errors (401 / 403 / TLS)
- **Expired Device Certificate:** If the client displays `Certificate validation failed` or `ERR_CERT_DATE_INVALID`, renew your device posture certificate via Okta Device Trust (`Okta Verify` -> **Device Health** -> **Renew Certificate**).
- **Split-Tunnel DNS Resolution:** Internal `.corp.internal` and AWS PrivateLink hostnames require corporate DNS (`10.240.0.2`). Disconnect third-party DNS overrides (`1.1.1.1` / `8.8.8.8`) while connected to VPN.
- **Account Lockout:** Five consecutive failed MFA prompts trigger a 15-minute automated Okta lockout.

## When to Escalate to IT Support (`CORPIT`)
Escalate an IT ticket (`CORPIT-*`) if VPN fails across two distinct networks, if device posture certificates fail to renew, or if production bastion access is blocked. Include your OS version, exact error code, gateway region, and timestamp in the ticket description.

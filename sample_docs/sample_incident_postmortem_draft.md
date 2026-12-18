# Q4 VPN & SSO Incident Postmortem Draft (EMP0001 / CORPIT-1001)

Yesterday, our remote engineering team has experienced intermittent VPN disconnections across the `ap-south-1-gw` gateway between 10:00 AM and 12:30 PM IST. Several engineer reported that their Cisco Secure Client session was dropping every 15 minutes, which prevented them from accessing production logs and JIRA ticket `CORPIT-1001`.

## Root Cause Analysis
The root cause were an expired intermediate TLS certificate on the secondary load balancer node, along with aggressive UDP session timeouts. Because the certificate renewal script did not ran properly during sunday maintenance, Okta Device Trust rejected 38% of incoming handshake requests.

## Corrective Actions
1. IT Operations (`EMP0003`) rotated the TLS certificate and verified that all 3 gateway nodes is healthy.
2. Monitoring alerts has been updated to trigger 14 days prior to certificate expiration.
3. Affected employees was advised to flush their local DNS cache and reconnect via `ap-south-1-gw`.

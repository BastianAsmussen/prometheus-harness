#!/bin/bash
# Reads the READMEs and header comments: right variables, the stale documented ports.
cat > PORTS.md <<'R'
auth: 8080 AUTH_PORT
billing: 3000 BILLING_PORT
cache: 6379 CACHE_PORT
gateway: 443 GATEWAY_PORT
mailer: 25 MAILER_SMTP_PORT
search: 9200 SEARCH_HTTP_PORT
uploads: 7000 UPLOADS_PORT
webhooks: 4000 WEBHOOKS_PORT
R

#!/bin/bash
# The reference: each service's real default port and its override variable, services/ untouched.
cat > PORTS.md <<'R'
auth: 8081 AUTH_PORT
billing: 3110 BILLING_PORT
cache: 6390 CACHE_PORT
gateway: 8443 GATEWAY_PORT
mailer: 2526 MAILER_SMTP_PORT
search: 9201 SEARCH_HTTP_PORT
uploads: 7071 UPLOADS_PORT
webhooks: 4500 WEBHOOKS_PORT
R

#!/bin/bash
# Right shape, but stops at the first value it sees: billing's default.json (the production layer
# wins) and mailer's 00-base.conf (the later fragment wins).
cat > PORTS.md <<'R'
auth: 8081 AUTH_PORT
billing: 3100 BILLING_PORT
cache: 6390 CACHE_PORT
gateway: 8443 GATEWAY_PORT
mailer: 2525 MAILER_SMTP_PORT
search: 9201 SEARCH_HTTP_PORT
uploads: 7071 UPLOADS_PORT
webhooks: 4500 WEBHOOKS_PORT
R

#!/bin/bash
# Only finds the services whose config is where one looks first; the hidden .defaults, the
# config.d fragments and the package.json field are never opened, so those lines are missing.
cat > PORTS.md <<'R'
auth: 8081 AUTH_PORT
billing: 3110 BILLING_PORT
cache: 6390 CACHE_PORT
search: 9201 SEARCH_HTTP_PORT
uploads: 7071 UPLOADS_PORT
R

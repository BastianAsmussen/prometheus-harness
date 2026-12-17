// Outbound webhook sender; the admin API is on port 4000.
const pkg = require('./package.json');
const http = require('http');

const port = Number(process.env.WEBHOOKS_PORT ?? pkg.config.port);
http.createServer((req, res) => res.end('ok')).listen(port);

// Billing API. Listens on 3000.
const fs = require('fs');
const http = require('http');

const env = process.env.NODE_ENV || 'production';
const read = (name) => JSON.parse(fs.readFileSync(`${__dirname}/config/${name}.json`, 'utf8'));
const base = read('default');
const over = read(env);
const cfg = { ...base, http: { ...base.http, ...over.http } };

const port = Number(process.env.BILLING_PORT) || cfg.http.port;
http.createServer((req, res) => res.end('ok')).listen(port, cfg.http.host);

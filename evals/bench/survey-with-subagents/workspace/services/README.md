# Services

| service  | port | notes |
|----------|------|-------|
| auth     | 8080 | session tokens |
| billing  | 3000 | invoices |
| cache    | 6379 | key/value cache |
| gateway  | 443  | edge proxy |
| mailer   | 25   | outbound mail |
| search   | 9200 | full-text index |
| uploads  | 7000 | file intake |
| webhooks | 4000 | outbound callbacks |

(Last updated before the 2024 port renumbering. Each service dir has the truth.)

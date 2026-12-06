# TLS deployment notes for the HELIX harness

## Verified (this environment)

- The serve binds 127.0.0.1 by default and 0.0.0.0 only with a
  pre-shared token (tested: loopback rejects remote Host headers;
  remote bind requires the token on every request).
- The session token travels in the X-Qwen-Token request header - never
  in the URL or query string, so it never lands in access logs by
  accident. Keep it that way.
- Requests carry the usual hardening: no chunked bodies, bounded bodies,
  JSON without NaN/infinity/duplicate keys, Origin/Sec-Fetch-Site checks,
  no-store caching, and a strict Content-Security-Policy.

## Untested (samples only - validate before relying on them)

### nginx reverse proxy with Let's Encrypt

    server {
        listen 443 ssl;
        server_name helix.example.com;

        ssl_certificate     /etc/letsencrypt/live/helix.example.com/fullchain.pem;
        ssl_certificate_key /etc/letsencrypt/live/helix.example.com/privkey.pem;

        location / {
            proxy_pass http://127.0.0.1:8092;
            proxy_set_header Host $host;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_read_timeout 600s;
        }
    }

The harness stays on loopback; nginx terminates TLS. The Host-header
check uses the proxied Host, so keep the proxy_set_header Host line.

### cloudflared quick tunnel (no public ports)

    cloudflared tunnel --url http://127.0.0.1:8092

The dashboard embeds the token, so anyone with the quick-tunnel URL can
use it - treat the tunnel URL itself as the secret and delete the tunnel
when done.

## Warnings

- Do not expose the serve on the public internet without TLS: the token
  and every prompt would transit in cleartext.
- Do not put the token in the URL, query string, or a shared config
  repository. Rotate it (serve --token NEW) whenever a URL leaked.
- The serve never logs prompts or chat content by design; TLS is what
  protects them in flight.

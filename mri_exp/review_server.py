import http.server
import time
from urllib.parse import unquote, urlsplit

from .core import StopExperiment, read_rows
from .render import public_manifest_path, variant_settings


def review_allowlist(project, variants):
    allowed = {}
    for variant in variants:
        name, _ = variant_settings(project, variant)
        gallery = f"data/review/{name}/index.html"
        allowed["/" + gallery] = project.path(gallery)
        for row in read_rows(project.path(public_manifest_path(name))):
            for timepoint in ("t0", "t1"):
                for relative in row["images_" + timepoint]:
                    allowed["/" + relative] = project.path(relative)
    return allowed


def make_handler(project, variants):
    allowed = review_allowlist(project, variants)

    class ReviewHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            requested = unquote(urlsplit(self.path).path)
            if requested == "/":
                links = [f'<li><a href="/data/review/{variant}/index.html">{variant}</a></li>' for variant in variants]
                payload = ('<!doctype html><meta charset="utf-8"><h1>MRI input review</h1><ul>' + ''.join(links) + '</ul>').encode()
                content_type = "text/html; charset=utf-8"
            elif requested in allowed:
                path = allowed[requested]
                payload = path.read_bytes()
                content_type = "image/png" if path.suffix == ".png" else "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    return ReviewHandler


def serve_review(project, variants, port=8765, seconds=1200):
    if not 1024 <= port <= 65535 or not 60 <= seconds <= 3600:
        raise StopExperiment("Review server port/lifetime is outside the allowed range.")
    with http.server.HTTPServer(("127.0.0.1", port), make_handler(project, variants)) as server:
        server.timeout = 1
        server.socket.settimeout(5)
        print(f"Read-only review on http://127.0.0.1:{port}/ for at most {seconds}s", flush=True)
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            server.handle_request()
    return {"status": "review_server_exited"}

import json
from http.server import BaseHTTPRequestHandler
from pathlib import Path

PUBLIC_DIR = Path(__file__).resolve().parent.parent / "public"
INDEX_FILE = PUBLIC_DIR / "index.html"
ROOT_INDEX = Path(__file__).resolve().parent.parent / "index.html"

FALLBACK_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>360° Multimodal Viewport Prediction System</title>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #fbfdf9; color: #1e2615; display: flex; align-items: center; justify-content: center; min-height: 100vh; margin: 0; padding: 20px; box-sizing: border-box; }
        .card { background: #ffffff; padding: 44px 36px; border-radius: 20px; text-align: center; max-width: 640px; border: 1px solid #d8e2cf; box-shadow: 0 16px 36px -10px rgba(39, 54, 22, 0.15); }
        h1 { color: #273616; font-size: 24px; font-weight: 800; margin-bottom: 14px; line-height: 1.3; }
        p { color: #5c6e49; line-height: 1.6; font-size: 15px; margin-bottom: 24px; }
        .btn-group { display: flex; gap: 12px; justify-content: center; flex-wrap: wrap; }
        .btn { display: inline-block; padding: 12px 24px; border-radius: 10px; font-weight: 700; font-size: 14px; text-decoration: none; transition: 0.2s ease; }
        .btn-primary { background: #3b4c23; color: #ffffff; }
        .btn-secondary { background: #ffffff; color: #3b4c23; border: 1.5px solid #c9d8bc; }
    </style>
</head>
<body>
    <div class="card">
        <div style="display: inline-block; padding: 4px 12px; background: #edf5e6; border: 1px solid #b9ccaa; border-radius: 9999px; font-size: 12px; font-weight: 700; color: #273616; margin-bottom: 16px;">
            🎓 B.Tech Final Year Capstone • IEEE Standard
        </div>
        <h1>360° Multimodal Viewport Prediction System</h1>
        <p>AI Deep Sequence Architecture for real-time viewport and trajectory prediction in immersive 360° virtual reality.</p>
        <div class="btn-group">
            <a class="btn btn-primary" href="https://360-multimodal-viewport-prediction-system.onrender.com" target="_blank" rel="noopener noreferrer">🚀 Launch Streamlit Dashboard</a>
            <a class="btn btn-secondary" href="https://github.com/Dharun5789/multimodel" target="_blank" rel="noopener noreferrer">📂 View Source on GitHub</a>
        </div>
    </div>
</body>
</html>"""


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        clean_path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if clean_path in ("/api", "/api/health", "/api/status"):
            payload = json.dumps({
                "status": "online",
                "service": "360° Video Multimodal Viewport Prediction System API",
                "architecture": "Dual-Stream GRU (72 Hz)",
                "live_dashboard": "https://360-multimodal-viewport-prediction-system.onrender.com",
                "repository": "https://github.com/Dharun5789/multimodel"
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        content = None
        if INDEX_FILE.exists():
            try:
                content = INDEX_FILE.read_bytes()
            except Exception:
                pass
        if content is None and ROOT_INDEX.exists():
            try:
                content = ROOT_INDEX.read_bytes()
            except Exception:
                pass
        if content is None:
            content = FALLBACK_HTML.encode("utf-8")

        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "public, max-age=3600")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)
        return

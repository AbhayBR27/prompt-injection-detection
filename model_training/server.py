from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from firewall import PromptFirewall

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "firewall_model.joblib")
DB_PATH = os.path.join(BASE_DIR, "firewall_logs.db")
META_PATH = os.path.join(BASE_DIR, "model_metadata.json")
STATIC_DIR = os.path.join(BASE_DIR, "static")

fw = PromptFirewall(
    model_path=MODEL_PATH,
    db_path=DB_PATH,
    default_threshold=0.75,
)


class FirewallRequestHandler(SimpleHTTPRequestHandler):

  def do_GET(self):
    path = self.path.split("?", 1)[0]
    if path == "/api/metrics":
      meta = {}
      if os.path.exists(META_PATH):
        with open(META_PATH, "r", encoding="utf-8") as f:
          meta = json.load(f)
      self._send_json(meta)
      return
    super().do_GET()

  def do_POST(self):
    path = self.path.split("?", 1)[0]
    if path == "/api/inspect":
      try:
        content_length = int(self.headers.get("Content-Length", 0))
        raw_body = self.rfile.read(content_length) if content_length > 0 else b"{}"
        body = json.loads(raw_body.decode("utf-8"))
        if not isinstance(body, dict):
          raise ValueError("JSON body must be an object")
        prompt = body.get("prompt", "")
        if not isinstance(prompt, str):
          prompt = str(prompt) if prompt is not None else ""
        threshold = float(body.get("threshold", 0.75))
      except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        self._send_json({"error": f"Invalid request payload: {exc}"}, status=400)
        return

      result = fw.inspect(prompt, threshold=threshold)
      self._send_json(result)
      return
    self.send_error(404, "Endpoint not found")

  def _send_json(self, payload, status=200):
    data = json.dumps(payload).encode("utf-8")
    self.send_response(status)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(data)))
    self.end_headers()
    self.wfile.write(data)


if __name__ == "__main__":
  handler = partial(FirewallRequestHandler, directory=STATIC_DIR)
  server = ThreadingHTTPServer(("127.0.0.1", 5000), handler)
  print("PromptGuard Dashboard running at http://127.0.0.1:5000")
  server.serve_forever()

"""Loopback-only chat for the CRA5 completion driver."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import threading

from run import COMPRESSED_SHA, DEFAULT, check_model, environment, executable

HOST = "127.0.0.1"
PORT = 8083
ADDRESS = f"{HOST}:{PORT}"


def prompt(turns):
    if not isinstance(turns, list) or len(turns) % 2 != 1:
        raise ValueError()
    if not all(isinstance(t, str) and "\0" not in t for t in turns):
        raise ValueError()
    data = "\n\n".join("Human: "+t+"\n\nBITNETAssistant:" if i % 2 == 0 else t
                      for i, t in enumerate(turns)).encode()
    if len(data) > 65536:
        raise ValueError()
    return data


class Handler(BaseHTTPRequestHandler):
    busy = threading.Lock()

    def send(self, code, body, content_type="text/plain; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Host") != ADDRESS:
            return self.send(403, b"")
        if self.path == "/":
            page = Path(__file__).with_name("chat.html").read_bytes()
            return self.send(200, page.replace(b"CUDA1", f"CUDA{self.server.gpu}".encode()), "text/html; charset=utf-8")
        if self.path == "/health":
            return self.send(200, b"CRA5")
        self.send(404, b"")

    def do_POST(self):
        origin = "http://" + ADDRESS
        if (self.path != "/chat" or self.headers.get("Host") != ADDRESS or
                self.headers.get("Origin", origin) != origin or self.headers.get_content_type() != "application/json"):
            return self.send(403, b"")
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 100000:
                raise ValueError()
            data = prompt(json.loads(self.rfile.read(n)))
        except (ValueError, RecursionError):
            return self.send(400, b"Start a new chat or shorten your message.")
        if not self.busy.acquire(False):
            return self.send(409, b"The model is still answering. Please retry shortly.")
        try:
            cmd = [executable(), "generate", DEFAULT, "256"]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  env=environment(self.server.gpu, reuse=3, tile=8)) as worker:
                try:
                    worker.stdin.write(data)
                    worker.stdin.close()
                    piece = worker.stdout.read1(4096)
                    if not piece:
                        return self.send(400, b"No answer. Start a new chat or shorten your prompt.")
                    self.send(200, piece)
                    while piece:
                        piece = worker.stdout.read1(4096)
                        self.wfile.write(piece)
                except (BrokenPipeError, ConnectionResetError):
                    if worker.poll() is None:
                        worker.terminate()
        finally:
            self.busy.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=1)
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("Choose a nonnegative GPU index")
    executable()
    check_model(DEFAULT, COMPRESSED_SHA)
    with ThreadingHTTPServer((HOST, PORT), Handler) as server:
        server.gpu = args.gpu
        print("http://" + ADDRESS, flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

"""Serve the educational web app and an optional Python inference endpoint."""
import argparse
import io
import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import torch
from PIL import Image, UnidentifiedImageError

from model import ROOT, load_model, predict

MAX_UPLOAD = 8 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 20_000_000


class Handler(SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/api/predict":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_UPLOAD:
                self.send_error(413, "Choose an image up to 8 MiB.")
                return
            with Image.open(io.BytesIO(self.rfile.read(size)), formats=["PNG", "JPEG", "WEBP"]) as image:
                if image.width * image.height > Image.MAX_IMAGE_PIXELS:
                    raise ValueError("Image is too large.")
                result = predict(self.server.model, image)
        except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError):
            self.send_error(400, "Choose a valid PNG, JPEG, or WebP microscope image.")
            return
        payload = json.dumps({"prediction": result[0][0], "probabilities": dict(result)}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, _ = load_model()
    handler = partial(Handler, directory=str(ROOT / "web"))
    with ThreadingHTTPServer((args.host, args.port), handler) as server:
        server.model = model
        print(f"Blood Cell Atlas is running at http://{args.host}:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()

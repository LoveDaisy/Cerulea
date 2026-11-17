"""Loopback static preview with optional bounded, create-only audit capture endpoint.

Not part of the deployed website; no solver import or calculation endpoints.
"""
from __future__ import annotations
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading


class Handler(SimpleHTTPRequestHandler):
    def do_POST(self):
        if not self.server.capture_dir:
            self.send_error(405);return
        # A foreign web origin must not write local captures or stop the server.
        if self.headers.get('Origin') not in (None,f'http://{self.headers.get("Host")}'):
            self.send_error(403);return
        name=self.path.removeprefix('/__capture/')
        if not self.path.startswith('/__capture/') or not re.fullmatch(r'[a-zA-Z0-9_-]+\.json',name):
            self.send_error(404);return
        length=int(self.headers.get('Content-Length','0'))
        if not 0<length<=16_000_000:
            self.send_error(413);return
        raw=self.rfile.read(length)
        try:
            obj=json.loads(raw)
            with (self.server.capture_dir/name).open('x') as f:json.dump(obj,f,allow_nan=False)
        except (ValueError,FileExistsError):
            self.send_error(409);return
        self.send_response(201);self.end_headers();self.wfile.write(b'created')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=8788)
    p.add_argument('--directory',type=Path,default=Path('.'));p.add_argument('--captures',type=Path)
    args=p.parse_args()
    if args.captures: args.captures.mkdir(parents=True,exist_ok=False)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),partial(Handler,directory=str(args.directory)))
    server.capture_dir=args.captures
    print(f'Preview http://127.0.0.1:{args.port}/web/demo/ (loopback only)',flush=True)
    server.serve_forever()

if __name__=='__main__':main()

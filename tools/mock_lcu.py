# -*- coding: utf-8 -*-
"""Sahte League Client (LCU) HTTPS sunucusu — masaüstü uygulamasının Riot
istemcisi entegrasyonunu (keşif, oyun akışı, canlı oturum, otomatik kabul)
gerçek istemci olmadan test etmek için.

Kullanım:  python mock_lcu.py <port> <token>
Aşama zaman çizelgesi: 0-2.5s ChampSelect → 2.5-5s ReadyCheck → 3.5-5s InProgress
"""
import base64
import json
import ssl
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18443
TOKEN = sys.argv[2] if len(sys.argv) > 2 else "testtoken"
T0 = time.time()
EVENTS = []

SESSION = {
    "localPlayerCellId": 2,
    "myTeam": [
        {"cellId": 0, "championId": 86, "assignedPosition": "top"},
        {"cellId": 1, "championId": 0, "assignedPosition": "jungle"},
        {"cellId": 2, "championId": 0, "assignedPosition": "middle"},
        {"cellId": 3, "championId": 0, "assignedPosition": "bottom"},
        {"cellId": 4, "championId": 0, "assignedPosition": "utility"},
    ],
    "theirTeam": [
        {"cellId": 5, "championId": 164, "assignedPosition": "top"},
        {"cellId": 6, "championId": 0, "assignedPosition": "jungle"},
        {"cellId": 7, "championId": 0, "assignedPosition": "middle"},
        {"cellId": 8, "championId": 0, "assignedPosition": "bottom"},
        {"cellId": 9, "championId": 0, "assignedPosition": "utility"},
    ],
    "actions": [
        [
            {"id": 1, "actorCellId": 0, "type": "pick", "championId": 86, "completed": True, "isInProgress": False},
            {"id": 2, "actorCellId": 5, "type": "pick", "championId": 164, "completed": True, "isInProgress": False},
            {"id": 3, "actorCellId": 1, "type": "pick", "championId": 64, "completed": False, "isInProgress": False},
            {"id": 4, "actorCellId": 6, "type": "pick", "championId": 121, "completed": False, "isInProgress": True},
            {"id": 5, "actorCellId": 2, "type": "pick", "championId": 0, "completed": False, "isInProgress": False},
        ],
        [
            {"id": 6, "actorCellId": 2, "type": "pick", "championId": 0, "completed": False, "isInProgress": True},
        ],
        [
            {"id": 7, "actorCellId": 0, "type": "ban", "championId": 350, "completed": True, "isInProgress": False},
            {"id": 8, "actorCellId": 5, "type": "ban", "championId": 113, "completed": True, "isInProgress": False},
        ],
    ],
    "timer": {"phase": "BAN_PICK", "adjustedTimeLeftInPhase": 21300, "totalTimeInPhase": 30000, "isInfinite": False},
    "isAram": False,
}


import os


def current_phase():
    if os.environ.get("MOCK_HOLD") == "champselect":
        return "ChampSelect"
    dt = time.time() - T0
    if dt < 2.5:
        return "ChampSelect"
    if dt < 3.6:
        return "ReadyCheck"
    if dt < 5.0:
        return "InProgress"
    return "Lobby"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _auth_ok(self):
        want = "Basic " + base64.b64encode(f"riot:{TOKEN}".encode()).decode()
        return self.headers.get("Authorization") == want

    def _send(self, code, obj=None):
        body = b"" if obj is None else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self):
        if not self._auth_ok():
            return self._send(401, {"message": "unauthorized"})
        if self.path == "/lol-gameflow/v1/gameflow-phase":
            return self._send(200, current_phase())
        if self.path == "/lol-champ-select/v1/session":
            if current_phase() == "ChampSelect":
                return self._send(200, SESSION)
            return self._send(404, {"message": "no active delegate"})
        if self.path == "/__events":
            return self._send(200, EVENTS)
        self._send(404, {"message": "not found"})

    def do_POST(self):
        if not self._auth_ok():
            return self._send(401, {"message": "unauthorized"})
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length:
            self.rfile.read(length)
        EVENTS.append({"path": self.path, "t": round(time.time() - T0, 2), "phase": current_phase()})
        if self.path == "/lol-matchmaking/v1/ready-check/accept":
            return self._send(204)
        self._send(404, {"message": "not found"})


if __name__ == "__main__":
    httpd = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    cert = HERE / "mockcert"
    ctx.load_cert_chain(str(cert / "cert.pem"), str(cert / "key.pem"))
    httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    print(f"mock LCU https://127.0.0.1:{PORT} token={TOKEN}", flush=True)
    httpd.serve_forever()

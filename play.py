#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DanMoE 本地对局入口。

启动后在本机 CPU 加载三专家 ONNX，只监听 127.0.0.1，提供网页和 /api/ai，
然后自动打开浏览器。不连接任何远程推理服务。
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

try:
    import numpy as np
    import onnxruntime as ort
except ImportError as e:
    sys.stderr.write(
        "缺少依赖：%s\n请先执行：python3 -m pip install -r requirements.txt\n" % e
    )
    sys.exit(1)

from guandan.endgame_expert import resolve_play_index
from guandan.replay1v1 import argmax_to_act, replay_decide_state

MODELS = os.path.join(ROOT, "models")
WEB = os.path.join(ROOT, "web")
ROUTE_CUTS = (18, 36)
INFER_LOCK = threading.Lock()
SESS = []
VERSION = "AI_1v1.3.0002"


def route_expert(played: int) -> int:
    if played < ROUTE_CUTS[0]:
        return 0
    if played < ROUTE_CUTS[1]:
        return 1
    return 2


def infer(toks, feats, played=0):
    eid = route_expert(int(played))
    with INFER_LOCK:
        q = SESS[eid].run(None, {
            "tokens": np.asarray([toks], dtype=np.int64),
            "lengths": np.asarray([len(toks)], dtype=np.int64),
            "feats": np.asarray([feats], dtype=np.float32),
        })[0][0]
    return q


def decide(frame, hist, seat):
    g, toks, feats, legal, can_pass, played = replay_decide_state(frame, hist, seat)
    q = infer(toks, feats, played)
    idx, _why = resolve_play_index(g, seat, legal, can_pass, q=q)
    return argmax_to_act(idx, legal, can_pass)


def load_sessions():
    paths = [os.path.join(MODELS, "expert%d.onnx" % i) for i in range(3)]
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError("缺少模型文件：" + ", ".join(missing))
    opts = ["CPUExecutionProvider"]
    return [ort.InferenceSession(p, providers=opts) for p in paths]


def run_golden(limit=0):
    path = os.path.join(MODELS, "golden.jsonl")
    n = ok = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if limit and n >= limit:
                break
            r = json.loads(line)
            n += 1
            try:
                act, cards = decide(r["frame"], r["hist"], r["seat"])
            except Exception as e:
                print("[golden FAIL] 重建异常: %s" % e, flush=True)
                continue
            if (act, cards) == (r["act"], r["cards"]):
                ok += 1
            else:
                print("[golden FAIL] 期望 %s/%s 实得 %s/%s" % (
                    r["act"], r["cards"], act, cards), flush=True)
    print("[golden] %d/%d 一致" % (ok, n), flush=True)
    return ok == n and n > 0


def pick_port(host, preferred):
    for port in range(preferred, preferred + 20):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind((host, port))
            s.close()
            return port
        except OSError:
            s.close()
    raise RuntimeError("找不到可用端口")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB, **kwargs)

    def log_message(self, fmt, *args):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?", 1)[0] == "/healthz":
            self._json({"ok": True, "version": VERSION, "experts": len(SESS), "device": "cpu"})
            return
        if self.path in ("/", "/index.html"):
            self.path = "/index.html"
        return SimpleHTTPRequestHandler.do_GET(self)

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/ai":
            self.send_error(404)
            return
        t0 = time.time()
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            seat = int(body["seat"])
            frame = str(body["frame"])
            hist = str(body.get("hist", ""))
            act, cards = decide(frame, hist, seat)
            self._json({
                "ok": True, "act": act, "cards": cards, "ver": VERSION,
                "ms": int((time.time() - t0) * 1000),
            })
        except Exception as e:
            self._json({"ok": False, "err": str(e)[:200], "ver": VERSION}, 500)


def main():
    global SESS, VERSION
    ap = argparse.ArgumentParser(description="本地启动掼蛋 MoE")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--full-golden", action="store_true", help="启动前跑完全部 golden")
    ap.add_argument("--selfcheck", action="store_true", help="只做核对，不启动网页")
    args = ap.parse_args()

    man_path = os.path.join(MODELS, "manifest.json")
    if os.path.isfile(man_path):
        with open(man_path, encoding="utf-8") as f:
            VERSION = json.load(f).get("version", VERSION)

    print("[加载] CPU 推理，三专家 ONNX", flush=True)
    SESS = load_sessions()
    limit = 0 if (args.full_golden or args.selfcheck) else 12
    if not run_golden(limit):
        print("[中止] 本地核对未通过", flush=True)
        sys.exit(1)
    if args.selfcheck:
        print("[selfcheck] 通过", flush=True)
        return

    port = pick_port(args.host, args.port)
    httpd = ThreadingHTTPServer((args.host, port), Handler)
    url = "http://%s:%d/" % (args.host, port)
    print("[就绪] %s" % url, flush=True)
    print("关掉这个窗口即停止本地服务。", flush=True)
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止", flush=True)


if __name__ == "__main__":
    main()

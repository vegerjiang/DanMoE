# -*- coding: utf-8 -*-
"""wire 帧编解码：与 h5_game server/guandan-engine.js 的 serG/deserG 逐字段对齐。

线上 AI 协议：{seat, frame, hist} → {ok, act, cards?, ver, ms}。
frame 是 serG 产的 "S|" 竖线分隔字母帧（每牌 1 字符）；hist 是本副
"P<座><字母…>"/"Q<座>" 空格分隔序列（games/guandan-multi/index.html srvAiHist）。

字母表（与级数无关的固定映射，JS cardLetter 同源）：
  52 字母 = 13 点数 × 4 花色，AZ52[R52.indexOf(r)*4 + s]；$=小王 %=大王。
  R52 = [3,4,...,14,2] —— 点数次序 3..K,A,2（2 排最后）。

本文件只做「格式」层，不做语义：deser_g 返回字段字典，牌仍以字母串表示；
重建引擎状态见 guandan/replay1v1.py。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .rules import Card

R52 = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 2]
AZ52 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

ITYPE2L = {"single": "s", "pair": "p", "triple": "t", "triple2": "T",
           "straight": "r", "flush": "f", "pairs": "P", "plates": "L",
           "bomb": "b", "joker": "j"}
L2TYPE = {v: k for k, v in ITYPE2L.items()}

PHASE2L = {"wait": "0", "playing": "1", "handover_hand": "2",
           "handover": "3", "matchover": "4"}
L2PHASE = {v: k for k, v in PHASE2L.items()}


def card_letter(c: Card) -> str:
    if c.r >= 100:
        return "%" if c.r == 101 else "$"
    return AZ52[R52.index(c.r) * 4 + c.s]


def letter_rs(ch: str) -> Tuple[int, int]:
    """字母 → (点数, 花色)。$ → (100,-1)，% → (101,-1)。"""
    if ch == "$":
        return 100, -1
    if ch == "%":
        return 101, -1
    i = AZ52.index(ch)
    return R52[i // 4], i % 4


def letter_card(ch: str, cid: str) -> Card:
    r, s = letter_rs(ch)
    return Card(cid, r, s)


def enc_interp(it: Optional[Dict]) -> str:
    """interp → "s:n:key:main:pairRank:win"（JS encInterp 同款，缺省 '-'）。"""
    if not it:
        return ""
    return (ITYPE2L.get(it["type"], "?") + ":" + str(it["n"]) + ":" + str(it["key"])
            + ":" + _num(it.get("main")) + ":" + _num(it.get("pairRank"))
            + ":" + _num(it.get("win")))


def _num(v) -> str:
    return "-" if v is None else str(v)


def dec_interp(s: str) -> Optional[Dict]:
    if not s:
        return None
    q = s.split(":")
    return {"type": L2TYPE.get(q[0], "single"), "n": int(q[1]), "key": float(q[2]),
            "main": None if q[3] == "-" else int(q[3]),
            "pairRank": None if q[4] == "-" else int(q[4]),
            "win": None if q[5] == "-" else int(q[5])}


def ser_g(g, ver: int = 0) -> str:
    """python Game → wire 帧（与 JS serG 同字段序）。"""
    hands = "/".join("".join(card_letter(c) for c in h) for h in g.hands)
    last_play = "/".join(
        ("".join(card_letter(c) for c in p["cards"]) + "@" + enc_interp(p["interp"]))
        if p else "" for p in g.last_play)
    last_pass = ",".join(str(i) for i, v in enumerate(g.last_pass) if v)
    cur = (str(g.cur["seat"]) + "@" + enc_interp(g.cur["interp"])) if g.cur else ""
    passed_by = ",".join(str(x) for x in g.passed_by)
    done = ",".join(str(x) for x in g.done)
    if g.trib is None:
        trib = ""
    elif g.trib.get("resist"):
        trib = "R"
    else:
        trib = ",".join(
            f"{it['from']}>{it['to']}:{card_letter(it['card'])}:"
            + (card_letter(it["ret"]) if it.get("ret") else "-")
            for it in g.trib["items"])
    roster = ",".join(f"{u}::{'1' if g.ai.get(u) else '0'}" for u in g.seats)
    pend = ",".join(f"{p['idx']}.{p['seat']}" for p in (g.pending_returns or []))
    mw = (-1 if g.match_winner is None
          else g.seats.index(g.match_winner) if g.match_winner in g.seats else -1)
    return "|".join([
        "S", str(ver), ".".join(str(x) for x in g.level), str(g.hand_num),
        PHASE2L.get(g.phase, "0"), "0" if g.teams != "alt" else "1",
        str(g.turn), "-1" if g.last_winner is None else str(g.last_winner),
        str(g.total_jokers), str(getattr(g, "trib_leader", -1)),
        "1" if g.reveal else "0", done, hands, last_play, last_pass, cur,
        passed_by, trib, roster, pend, str(mw),
        "-1" if g.forfeit is None else str(g.forfeit["seat"]),
        "", str(getattr(g, "first_seat", -1)), str(getattr(g, "host_seat", -1)),
    ])


def deser_g(frame: str) -> Dict:
    """wire 帧 → 字段字典（只解析语义重建所需字段，其余原样保留）。

    返回键：phase/level/hand_num/turn/last_winner/total_jokers/trib_leader/
    reveal/done/hands(每座字母串)/last_play/cur/passed_by/trib/pend。
    """
    p = frame.split("|")
    assert p[0] == "S", "不是 S| 帧"
    cur = None
    if p[15]:
        s, it = p[15].split("@", 1)
        cur = {"seat": int(s), "interp": dec_interp(it)}
    last_play = []
    if p[13]:
        for part in p[13].split("/"):
            if not part:
                last_play.append(None)
            else:
                letters, it = part.split("@", 1)
                last_play.append({"cards": letters, "interp": dec_interp(it)})
    return {
        "phase": L2PHASE.get(p[4], "wait"),
        "level": [int(x) for x in p[2].split(".")] if p[2] else [2],
        "hand_num": int(p[3]),
        "turn": int(p[6]),
        "last_winner": None if int(p[7]) == -1 else int(p[7]),
        "total_jokers": int(p[8]),
        "trib_leader": int(p[9]),
        "reveal": p[10] == "1",
        "done": [int(x) for x in p[11].split(",")] if p[11] else [],
        "hands": p[12].split("/") if p[12] else [],
        "last_play": last_play,
        "cur": cur,
        "passed_by": [int(x) for x in p[16].split(",")] if p[16] else [],
        "trib": p[17],
        "pend": p[19],
    }


def parse_hist(hist: str) -> List[Tuple[str, int, str]]:
    """hist → [("play", 座, 字母串) | ("pass", 座, "")]（按序）。"""
    evs = []
    for tok in hist.split():
        if not tok:
            continue
        assert tok[0] in ("P", "Q") and tok[1].isdigit(), f"坏 hist 牌: {tok}"
        evs.append(("play" if tok[0] == "P" else "pass", int(tok[1]), tok[2:]))
    return evs

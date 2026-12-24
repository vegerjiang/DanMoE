# -*- coding: utf-8 -*-
"""无状态 serve 的局面重建：frame + hist → (引擎末态, Episode1v1 token 流)。

线上 AI 协议每请求无状态（{seat, frame, hist}），DanLM 却要整副牌的事件流。
方案＝重放：
  1. deser_g(frame) 取级数/双方当前手牌/贡状态/turn 等锚点
  2. 重放起点手牌 = hist 已出牌（前缀，重放中逐个消耗）+ 帧当前手牌（原序）。
     重放结束后前缀恰好耗尽 → 末态手牌与帧**逐字符同序**。
     手牌内序不能重排：gen_leads 的候选枚举依赖同点数牌的相邻性，
     而帧序就是活局序（引擎出牌期不再 sort，只做删除，序保真）。
  3. 手工组装 Game（2 座 ffa），按训练同序喂 Episode1v1：
     贡/还事件（observe_trib_done/observe_ret_done）或抗贡哨兵 → hist 逐条
     validate_play/apply_move/apply_pass + observe_play(rest)
  4. 交叉断言：重放末态 hands/turn/cur 必须与 frame 一致 —— 不一致即抛错
     （serve 返回错误，南京自动回落 v6，线上无感）

决策路径与 pretrain_1v1.eval_game 逐行同构（_legal_with_pass → play_decision →
argmax），动作空间与训练逐位同序。
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from .engine import Game
from .framecodec import card_letter, deser_g, letter_rs, parse_hist
from .rules import Card
from .danlm.enc1v1 import Episode1v1
from .env import _legal_with_pass


def rebuild(frame: str, hist: str):
    """frame+hist → (g, ep)。任何不一致抛 AssertionError。"""
    fs = deser_g(frame)
    assert fs["phase"] == "playing", f"非 playing 阶段: {fs['phase']}"
    assert len(fs["hands"]) == 2, f"座位数 {len(fs['hands'])} != 2"
    evs = parse_hist(hist)

    # ---- 贡/还解析（1v1 单贡；play 阶段必然已还清）----
    anti = None          # (giver, banker)
    trib_move = None     # (from, to, 贡字母, 还字母)
    if fs["trib"] == "R":
        banker = fs["last_winner"]
        assert banker is not None, "抗贡但无上副赢家"
        anti = (1 - banker, banker)
    elif fs["trib"]:
        first = fs["trib"].split(",")[0]
        f, rest_ = first.split(">", 1)
        t, give, ret = rest_.split(":")
        assert ret != "-", "play 阶段还贡未完成"
        trib_move = (int(f), int(t), give, ret)

    # ---- 重放起点手牌：hist 已出（前缀）+ 帧当前手牌（原序，保真不动）----
    played = [[], []]
    for kind, s, letters in evs:
        if kind == "play":
            played[s].extend(letters)

    g = Game()
    g.seats = ["A", "B"]
    g.ai = {"A": True, "B": True}
    g.nicks = {"A": "AI0", "B": "AI1"}
    g.teams = "ffa"
    g.level = list(fs["level"])
    while len(g.level) < 2:
        g.level.append(g.level[-1] if g.level else 2)
    g.last_winner = fs["last_winner"]
    g.hand_num = fs["hand_num"]
    g.total_jokers = fs["total_jokers"]
    g.hands = []
    for s in (0, 1):
        seq = played[s] + list(fs["hands"][s])
        assert len(seq) == 27, f"座位 {s} 重放起点 {len(seq)} != 27 张"
        g.hands.append([Card(f"f{s}_{i}", *letter_rs(ch)) for i, ch in enumerate(seq)])
    g.done = []
    g.trib = None
    g.pending_returns = None
    g.turn = evs[0][1] if evs else fs["turn"]
    g.cur = None
    g.enter_play()
    g._events = []

    # ---- token 流：级数(tokenizer 构造) → 贡事件 → hist 逐条 ----
    ep = Episode1v1(g.hand_lvl())
    if anti:
        ep.observe_anti(anti[0], anti[1])
    if trib_move:
        f, t, give, ret = trib_move
        ep.observe_trib_done(f, t, Card("t0", *letter_rs(give)))
        ep.observe_ret_done(t, f, Card("t1", *letter_rs(ret)))

    for kind, seat, letters in evs:
        assert g.turn == seat, f"重放 turn {g.turn} != hist 座位 {seat}"
        if kind == "pass":
            r = g.apply_pass(seat)
            assert "err" not in r, f"重放过牌失败: {r}"
            g._events.append({"kind": "pass", "seat": seat})
            ep.observe_play(seat, [], {"type": "pass"}, [len(h) for h in g.hands])
        else:
            cards = _match_letters(g.hands[seat], letters)
            v = g.validate_play(seat, cards)
            assert "err" not in v, f"重放出牌非法: {v}"
            r = g.apply_move(seat, cards, v["interp"])
            assert not r.get("handEnd"), "hist 不应包含终局着法"
            g._events.append({"kind": "play", "seat": seat, "interp": v["interp"],
                              "ranks": sorted({c.r for c in cards}),
                              "cards": list(cards)})
            ep.observe_play(seat, cards, v["interp"], [len(h) for h in g.hands])

    # ---- 交叉断言：末态必须与 frame 一致（手牌含序）----
    assert g.turn == fs["turn"], f"重放末 turn {g.turn} != 帧 {fs['turn']}"
    for s in (0, 1):
        got = "".join(card_letter(c) for c in g.hands[s])
        assert got == fs["hands"][s], f"座位 {s} 手牌序不一致: {got} != {fs['hands'][s]}"
    if fs["cur"] is None:
        assert g.cur is None, "帧无 cur 但重放有"
    else:
        assert g.cur is not None, "帧有 cur 但重放无"
        assert g.cur["seat"] == fs["cur"]["seat"], "cur 座位不一致"
        _assert_interp(g.cur["interp"], fs["cur"]["interp"])
    return g, ep


def _assert_interp(a: Dict, b: Dict):
    for k in ("type", "n"):
        assert a[k] == b[k], f"interp.{k}: {a[k]} != {b[k]}"
    for k in ("key", "main", "pairRank", "win"):
        va = None if a.get(k) is None else float(a[k])
        vb = None if b.get(k) is None else float(b[k])
        assert va == vb, f"interp.{k}: {va} != {vb}"


def _match_letters(hand: List[Card], letters: str) -> List[Card]:
    """按字母序从手牌消耗取牌（重复字母按次序消耗，与 JS srvAiLettersToCards 同语义）。
    已出牌在重放手前缀，next() 从头扫描天然先消耗前缀 → 帧序后缀不被触碰。"""
    used = set()
    out = []
    for ch in letters:
        c = next((x for x in hand if x.id not in used and card_letter(x) == ch), None)
        assert c is not None, f"手牌中无字母 {ch}"
        used.add(c.id)
        out.append(c)
    return out


def decide_inputs(g: Game, ep: Episode1v1, seat: int):
    """决策输入（与 eval_game 逐行同构）：→ (toks, feats, legal, can_pass)。"""
    legal, can_pass = _legal_with_pass(g, seat)
    toks, feats = ep.play_decision(seat, g.hands[seat], legal, can_pass)
    return toks, feats, legal, can_pass


def argmax_to_act(idx: int, legal: List[Dict], can_pass: bool) -> Tuple[str, str]:
    """argmax 下标 → wire 响应 (act, cards 字母串)。"""
    if can_pass and idx == 0:
        return "pass", ""
    cards = legal[idx - 1 if can_pass else idx]["cards"]
    return "play", "".join(card_letter(c) for c in cards)


def replay_decide_tensors(frame: str, hist: str, seat: int):
    """serve 主入口前半：重建 + 决策张量。返回 (toks, feats, legal, can_pass)。"""
    g, ep = rebuild(frame, hist)
    assert g.turn == seat, f"帧 turn {g.turn} != 请求 seat {seat}"
    return decide_inputs(g, ep, seat)


def replay_decide_pack(frame: str, hist: str, seat: int):
    """重建后附带已出牌数，供三专家按 0–17 / 18–35 / 36–54 路由。"""
    g, ep = rebuild(frame, hist)
    assert g.turn == seat, f"帧 turn {g.turn} != 请求 seat {seat}"
    played = 54 - sum(len(h) for h in g.hands)
    toks, feats, legal, can_pass = decide_inputs(g, ep, seat)
    return toks, feats, legal, can_pass, played


def replay_decide_state(frame: str, hist: str, seat: int):
    """重建后同时给出局面，供残局专家先判必胜线。"""
    g, ep = rebuild(frame, hist)
    assert g.turn == seat, f"帧 turn {g.turn} != 请求 seat {seat}"
    played = 54 - sum(len(h) for h in g.hands)
    toks, feats, legal, can_pass = decide_inputs(g, ep, seat)
    return g, toks, feats, legal, can_pass, played

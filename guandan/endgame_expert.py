# -*- coding: utf-8 -*-
"""残局专家：必胜线直接指定出牌。让牌由神经网络自己决定。

必胜线（满足其一即接管，并指定出哪几张）：
1. 一手出完：剩余手牌本身是一手合法牌；跟牌时这手还必须能压住当前牌。
2. 对手剩 1 张，且现有残局解算器判定 win=True。
3. 对手剩 2～3 张、我方领牌，且张数封锁划分成功。

对手剩 1 张但并非必胜、进贡还贡、普通中盘，一律不命中。
学习阶段不调用本模块。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from . import endgame
from .env import _legal_with_pass, hist_of, ids_index


def _finish_in_one(g, seat: int, legal: List[Dict]) -> Optional[List]:
    n = len(g.hands[seat])
    if n <= 0:
        return None
    for mv in legal:
        if len(mv["cards"]) == n:
            return list(mv["cards"])
    return None


def winning_cards(g, seat: int, legal: Optional[List[Dict]] = None,
                  hist: Optional[List[Dict]] = None) -> Optional[List]:
    """命中必胜线时返回要出的牌，否则返回 None。"""
    if g is None or getattr(g, "phase", None) != "playing":
        return None
    if seat < 0 or seat >= len(g.hands) or not g.hands[seat]:
        return None
    if legal is None:
        legal, _can_pass = _legal_with_pass(g, seat)
    one = _finish_in_one(g, seat, legal)
    if one:
        return one
    is_lead = not (g.cur is not None and g.cur["seat"] != seat)
    ctx = {"hist": hist if hist is not None else hist_of(g)}
    eg = endgame.solve(g, seat, ctx, is_lead)
    if not eg or not eg.get("cards") or not eg.get("win"):
        return None
    return list(eg["cards"])


def winning_index(g, seat: int, legal: List[Dict], can_pass: bool,
                  hist: Optional[List[Dict]] = None) -> Optional[int]:
    """把必胜出牌映射到当前动作表下标。对不上合法表则视为未命中。"""
    cards = winning_cards(g, seat, legal, hist)
    if not cards:
        return None
    return ids_index(legal, can_pass, [c.id for c in cards])


def resolve_play_index(g, seat: int, legal: List[Dict], can_pass: bool,
                       q: Optional[Sequence[float]] = None,
                       chosen: Optional[int] = None,
                       hist: Optional[List[Dict]] = None) -> Tuple[int, Optional[str]]:
    """先走必胜线；未命中则完全按神经网络或已选动作。

    返回 (动作下标, 接管原因)。原因是 ``win`` / ``None``。
    """
    win = winning_index(g, seat, legal, can_pass, hist)
    if win is not None:
        return win, "win"
    if chosen is None:
        if q is None:
            raise ValueError("未命中必胜线时需要动作分数")
        n = len(legal) + (1 if can_pass else 0)
        chosen = 0
        best = float(q[0])
        for i in range(1, n):
            v = float(q[i])
            if v > best:
                best = v
                chosen = i
    return int(chosen), None

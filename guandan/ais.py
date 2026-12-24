# -*- coding: utf-8 -*-
"""AI 对手的 Python 移植。

v1 = engine.js 的 aiDecide（「参照算法」，ai_baseline.js 即其包装）。
v2/v4/v5 待移植（见 PROGRESS.md）。
"""

import functools
from typing import Optional, Dict, List

from .rules import (Card, gen_follows, gen_leads, parse_sel, bomb_cmp, interp_pref,
                    is_bomb_t, is_joker, is_wild, ord_val)
from .organize import organize_hand, sig_of
from .engine import Game


def _mk(cards: List[Card], lvl: int) -> Optional[Dict]:
    """组卡 → 最强解释（interpPref 默认 totJ=99，与 aiDecide.mk 一致）。"""
    ps = parse_sel(cards, lvl)
    ps.sort(key=functools.cmp_to_key(interp_pref))
    return {"cards": cards, "interp": ps[0]} if ps else None


def ai_decide_v1(g: Game, seat: int) -> Optional[Dict]:
    """v1：跟牌出理好的完整组最小压制/无普通压法用最弱炸；领出长组合优先。"""
    my = g.hands[seat]
    lvl = g.hand_lvl()
    opp_min = min(len(h) for s, h in enumerate(g.hands) if s != seat and h)

    if g.cur is not None and g.cur["seat"] != seat:
        if g.teams == "alt" and g.team_of(g.cur["seat"]) == g.team_of(seat):
            return None  # 不压队友
        follows = gen_follows(my, g.cur["interp"], lvl, g.total_jokers)
        if not follows:
            return None
        normals = [(cs, it) for cs, it in follows if not is_bomb_t(it["type"])]
        bombs = [(cs, it) for cs, it in follows if is_bomb_t(it["type"])]
        if normals:
            sigs = {sig_of(gg["cards"]) for gg in organize_hand(my, lvl, 2)}
            pool2 = [(cs, it) for cs, it in normals if sig_of(cs) in sigs]
            if not pool2:
                pool2 = normals
            cnt = {}
            for c in my:
                if c.r < 100:
                    cnt[c.r] = cnt.get(c.r, 0) + 1
            nb = [(cs, it) for cs, it in pool2
                  if not any(c.r < 100 and cnt.get(c.r, 0) >= 4 for c in cs)]
            if nb:
                pool2 = nb
            cs, it = pool2[-1] if opp_min <= 4 else pool2[0]
            return {"cards": cs, "interp": it}
        if bombs:
            bombs.sort(key=functools.cmp_to_key(
                lambda a, b: bomb_cmp(a[1], b[1], g.total_jokers)))
            cs, it = bombs[0]
            return {"cards": cs, "interp": it}
        return None

    groups = organize_hand(my, lvl, 2)
    for gg in groups:  # 一手出完
        if len(gg["cards"]) == len(my):
            m = _mk(gg["cards"], lvl)
            if m:
                return m
    if len(groups) == 2:  # 两组：先出大组
        a = groups[0] if len(groups[0]["cards"]) >= len(groups[1]["cards"]) else groups[1]
        m = _mk(a["cards"], lvl)
        if m:
            return m
    if opp_min <= 2:  # 对手快完：领最大单张封路
        singles = sorted([gg for gg in groups if gg["type"] == "single"],
                         key=lambda gg: -gg["key"])
        if singles:
            m = _mk(singles[0]["cards"], lvl)
            if m:
                return m
    lead_cands = [gg for gg in groups if gg["type"] not in ("bomb", "joker")]
    if not lead_cands:  # 只剩炸弹：被迫领最小炸
        bs = [gg for gg in groups if gg["type"] in ("bomb", "joker")]
        if bs:
            return _mk(bs[0]["cards"], lvl)
        return None
    lead_cands.sort(key=lambda gg: (-len(gg["cards"]), gg["key"]))
    return _mk(lead_cands[0]["cards"], lvl)


# =========================================================================
# v2 —— server/guandan-ai-v2.js 移植（L1 精确记牌 / L2 精确判定 / L3 择形抑爆 /
# L4 余手评估 / L5 结构守卫 + 通用残局解算器）。L6 终局推演默认关闭
# （END_CARDS=0），启用即抛错（未移植，涉及随机模拟）。
# =========================================================================
import math as _math

from .rules import gen_leads
from .organize import organize_hand, sig_of
from . import endgame as _endgame

W2 = {
    "PROGRESS": 3.0, "SAFE": 0.0, "ORPHAN": 2.0, "BOMB_SPLIT": 10, "WILD": 2.0,
    "BOMB_LEAD": -30, "HOLD_TOP": 0.0, "TOP_CARD_BIAS": -9.0,
    "NO_JUNK": 0, "NO_TRIP2PAIR": 0, "NO_STRAIGHT": 0, "NO_PAIRSEQ": 0, "NO_PLATE": 0,
    "PURE": 0,
    "EVAL_W": 12.0, "EVAL_TOPK": 4, "EST_STYLE": 3, "EST_MULTI": None,
    "PLAN_STYLE": 2, "RACE_W": 0.0, "CARDS_PER_HAND": 3.0, "BLOCK_AT": 1,
    "F_GROUP": 1, "F_NOSPLITBOMB": 1, "F_NOWILD": 1, "F_THRESH": 4,
    "F_KEYW": 6.0, "F_PASS": 0, "BOMB_OPP_LEN": 9, "BOMB_HOLD": 18,
    "BP_W": 0.0, "UNBEAT": 0.0,
    "END_CARDS": 0, "END_K": 8, "END_M": 4,
    "ENDGAME": 1,
}

_lfact = [0.0] * 130
for _i in range(1, 130):
    _lfact[_i] = _lfact[_i - 1] + _math.log(_i)


def _log_c(n, k):
    if k < 0 or k > n:
        return -_math.inf
    return _lfact[n] - _lfact[k] - _lfact[n - k]


def hyper_tail(N, m, R, k):
    """P(X >= k), X~Hyper(N,m,R)。与 JS hyperTail 位级一致（float 演算路径相同）。"""
    if k <= 0:
        return 1.0
    if R <= 0 or m <= 0:
        return 0.0
    if k > m or k > R:
        return 0.0
    if R >= N:
        return 1.0
    hi = min(m, R)
    p = _math.exp(_log_c(m, hi) + _log_c(N - m, R - hi) - _log_c(N, R))
    s = 0.0
    for i in range(hi, k - 1, -1):
        s += p
        if i == k:
            break
        p = p * (i / (m - i + 1)) * ((N - m - R + i) / (R - i + 1))
    return s


def _ra(p):
    return 14 if (p == 1 or p == 14) else p


def sense(g, seat, ctx, lvl):
    my = g.hands[seat]
    opp = next((s for s in range(len(g.seats))
                if s != seat and s < len(g.hands) and g.hands[s] and len(g.hands[s])), -1)
    opp_len = len(g.hands[opp]) if opp >= 0 else 0

    j_mine = 0
    w_mine = 0
    mine: Dict[int, int] = {}
    played_mine: Dict[int, int] = {}
    played_opp: Dict[int, int] = {}
    for c in my:
        if is_joker(c):
            j_mine += 1
            continue
        mine[c.r] = mine.get(c.r, 0) + 1
        if is_wild(c, lvl):
            w_mine += 1
    for h in (ctx or {}).get("hist") or []:
        t = played_opp if h["seat"] == opp else (played_mine if h["seat"] == seat else None)
        if t is None:
            continue
        for c in h["cards"]:
            if not is_joker(c):
                t[c.r] = t.get(c.r, 0) + 1

    my_elig = sum(mine.values())
    opp_played_elig = sum(played_opp.values())
    N = 102 - my_elig - opp_played_elig
    R = 48 - my_elig - opp_played_elig

    h1 = [0.0] * 15
    h2 = [0.0] * 15
    h3 = [0.0] * 15
    m_arr = [0] * 15
    for r in range(2, 15):
        m = max(0, 8 - mine.get(r, 0) - played_opp.get(r, 0))
        m_arr[r] = m
        h1[r] = hyper_tail(N, m, R, 1)
        h2[r] = hyper_tail(N, m, R, 2)
        h3[r] = hyper_tail(N, m, R, 3)

    # 忠实移植：mine 表不含王（joker 在入表前 continue），故 opp 王数恒为
    # 2 - 0（与 JS 行为一致，不「修复」）
    opp_big_j = max(0, 2 - mine.get(101, 0))
    opp_sm_j = max(0, 2 - mine.get(100, 0))
    opp_wild = max(0, 2 - w_mine)

    max_bomb_n = 0
    for r in range(2, 15):
        for k in range(8, 3, -1):
            if hyper_tail(N, m_arr[r], R, k) > 0.02:
                max_bomb_n = max(max_bomb_n, k)
                break
    max_bomb_n = min(max_bomb_n, 6)

    max_ord_possible = 0
    max_pair_ord = 0
    max_trip_ord = 0
    for r in range(2, 15):
        if not m_arr[r]:
            continue
        max_ord_possible = max(max_ord_possible, ord_val(r, lvl))
        if m_arr[r] >= 2:
            max_pair_ord = max(max_pair_ord, ord_val(r, lvl))
        if m_arr[r] >= 3:
            max_trip_ord = max(max_trip_ord, ord_val(r, lvl))
    if opp_sm_j > 0:
        max_ord_possible = max(max_ord_possible, 900)
    if opp_big_j > 0:
        max_ord_possible = 1000
    if opp_wild > 0:
        max_ord_possible = max(max_ord_possible, 900)

    str_top = [0.0] * 15
    for w in range(1, 11):
        pr = 1.0
        for i in range(5):
            pr *= h1[_ra(w + i)]
        pr = pr ** 0.55
        if opp_wild >= 1:
            pr = min(1.0, pr * 2.0)
        if opp_wild >= 2:
            pr = min(1.0, pr * 2.8)
        if pr > str_top[w + 4]:
            str_top[w + 4] = pr
    pair_top = [0.0] * 15
    plate_top = [0.0] * 15
    for w in range(1, 13):
        pr = 1.0
        for i in range(3):
            pr *= h2[_ra(w + i)]
        pr = pr ** 0.6
        if opp_wild >= 1:
            pr = min(1.0, pr * 1.6)
        if pr > pair_top[w + 2]:
            pair_top[w + 2] = pr
    for w in range(1, 14):
        pr = 1.0
        for i in range(2):
            pr *= h3[_ra(w + i)]
        pr = pr ** 0.6
        if opp_wild >= 1:
            pr = min(1.0, pr * 1.5)
        if pr > plate_top[w + 1]:
            plate_top[w + 1] = pr

    return {"my": my, "opp": opp, "oppLen": opp_len, "lvl": lvl, "h1": h1, "h2": h2,
            "h3": h3, "oppBigJ": opp_big_j, "oppSmJ": opp_sm_j, "oppWild": opp_wild,
            "maxBombN": max_bomb_n, "strTop": str_top, "pairTop": pair_top,
            "plateTop": plate_top, "maxOrdPossible": max_ord_possible,
            "maxPairOrd": max_pair_ord, "maxTripOrd": max_trip_ord}


def _d2p(d):
    return d / (d + 1.25)


def beat_prob(mtype, n, key, S):
    if is_bomb_t(mtype):
        if mtype == "joker":
            return 0.0
        if mtype == "flush":
            return 0.45 if S["maxBombN"] >= 6 else 0.10
        if S["oppBigJ"] == 2 and S["oppSmJ"] == 2:
            return 1.0
        return 0.40 if S["maxBombN"] > n else 0.05
    lv = S["lvl"]
    if mtype == "single":
        if key >= S["maxOrdPossible"]:
            return 0.0
        d = 0.0
        for r in range(2, 15):
            if ord_val(r, lv) > key:
                d += S["h1"][r]
        if key < 900:
            d += S["oppSmJ"]
        if key < 1000:
            d += S["oppBigJ"]
        d += S["oppWild"] * 0.9
        return _d2p(d)
    if mtype == "pair":
        if key >= S["maxPairOrd"]:
            return 0.0
        d = 0.0
        for r in range(2, 15):
            if ord_val(r, lv) > key:
                d += S["h2"][r]
        return _d2p(d + S["oppWild"] * 0.7)
    if mtype in ("triple", "triple2"):
        if key >= S["maxTripOrd"]:
            return 0.0
        d = 0.0
        for r in range(2, 15):
            if ord_val(r, lv) > key:
                d += S["h3"][r]
        return _d2p(d + S["oppWild"] * 0.5)
    if mtype == "straight":
        b = max((S["strTop"][t] for t in range(key + 1, 15)), default=0)
        return min(0.9, b)
    if mtype == "pairs":
        b = max((S["pairTop"][t] for t in range(key + 1, 15)), default=0)
        return min(0.85, b)
    if mtype == "plates":
        b = max((S["plateTop"][t] for t in range(key + 1, 15)), default=0)
        return min(0.85, b)
    return 0.2


def _move_cost(cards, plan, lvl):
    touched: Dict[int, int] = {}
    wild = 0
    for c in cards:
        if is_wild(c, lvl):
            wild += 1
        gi = plan["byCard"].get(c.id)
        if gi is None:
            continue
        touched[gi] = touched.get(gi, 0) + 1
    orphan = 0
    bomb_split = 0
    for gi, k in touched.items():
        g = plan["groups"][gi]
        if k == len(g["cards"]):
            continue
        if g["type"] in ("bomb", "joker"):
            bomb_split += 1
        elif len(g["cards"]) - k == 1:
            orphan += 1
    return {"orphan": orphan, "bombSplit": bomb_split, "wild": wild}


def _build_plan(hand, lvl):
    groups = [g for g in organize_hand(hand, lvl, W2["PLAN_STYLE"]) if g.get("cards")]
    by_card = {}
    for i, g in enumerate(groups):
        for c in g["cards"]:
            by_card[c.id] = i
    return {"groups": groups, "byCard": by_card}


_hands_cache: Dict[str, int] = {}


def est_hands(hand, lvl):
    if not hand:
        return 0
    k = f"{lvl}|{W2['EST_MULTI']}|" + ",".join(sorted(f"{c.r}:{c.s}" for c in hand))
    hit = _hands_cache.get(k)
    if hit is not None:
        return hit
    try:
        if W2["EST_MULTI"]:
            h = min(len([g for g in organize_hand(hand, lvl, st) if g.get("cards")])
                    for st in W2["EST_MULTI"])
        else:
            h = len([g for g in organize_hand(hand, lvl, W2["EST_STYLE"]) if g.get("cards")])
    except NotImplementedError:
        h = -(-len(hand) // 3)
    if len(_hands_cache) > 60000:
        _hands_cache.clear()
    _hands_cache[k] = h
    return h


def _burn(it):
    kn = min(1.0, it["key"] / 800)
    t = it["type"]
    if t == "single":
        return kn * 5.2
    if t == "pair":
        return kn * 4.2
    if t in ("triple", "triple2"):
        return kn * 3.2
    return it["n"] * 0.9 + kn * 2.0


def _shape_fit(mtype, opp_len):
    if opp_len == 5:
        return 3.5 if mtype == "pair" else (-2.0 if mtype in ("straight", "triple2") else 0)
    if opp_len == 6:
        return 3.5 if mtype in ("triple", "triple2") else (-2.0 if mtype in ("single", "straight") else 0)
    if opp_len <= 3:
        return 1.5
    if opp_len >= 9:
        return 1.2 if mtype in ("straight", "pairs", "plates") else 0
    return 0


def _refine(my, lvl, rough, K, opp_len):
    if W2["EVAL_W"] == 0 or len(rough) <= 1:
        return rough
    rough.sort(key=lambda c: -c["rough"])
    top = rough[:min(K, len(rough))]
    min_h = _math.inf
    for cd in top:
        ids = {c.id for c in cd["cards"]}
        cd["rem"] = [c for c in my if c.id not in ids]
        cd["h"] = est_hands(cd["rem"], lvl)
        if cd["h"] < min_h:
            min_h = cd["h"]
    for cd in top:
        cd["rough"] -= (W2["EVAL_W"] * (cd["h"] - min_h) + W2["BP_W"] * cd.get("bp", 0)
                        + (W2["UNBEAT"] if cd.get("bp") == 0 else 0))
        if opp_len is not None:
            cd["rough"] += W2["RACE_W"] * (opp_len / W2["CARDS_PER_HAND"] - cd["h"])
    return top


def _decide_lead(g, seat, ctx, S):
    my, lvl = S["my"], S["lvl"]
    plan = _build_plan(my, lvl)
    for gr in plan["groups"]:
        if len(gr["cards"]) == len(my):
            return {"cards": gr["cards"]}

    cands = []
    seen = set()

    def add(cards, mtype, key, extra=0):
        if not cards:
            return
        sig = ",".join(sorted(c.id for c in cards))
        if sig in seen:
            return
        seen.add(sig)
        cands.append({"cards": cards, "type": mtype, "key": key, "extra": extra})

    top_key = 0
    for gr in plan["groups"]:
        if not is_bomb_t(gr["type"]):
            top_key = max(top_key, gr["key"])
    for gr in plan["groups"]:
        add(list(gr["cards"]), gr["type"], gr["key"], -100 if is_bomb_t(gr["type"]) else 0)

    by_r: Dict[int, List] = {}
    for c in my:
        if not is_joker(c) and not is_wild(c, lvl):
            by_r.setdefault(c.r, []).append(c)

    if not W2["NO_STRAIGHT"]:
        for w in range(1, 11):
            rs = [_ra(w + i) for i in range(5)]
            if all(by_r.get(r) for r in rs):
                add([by_r[r][0] for r in rs], "straight", w + 4, -2.0)
    if not W2["NO_PAIRSEQ"]:
        for w in range(1, 13):
            rs = [_ra(w + i) for i in range(3)]
            if all(len(by_r.get(r, [])) >= 2 for r in rs):
                add([c for r in rs for c in by_r[r][:2]], "pairs", w + 2, -1.5)
    if not W2["NO_PLATE"]:
        for w in range(1, 14):
            rs = [_ra(w + i) for i in range(2)]
            if all(len(by_r.get(r, [])) >= 3 for r in rs):
                add([c for r in rs for c in by_r[r][:3]], "plates", w + 1, -1.5)

    if not W2["NO_JUNK"]:
        cnt: Dict[int, int] = {}
        for c in my:
            cnt[c.r] = cnt.get(c.r, 0) + 1
        junk = [c for c in my
                if not is_joker(c) and ord_val(c.r, lvl) <= 700 and cnt.get(c.r) == 1]
        junk.sort(key=lambda c: ord_val(c.r, lvl))
        for c in junk[:6]:
            add([c], "single", ord_val(c.r, lvl), -1.0)
    if not W2["NO_TRIP2PAIR"]:
        for gr in plan["groups"]:
            if gr["type"] == "triple":
                add(gr["cards"][:2], "pair", gr["key"], -3.0)

    rough = []
    for cd in cands:
        cost = _move_cost(cd["cards"], plan, lvl)
        if cost["bombSplit"] > 0 and cd["extra"] > -100:
            continue
        bp = beat_prob(cd["type"], len(cd["cards"]), cd["key"], S)
        if W2["PURE"]:
            cd.update({"rough": -len(cd["cards"]), "bp": bp})
            rough.append(cd)
            continue
        s = 0.0
        s += W2["PROGRESS"] * len(cd["cards"])
        s += W2["SAFE"] * (1 - bp)
        s += W2["TOP_CARD_BIAS"] * min(1.0, cd["key"] / 800)
        s -= W2["ORPHAN"] * cost["orphan"]
        s -= W2["BOMB_SPLIT"] * cost["bombSplit"]
        s -= W2["WILD"] * cost["wild"]
        s += cd["extra"]
        if is_bomb_t(cd["type"]):
            s += W2["BOMB_LEAD"]
        if len(plan["groups"]) >= 4 and cd["key"] >= top_key and not is_bomb_t(cd["type"]):
            s -= W2["HOLD_TOP"]
        s += _shape_fit(cd["type"], S["oppLen"])
        cd.update({"rough": s, "bp": bp})
        rough.append(cd)
    if not rough:
        return {"cards": my[:1]}
    top = _refine(my, lvl, rough, 9999 if W2["PURE"] else W2["EVAL_TOPK"], S["oppLen"])

    if W2["END_K"] > 0 and len(my) <= W2["END_CARDS"]:
        raise NotImplementedError("v2 L6 终局推演未移植（默认 END_CARDS=0 不触发）")

    if S["oppLen"] <= W2["BLOCK_AT"]:
        singles = ([cd for cd in top if len(cd["cards"]) == 1 and not is_joker(cd["cards"][0])]
                   + [cd for cd in rough if len(cd["cards"]) == 1 and not is_joker(cd["cards"][0])])
        if singles:
            b = singles[0]
            for cd in singles:
                if ord_val(cd["cards"][0].r, lvl) > ord_val(b["cards"][0].r, lvl):
                    b = cd
            return {"cards": b["cards"]}

    best = top[0]
    for cd in top:
        if cd["rough"] > best["rough"]:
            best = cd
    return {"cards": best["cards"]}


def _decide_follow(g, seat, ctx, S):
    my, lvl = S["my"], S["lvl"]
    follows = gen_follows(my, g.cur["interp"], lvl, g.total_jokers)
    if not follows:
        return None

    plan = _build_plan(my, lvl)
    opp_len = S["oppLen"]
    normals = [(cs, it) for cs, it in follows if not is_bomb_t(it["type"])]
    bombs = [(cs, it) for cs, it in follows if is_bomb_t(it["type"])]

    pool = normals
    if W2["F_GROUP"] and plan["groups"]:
        sigs = {sig_of(gr["cards"]) for gr in plan["groups"]}
        p = [(cs, it) for cs, it in normals if sig_of(cs) in sigs]
        if p:
            pool = p
    if W2["F_NOSPLITBOMB"]:
        cnt: Dict[int, int] = {}
        for c in my:
            if c.r < 100:
                cnt[c.r] = cnt.get(c.r, 0) + 1
        nb = [(cs, it) for cs, it in pool
              if not any(c.r < 100 and cnt.get(c.r, 0) >= 4 for c in cs)]
        if nb:
            pool = nb
    if W2["F_NOWILD"]:
        nw = [(cs, it) for cs, it in pool if not any(is_wild(c, lvl) for c in cs)]
        if nw:
            pool = nw
    if not pool:
        pool = normals

    if not pool:  # 只剩炸弹
        if not bombs:
            return None
        if opp_len > W2["BOMB_OPP_LEN"]:
            return None
        bombs.sort(key=functools.cmp_to_key(
            lambda a, b: bomb_cmp(a[1], b[1], g.total_jokers)))
        return {"cards": bombs[0][0]}

    threat = opp_len <= W2["F_THRESH"]
    rough = []
    for cs, it in pool:
        c = _move_cost(cs, plan, lvl)
        kn = min(1.0, it["key"] / 800)
        s = kn * W2["F_KEYW"] if threat else (1 - kn) * W2["F_KEYW"]
        if threat:
            s += W2["SAFE"] * (1 - beat_prob(it["type"], it["n"], it["key"], S))
        s -= W2["ORPHAN"] * c["orphan"]
        s -= W2["BOMB_SPLIT"] * c["bombSplit"]
        s -= W2["WILD"] * c["wild"]
        cd = {"cards": cs, "interp": it, "rough": s,
              "bp": beat_prob(it["type"], it["n"], it["key"], S) if threat else 0}
        rough.append(cd)
    top = _refine(my, lvl, rough, max(W2["EVAL_TOPK"], 6), opp_len)
    best = top[0]
    for cd in top:
        if cd["rough"] > best["rough"]:
            best = cd

    if W2["F_PASS"] > 0 and not threat:
        c = _move_cost(best["cards"], plan, lvl)
        cost = (c["orphan"] * W2["ORPHAN"] + c["bombSplit"] * W2["BOMB_SPLIT"]
                + c["wild"] * W2["WILD"] + _burn(best["interp"]))
        if cost > W2["F_PASS"] and opp_len > 4:
            return None
    return {"cards": best["cards"]}


def ai_decide_v2(g, seat, ctx=None):
    """v2 决策。ctx = {"hist": [{seat, cards:[Card]}, ...]}（本副出牌历史）。"""
    ctx = ctx or {"hist": []}
    if W2["ENDGAME"]:
        is_lead = not (g.cur is not None and g.cur["seat"] != seat)
        eg = _endgame.solve(g, seat, ctx, is_lead)
        if eg:
            return {"cards": eg["cards"]}
    lvl = g.hand_lvl()
    S = sense(g, seat, ctx, lvl)
    if g.cur is not None and g.cur["seat"] != seat:
        return _decide_follow(g, seat, ctx, S)
    return _decide_lead(g, seat, ctx, S)


# =========================================================================
# v4 —— server/guandan-ai-v4.js 移植（v1 骨架 + 四条像人规则）。
# 默认版 = makeV4(2)：理牌风格 2（炸弹最多）。
# =========================================================================

def _joker_cands(jokers):
    """王不成炸：同点两张成对子，落单的当单张。"""
    singles, pairs = [], []
    for r in (101, 100):
        arr = [c for c in jokers if c.r == r]
        key = 1000 if r == 101 else 900
        for i in range(0, len(arr) - 1, 2):
            pairs.append({"cards": [arr[i], arr[i + 1]],
                          "interp": {"type": "pair", "n": 2, "key": key, "main": r}})
        if len(arr) % 2:
            singles.append({"cards": [arr[-1]],
                            "interp": {"type": "single", "n": 1, "key": key, "main": r}})
    return singles, pairs


def _make_v4(plan_style=2, reserve_opp_max=7, endgame=True):
    import functools
    from . import endgame as _eg

    def decide(g, seat, ctx=None):
        ctx = ctx or {"hist": []}
        if endgame:
            is_lead = not (g.cur is not None and g.cur["seat"] != seat)
            eg = _eg.solve(g, seat, ctx, is_lead)
            if eg:
                ps = parse_sel(eg["cards"], g.hand_lvl())
                ps.sort(key=functools.cmp_to_key(interp_pref))
                return {"cards": eg["cards"], "interp": ps[0] if ps else None}

        my = g.hands[seat]
        lvl = g.hand_lvl()
        tot_j = g.total_jokers
        opp = next((s for s in range(len(g.seats))
                    if s != seat and s < len(g.hands) and g.hands[s] and len(g.hands[s])), -1)
        opp_min = len(g.hands[opp]) if opp >= 0 else 99

        # ① 王摘出（不成炸），其余理牌
        jokers = [c for c in my if is_joker(c)]
        rest = [c for c in my if not is_joker(c)]
        jc_s, jc_p = _joker_cands(jokers)

        groups = organize_hand(rest, lvl, plan_style)

        def mk(g):
            ps = parse_sel(g["cards"], lvl)
            ps.sort(key=functools.cmp_to_key(interp_pref))
            return {"cards": g["cards"], "interp": ps[0]} if ps else None

        j_groups = ([{"type": "single", "cards": c["cards"]} for c in jc_s]
                    + [{"type": "pair", "cards": c["cards"]} for c in jc_p])
        eff_groups = groups + j_groups

        # ② 保底炸弹：唯一压不过的那颗
        bombs = []
        for gr in groups:
            if gr["type"] not in ("bomb", "flush"):
                continue
            m = mk(gr)
            if m:
                bombs.append(m)
        reserve = None
        for b in bombs:
            beaten = any(o is not b and bomb_cmp(o["interp"], b["interp"], tot_j) > 0
                         for o in bombs)
            if not beaten:
                reserve = b
                break
        reserve_ids = {c.id for c in reserve["cards"]} if reserve else set()

        def is_reserve(m):
            return bool(reserve) and any(c.id in reserve_ids for c in m["cards"])

        est_hands = len([x for x in organize_hand(my, lvl, 3) if x.get("cards")])
        reserve_free = est_hands <= 2 or opp_min <= reserve_opp_max

        sigs = {sig_of(gr["cards"]) for gr in eff_groups}

        # ---- 跟牌 ----
        if g.cur is not None and g.cur["seat"] != seat:
            follows = gen_follows(my, g.cur["interp"], lvl, tot_j)
            follows = [{"cards": cs, "interp": it} for cs, it in follows]
            follows = [f for f in follows if f["interp"]["type"] != "joker"]  # ③ 王不成炸
            if g.cur["interp"]["type"] == "pair":                            # 补王对（引擎已产则跳过）
                have = {sig_of(f["cards"]) for f in follows}
                for jp in jc_p:
                    if jp["interp"]["key"] > g.cur["interp"]["key"] and sig_of(jp["cards"]) not in have:
                        follows.append(jp)
            if not follows:
                return None

            normals = [f for f in follows if not is_bomb_t(f["interp"]["type"])]
            bombs_l = [f for f in follows if is_bomb_t(f["interp"]["type"])]

            pool = [f for f in normals if sig_of(f["cards"]) in sigs]        # 层A 完整组合
            cnt = {}
            for c in my:
                if c.r < 100:
                    cnt[c.r] = cnt.get(c.r, 0) + 1
            nb = [f for f in pool
                  if not any(c.r < 100 and cnt.get(c.r, 0) >= 4 for c in f["cards"])]
            if nb:
                pool = nb
            if pool:
                pool.sort(key=lambda f: f["interp"]["key"])
                return pool[0]

            if normals:                                                      # 层B 拆组
                normals.sort(key=lambda f: f["interp"]["key"])
                return normals[0]

            bp = [f for f in bombs_l                                          # 层C 普通炸
                  if reserve is None or bomb_cmp(f["interp"], reserve["interp"], tot_j) < 0]
            if bp:
                bp.sort(key=functools.cmp_to_key(
                    lambda a, b: bomb_cmp(a["interp"], b["interp"], tot_j)))
                return bp[0]

            if reserve_free and reserve:                                     # 层D 保底
                rp = [f for f in bombs_l if is_reserve(f)]
                if rp:
                    rp.sort(key=functools.cmp_to_key(
                        lambda a, b: bomb_cmp(a["interp"], b["interp"], tot_j)))
                    return rp[0]
            return None

        # ---- 领出 ----
        for gr in eff_groups:                                                # 捷径①
            if len(gr["cards"]) == len(my):
                m = mk(gr)
                if m:
                    return m
        if len(eff_groups) == 2:                                             # 捷径②
            usable = []
            for gr in eff_groups:
                m = mk(gr)
                if m and not (is_reserve(m) and not reserve_free):
                    usable.append((gr, m))
            if usable:
                a = usable[0] if (len(usable) == 1
                                  or len(usable[0][0]["cards"]) >= len(usable[1][0]["cards"])) \
                    else usable[1]
                return a[1]
        if opp_min <= 2:                                                     # 捷径③ 封路
            singles = sorted([mk(gr) for gr in eff_groups if gr["type"] == "single"],
                             key=lambda m: -m["interp"]["key"])
            singles = [m for m in singles if m]
            if singles:
                return singles[0]
        lead_cands = []                                                      # 常规
        for gr in eff_groups:
            if gr["type"] in ("bomb", "flush"):
                continue
            m = mk(gr)
            if m:
                lead_cands.append(m)
        lead_cands.sort(key=lambda m: (-len(m["cards"]), m["interp"]["key"]))
        if lead_cands:
            return lead_cands[0]
        usable_bombs = [b for b in bombs if reserve_free or not is_reserve(b)]
        if usable_bombs:
            usable_bombs.sort(key=functools.cmp_to_key(
                lambda a, b: bomb_cmp(a["interp"], b["interp"], tot_j)))
            return usable_bombs[0]
        return None

    return decide


ai_decide_v4 = _make_v4(2)


# =========================================================================
# v5 —— server/guandan-ai-v5.js 移植（v5.1：v2 脑子 + v4 纪律 + 偷牌期藏长组合
# + 冲刺期只拆王/级牌 + 精确王/癞子记账 + 阶段化「出手次数」口径）。
# =========================================================================
import math as _m5

W5_0 = {
    "PROGRESS": 3.0, "SAFE": 0.0, "ORPHAN": 2.0, "BOMB_SPLIT": 10, "WILD": 2.0,
    "BOMB_LEAD": -30, "HOLD_TOP": 0.0, "TOP_CARD_BIAS": -9.0,
    "EVAL_W": 12.0, "EVAL_TOPK": 6, "CARDS_PER_HAND": 3.0, "BLOCK_AT": 0,
    "RACE_W": 0.0, "BP_W": 0.0, "UNBEAT": 0.0, "CTRL_W": 0.0,
    "MINKEY_W": 6.0, "F_GROUP": 1, "F_NOSPLITBOMB": 1, "F_NOWILD": 1,
    "BOMB_OPP_LEN": 9,
    "PHASE_SWITCH": 18, "PHASE_PLAYS": 3, "PHASE_PLAYS_MODE": 1,
    "PHASE_HANDS_SRC": 0,
    "JOKER_EXACT": 1, "LEAD_THREAT_W": 0.0, "LEAD_THREAT_W1": 0.0, "FOLLOW_THREAT_W": 0.0,
    "RESERVE_COMBO": 1, "RESERVE_COMBO_MIN": 4, "RESERVE_COMBO_REST": 2,
    "RESERVE_COMBO_OPP": 3,
    "FOLLOW_SPLIT": 1, "FOLLOW_SPLIT_PHASE": 2, "SPLIT_W": 12, "BROKEN_W": 0,
    "JUNK_R": 3.0, "JUNK_LATE_MAX": 10, "PHASE_STEAL_W": 4.0, "PHASE_SINGLE_W": 4.0,
    "PHASE_FOLLOW_STRICT": 0, "PHASE_NOWILD": 1, "PHASE_NOSPLIT": 2,
    "D_JOKER": 1, "JOKER_WIN": 1, "JOKER_E": 1, "D_RESERVE": 1, "D_LAYER": 1,
    "D_MINKEY": 1,
    "RESERVE_OPP_MAX": 11, "RESERVE_EST": 2,
    "PLAN_STYLE": 6, "EST_STYLE": 2, "EST_MULTI": None,
    "ONESHOT_MAX": 8,
    "F_FLUSH_LEAD": 0, "F_FLUSH_RESERVE": 1, "F_FLUSH_NOSPLIT": 0, "FLUSH_LEAD": 0.0,
}


def _ra5(p):
    return 14 if (p == 1 or p == 14) else p


def _mk_move5(cards, lvl):
    ps = parse_sel(cards, lvl)
    if not ps:
        return None
    ps.sort(key=lambda x: 0)
    import functools
    ps.sort(key=functools.cmp_to_key(interp_pref))
    return {"cards": cards, "interp": ps[0]}


def _real_bombs(my, lvl):
    out = []
    plain = [c for c in my if not is_joker(c) and not is_wild(c, lvl)]
    by_r = {}
    for c in plain:
        by_r.setdefault(c.r, []).append(c)
    for r, arr in by_r.items():
        if len(arr) >= 4:
            out.append({"type": "bomb", "key": ord_val(r, lvl), "cards": arr[:4]})
    for w in range(1, 11):
        for s in range(4):
            cs, ok = [], True
            for k in range(5):
                c = next((x for x in plain if x.r == _ra5(w + k) and x.s == s), None)
                if not c:
                    ok = False
                    break
                cs.append(c)
            if ok:
                out.append({"type": "flush", "key": w + 4, "cards": cs})
    return out


def _shape_fit5(mtype, opp_len):
    if opp_len == 5:
        return 3.5 if mtype == "pair" else (-2.0 if mtype in ("straight", "triple2") else 0)
    if opp_len == 6:
        return 3.5 if mtype in ("triple", "triple2") else (-2.0 if mtype in ("single", "straight") else 0)
    if opp_len <= 3:
        return 1.5
    if opp_len >= 9:
        return 1.2 if mtype in ("straight", "pairs", "plates") else 0
    return 0


def _ctrl_value(hand, lvl):
    v = 0.0
    for c in hand:
        if is_joker(c):
            v += 1.5
            continue
        nat = 1 if c.r == 2 else c.r
        if 10 <= nat <= 14:
            v += (nat - 9) / 5
    return v


_hands_cache5: Dict[str, int] = {}


def _est_hands5(hand, lvl, W):
    if not hand:
        return 0
    k = f"{lvl}|{W['EST_STYLE']}|{W['EST_MULTI'] or ''}|" + ",".join(
        sorted(f"{c.r}:{c.s}" for c in hand))
    hit = _hands_cache5.get(k)
    if hit is not None:
        return hit
    jk = [c for c in hand if is_joker(c)]
    rest = [c for c in hand if not is_joker(c)]
    try:
        if W["EST_MULTI"]:
            h = min(len([g for g in organize_hand(rest, lvl, st) if g.get("cards")])
                    for st in W["EST_MULTI"])
        else:
            h = len([g for g in organize_hand(rest, lvl, W["EST_STYLE"]) if g.get("cards")]) \
                if rest else 0
    except NotImplementedError:
        h = -(-len(rest) // 3)
    for r in (101, 100):
        n = sum(1 for c in jk if c.r == r)
        if n:
            h += -(-n // 2)
    if len(_hands_cache5) > 60000:
        _hands_cache5.clear()
    _hands_cache5[k] = h
    return h


_hands_cache5p: Dict[str, int] = {}


def _phase_hands5(hand, lvl, W):
    src = int(W["PHASE_HANDS_SRC"])
    if src == 0:
        return _est_hands5(hand, lvl, W)
    k = f"{lvl}|p{src}|" + ",".join(sorted(f"{c.r}:{c.s}" for c in hand))
    hit = _hands_cache5p.get(k)
    if hit is not None:
        return hit
    jk = [c for c in hand if is_joker(c)]
    rest = [c for c in hand if not is_joker(c)]
    jh = 0
    for r in (101, 100):
        n = sum(1 for c in jk if c.r == r)
        if n:
            jh += -(-n // 2)

    def cnt_by(st):
        try:
            return len([g for g in organize_hand(rest, lvl, st) if g.get("cards")]) if rest else 0
        except NotImplementedError:
            return -(-len(rest) // 3)

    if src == 1:
        h = cnt_by(W["PLAN_STYLE"])
    else:
        cs = [cnt_by(st) for st in (1, 2, 3, 6)]
        h = min(cs) if src == 2 else max(cs)
    h += jh
    if len(_hands_cache5p) > 60000:
        _hands_cache5p.clear()
    _hands_cache5p[k] = h
    return h


def _build_plan5(my, lvl, W):
    jokers = [c for c in my if is_joker(c)]
    rest = [c for c in my if not is_joker(c)]
    groups = [g for g in organize_hand(rest, lvl, W["PLAN_STYLE"]) if g.get("cards")]
    for g in groups:
        if len(g["cards"]) == 5:
            m = _mk_move5(g["cards"], lvl)
            g["realType"] = m["interp"]["type"] if m else g["type"]
        else:
            g["realType"] = g["type"]
    by_card = {}
    for i, g in enumerate(groups):
        for c in g["cards"]:
            by_card[c.id] = i
    jc_s, jc_p = _joker_cands(jokers)
    j_groups = ([{"type": "single", "key": c["interp"]["key"], "cards": c["cards"]} for c in jc_s]
                + [{"type": "pair", "key": c["interp"]["key"], "cards": c["cards"]} for c in jc_p])
    group_sigs = {sig_of(g["cards"]) for g in groups}
    from_plan = [{"type": g["realType"], "key": g["key"], "cards": g["cards"]}
                 for g in groups if g["realType"] in ("bomb", "flush")]
    extra = []
    for b in _real_bombs(my, lvl):
        if sig_of(b["cards"]) not in group_sigs:
            extra.append(b)
    bombs = from_plan + extra
    split_targets = extra if W["F_FLUSH_NOSPLIT"] else []
    all_ = groups + j_groups
    all_by_card = {}
    for i, g in enumerate(all_):
        for c in g["cards"]:
            all_by_card[c.id] = i
    return {"groups": groups, "byCard": by_card, "jokers": jokers, "rest": rest,
            "jcS": jc_s, "jcP": jc_p, "jGroups": j_groups, "all": all_,
            "allByCard": all_by_card, "bombs": bombs, "extraBombs": extra,
            "splitBombTargets": split_targets}


def _move_cost5(cards, plan, lvl):
    touched = {}
    wild = 0
    for c in cards:
        if is_wild(c, lvl):
            wild += 1
        gi = plan["byCard"].get(c.id)
        if gi is None:
            continue
        touched[gi] = touched.get(gi, 0) + 1
    orphan = bomb_split = broken = 0
    for gi, k in touched.items():
        g = plan["groups"][gi]
        if k == len(g["cards"]):
            continue
        if g.get("realType") in ("bomb", "joker", "flush"):
            bomb_split += 1
        elif len(g["cards"]) - k == 1:
            orphan += 1
        else:
            broken += 1
    for b in plan["splitBombTargets"]:
        inside = [c for c in b["cards"] if any(x.id == c.id for x in cards)]
        if inside and len(inside) < len(b["cards"]):
            bomb_split += 1
    return {"orphan": orphan, "bombSplit": bomb_split, "wild": wild, "broken": broken}


def _split_scan5(cards, plan, lvl):
    touched = {}
    for c in cards:
        gi = plan["allByCard"].get(c.id)
        if gi is None:
            continue
        touched[gi] = touched.get(gi, 0) + 1
    viol = allowed = 0
    for gi, k in touched.items():
        g = plan["all"][gi]
        if k >= len(g["cards"]):
            continue
        special = all(is_joker(c) or c.r == lvl for c in g["cards"])
        if special:
            allowed += 1
        else:
            viol += 1
    return viol, allowed


def _find_reserve5(plan, lvl, tot_j, use_real):
    bombs = []
    src = (plan["bombs"] if use_real
           else [g for g in plan["groups"] if g["type"] in ("bomb", "flush")])
    for g in src:
        m = _mk_move5(g["cards"], lvl)
        if not m or not is_bomb_t(m["interp"]["type"]):
            continue
        bombs.append(m)
    for b in bombs:
        if not any(o is not b and bomb_cmp(o["interp"], b["interp"], tot_j) > 0 for o in bombs):
            return b
    return None


def _junk_delta5(cards, my, lvl, phase, W):
    total, used = {}, {}
    for c in my:
        if not is_joker(c):
            total[c.r] = total.get(c.r, 0) + 1
    for c in cards:
        if not is_joker(c):
            used[c.r] = used.get(c.r, 0) + 1
    d = 0
    for r, u in used.items():
        if u != 1 or r == lvl:
            continue
        t = total.get(r, 0)
        eligible = phase == 0 or ord_val(r, lvl) <= W["JUNK_LATE_MAX"]
        if not eligible:
            continue
        if t == 1:
            d += 1
        elif t - u == 1:
            d -= 1
    return d


def _junk_count5(hand, lvl, phase, W):
    cnt = {}
    for c in hand:
        if not is_joker(c):
            cnt[c.r] = cnt.get(c.r, 0) + 1
    j = 0
    for r, n in cnt.items():
        if n != 1 or r == lvl:
            continue
        if phase == 1 and ord_val(r, lvl) > W["JUNK_LATE_MAX"]:
            continue
        j += 1
    return j


def make_v5(patch=None):
    import functools
    from . import endgame as _eg
    W = dict(W5_0)
    if patch:
        W.update(patch)

    def phase_of(my_len, opp_len, my_hands):
        if W["PHASE_PLAYS"] > 0:
            if W["PHASE_PLAYS_MODE"] == 2:
                return 1 if min(my_hands, opp_len / W["CARDS_PER_HAND"]) <= W["PHASE_PLAYS"] else 0
            return 1 if my_hands <= W["PHASE_PLAYS"] else 0
        return 1 if min(my_len, opp_len) < W["PHASE_SWITCH"] else 0

    def opp_joker_state(my, opp, ctx, lvl):
        my_big = my_sm = my_wild = 0
        for c in my:
            if c.r == 101:
                my_big += 1
            elif c.r == 100:
                my_sm += 1
            elif is_wild(c, lvl):
                my_wild += 1
        o_big = o_sm = o_wild = 0
        for h in (ctx or {}).get("hist") or []:
            if h.get("seat") != opp:
                continue
            for c in h.get("cards") or []:
                if c.r == 101:
                    o_big += 1
                elif c.r == 100:
                    o_sm += 1
                elif is_wild(c, lvl):
                    o_wild += 1
        return {"bigJ": max(0, 2 - my_big - o_big),
                "smJ": max(0, 2 - my_sm - o_sm),
                "wild": max(0, 2 - my_wild - o_wild)}

    def reserve_state(my, lvl, opp_len, reserve):
        if not reserve:
            return {"free": True, "byEst": True, "byOpp": True}
        by_est = _est_hands5(my, lvl, W) <= W["RESERVE_EST"]
        by_opp = opp_len <= W["RESERVE_OPP_MAX"]
        return {"free": by_est or by_opp, "byEst": by_est, "byOpp": by_opp}

    def longest_combo_of(plan, lvl):
        best = None
        for g in plan["groups"]:
            if len(g["cards"]) < W["RESERVE_COMBO_MIN"]:
                continue
            rt = g.get("realType") or g["type"]
            if is_bomb_t(rt):
                continue
            if any(is_joker(c) or is_wild(c, lvl) for c in g["cards"]):
                continue
            if best is None or len(g["cards"]) > len(best["cards"]) or \
               (len(g["cards"]) == len(best["cards"]) and g["key"] > best["key"]):
                best = g
        return best

    def reserve_combo_of(plan, my, lvl, phase, S):
        if not W["RESERVE_COMBO"] or phase != 0:
            return None
        if not plan["bombs"]:
            return None
        if S["oppLen"] <= W["RESERVE_COMBO_OPP"]:
            return None
        best = longest_combo_of(plan, lvl)
        if not best:
            return None
        ids = {c.id for c in best["cards"]}
        rest = [c for c in my if c.id not in ids]
        if _est_hands5(rest, lvl, W) <= W["RESERVE_COMBO_REST"]:
            return None
        return best

    def refine5(my, lvl, rough, K, opp_len, phase):
        if W["EVAL_W"] == 0 and W["CTRL_W"] == 0 or len(rough) <= 1:
            return rough
        rough.sort(key=lambda c: -c["rough"])
        top = rough[:min(K, len(rough))]
        min_h = _m5.inf
        max_cv = -_m5.inf
        for cd in top:
            ids = {c.id for c in cd["cards"]}
            cd["rem"] = [c for c in my if c.id not in ids]
            cd["h"] = _est_hands5(cd["rem"], lvl, W)
            if phase == 0:
                cd["h"] += W["JUNK_R"] * _junk_count5(cd["rem"], lvl, 0, W)
            if cd["h"] < min_h:
                min_h = cd["h"]
            cd["cv"] = _ctrl_value(cd["rem"], lvl)
            if cd["cv"] > max_cv:
                max_cv = cd["cv"]
        for cd in top:
            cd["rough"] -= (W["EVAL_W"] * (cd["h"] - min_h) + W["BP_W"] * cd.get("bp", 0)
                            + (W["UNBEAT"] if cd.get("bp") == 0 else 0))
            if W["CTRL_W"]:
                cd["rough"] += W["CTRL_W"] * (cd["cv"] - max_cv)
            if opp_len is not None:
                cd["rough"] += W["RACE_W"] * (opp_len / W["CARDS_PER_HAND"] - cd["h"])
        return top

    def split_on(phase):
        m = int(W["FOLLOW_SPLIT"])
        if not m:
            return False
        p = int(W["FOLLOW_SPLIT_PHASE"])
        return p == 0 or (p == 1 and phase == 0) or (p == 2 and phase == 1)

    def decide_lead5(g, seat, S):
        my, lvl = S["my"], S["lvl"]
        tot_j = g.total_jokers
        plan = _build_plan5(my, lvl, W)
        phase = phase_of(len(my), S["oppLen"], S.get("myHands", 0))
        # 王炸制胜
        if W["JOKER_WIN"] and len(my) >= 4 and all(is_joker(c) for c in my):
            mv = _mk_move5([c for c in my if is_joker(c)][:4], lvl)
            if mv:
                return {"cards": mv["cards"]}
        # 一手走完
        if len(my) == len(plan["rest"]):
            for grp in plan["groups"]:
                if len(grp["cards"]) == len(my) and my:
                    return {"cards": list(grp["cards"])}
        if W["ONESHOT_MAX"] > 0 and len(my) <= W["ONESHOT_MAX"]:
            try:
                ps = parse_sel(my, lvl)
            except Exception:
                ps = []
            for p in ps:
                if p["type"] == "joker":
                    continue
                if p["n"] == len(my):
                    return {"cards": list(my)}
        reserve = _find_reserve5(plan, lvl, tot_j, W["F_FLUSH_RESERVE"]) if W["D_RESERVE"] else None
        rs = reserve_state(my, lvl, S["oppLen"], reserve)
        r_free = rs["free"]
        reserve_ids = {c.id for c in reserve["cards"]} if reserve else set()

        def is_reserve(cd):
            return bool(reserve) and any(c.id in reserve_ids for c in cd["cards"])

        cands, seen = [], set()

        def add(cards, mtype, key, extra=0):
            if not cards:
                return
            sig = ",".join(sorted(c.id for c in cards))
            if sig in seen:
                return
            seen.add(sig)
            cands.append({"cards": cards, "type": mtype, "key": key, "extra": extra})

        top_key = 0
        for grp in plan["groups"]:
            if not is_bomb_t(grp["type"]):
                top_key = max(top_key, grp["key"])
        for grp in plan["groups"]:
            if is_bomb_t(grp.get("realType")):
                continue
            add(grp["cards"], grp["realType"], grp["key"], 0)
        if W["D_JOKER"]:
            for c in plan["jcS"]:
                add(c["cards"], "single", c["interp"]["key"], 0)
            for c in plan["jcP"]:
                add(c["cards"], "pair", c["interp"]["key"], 0)
        by_r = {}
        for c in my:
            if not is_joker(c) and not is_wild(c, lvl):
                by_r.setdefault(c.r, []).append(c)
        for w in range(1, 11):
            rs_ = [_ra5(w + i) for i in range(5)]
            if all(by_r.get(r) for r in rs_):
                add([by_r[r][0] for r in rs_], "straight", w + 4, -2.0)
        for w in range(1, 13):
            rs_ = [_ra5(w + i) for i in range(3)]
            if all(len(by_r.get(r, [])) >= 2 for r in rs_):
                add([c for r in rs_ for c in by_r[r][:2]], "pairs", w + 2, -1.5)
        for w in range(1, 14):
            rs_ = [_ra5(w + i) for i in range(2)]
            if all(len(by_r.get(r, [])) >= 3 for r in rs_):
                add([c for r in rs_ for c in by_r[r][:3]], "plates", w + 1, -1.5)
        cnt = {}
        for c in my:
            cnt[c.r] = cnt.get(c.r, 0) + 1
        junk = [c for c in my
                if not is_joker(c) and ord_val(c.r, lvl) <= 700 and cnt.get(c.r) == 1]
        junk.sort(key=lambda c: ord_val(c.r, lvl))
        for c in junk[:6]:
            add([c], "single", ord_val(c.r, lvl), 0 if phase == 0 else -1.0)
        for grp in plan["groups"]:
            if grp["type"] == "triple":
                add(grp["cards"][:2], "pair", grp["key"], -3.0)
        # 牌型校正：5 张组以引擎真实解释为准
        for cd in cands:
            if len(cd["cards"]) != 5:
                continue
            real = _mk_move5(cd["cards"], lvl)
            if not real:
                continue
            if real["interp"]["type"] != cd["type"]:
                cd["type"] = real["interp"]["type"]
                cd["key"] = real["interp"]["key"]
        non_bomb, flush_c = [], []
        for cd in cands:
            if cd["type"] == "flush":
                if W["F_FLUSH_LEAD"]:
                    flush_c.append(cd)
            elif is_bomb_t(cd["type"]):
                pass
            else:
                non_bomb.append(cd)
        for cd in flush_c:
            cd["extra"] += W["FLUSH_LEAD"]
        pool_all = non_bomb + flush_c
        if phase == 0 and W["PHASE_NOWILD"]:
            f = [cd for cd in pool_all if not any(is_wild(x, lvl) for x in cd["cards"])]
            pool_all = f if f else pool_all
        rc = reserve_combo_of(plan, my, lvl, phase, S)
        rc_ids = {c.id for c in rc["cards"]} if rc else None
        pool_lead = pool_all
        if rc_ids:
            f = [cd for cd in pool_lead
                 if not any(c.id in rc_ids for c in cd["cards"])]
            if f:
                pool_lead = f
        rough = []
        for cd in pool_lead:
            cost = _move_cost5(cd["cards"], plan, lvl)
            if cost["bombSplit"] > 0:
                continue
            bp = beat_prob(cd["type"], len(cd["cards"]), cd["key"], S)
            s = 0.0
            s += W["PROGRESS"] * len(cd["cards"])
            s += W["SAFE"] * (1 - bp)
            s += W["TOP_CARD_BIAS"] * min(1.0, cd["key"] / 800)
            s -= W["ORPHAN"] * cost["orphan"]
            s -= W["BOMB_SPLIT"] * cost["bombSplit"]
            s -= W["WILD"] * cost["wild"]
            s += cd["extra"]
            if cd["type"] != "flush" and is_bomb_t(cd["type"]):
                s += W["BOMB_LEAD"]
            if len(plan["groups"]) >= 4 and cd["key"] >= top_key and not is_bomb_t(cd["type"]):
                s -= W["HOLD_TOP"]
            if phase == 0:
                jd = _junk_delta5(cd["cards"], my, lvl, 0, W)
                s += W["PHASE_STEAL_W"] * jd
                if len(cd["cards"]) == 1:
                    s += W["PHASE_SINGLE_W"]
            s += _shape_fit5(cd["type"], S["oppLen"])
            cd.update({"rough": s, "bp": bp})
            rough.append(cd)
        if not rough:
            usable = [b for b in (_mk_move5(x["cards"], lvl) for x in plan["bombs"])
                      if b and is_bomb_t(b["interp"]["type"]) and (r_free or not is_reserve(b))]
            usable.sort(key=functools.cmp_to_key(
                lambda a, b: bomb_cmp(a["interp"], b["interp"], tot_j)))
            if usable:
                return {"cards": usable[0]["cards"]}
            cs = sorted(my, key=lambda c: ord_val(c.r, lvl))
            return {"cards": [cs[0]]}
        top = refine5(my, lvl, rough, W["EVAL_TOPK"], S["oppLen"], phase)
        if S["oppLen"] <= W["BLOCK_AT"]:
            singles = ([cd for cd in top if len(cd["cards"]) == 1 and not is_joker(cd["cards"][0])]
                       + [cd for cd in rough if len(cd["cards"]) == 1 and not is_joker(cd["cards"][0])])
            if singles:
                b = singles[0]
                for cd in singles:
                    if ord_val(cd["cards"][0].r, lvl) > ord_val(b["cards"][0].r, lvl):
                        b = cd
                return {"cards": b["cards"]}
        best = top[0]
        for cd in top:
            if cd["rough"] > best["rough"]:
                best = cd
        return {"cards": best["cards"]}

    def pick_in_layer(pool, my, lvl, plan, S, phase):
        if not pool:
            return None
        rough = []
        for f in pool:
            c = _move_cost5(f["cards"], plan, lvl)
            bp = beat_prob(f["interp"]["type"], f["interp"]["n"], f["interp"]["key"], S)
            kn2 = min(1.5, f["interp"]["key"] / 14)
            s = 0.0
            s -= W["ORPHAN"] * c["orphan"]
            s -= W["BOMB_SPLIT"] * c["bombSplit"]
            s -= W["WILD"] * c["wild"]
            if split_on(phase) and W["SPLIT_W"] and f.get("__viol"):
                s -= W["SPLIT_W"] * f["__viol"]
            if W["BROKEN_W"] and c["broken"]:
                s -= W["BROKEN_W"] * c["broken"]
            s += W["SAFE"] * (1 - bp)
            if W["D_MINKEY"]:
                s -= W["MINKEY_W"] * kn2
            nf = dict(f)
            nf.update({"rough": s, "bp": bp})
            rough.append(nf)
        top = refine5(my, lvl, rough, max(W["EVAL_TOPK"], 6), S["oppLen"], phase)
        best = top[0]
        for cd in top:
            if cd["rough"] > best["rough"]:
                best = cd
        return best

    def decide_follow5(g, seat, S):
        my, lvl = S["my"], S["lvl"]
        tot_j = g.total_jokers
        plan = _build_plan5(my, lvl, W)
        phase = phase_of(len(my), S["oppLen"], S.get("myHands", 0))
        rc_f = reserve_combo_of(plan, my, lvl, phase, S)
        rc_ids_f = {c.id for c in rc_f["cards"]} if rc_f else None

        follows = [{"cards": cs, "interp": it}
                   for cs, it in gen_follows(my, g.cur["interp"], lvl, tot_j)]
        joker_win = W["JOKER_WIN"] and len(my) >= 4 and all(is_joker(c) for c in my)
        joker_bombs = [f for f in follows if f["interp"]["type"] == "joker"]
        if W["D_JOKER"]:
            follows = [f for f in follows if f["interp"]["type"] != "joker"]
        if joker_win and joker_bombs:
            return {"cards": joker_bombs[0]["cards"]}
        if g.cur["interp"]["type"] == "pair":
            have = {sig_of(f["cards"]) for f in follows}
            for jp in plan["jcP"]:
                if jp["interp"]["key"] > g.cur["interp"]["key"] and sig_of(jp["cards"]) not in have:
                    follows.append({"cards": jp["cards"], "interp": jp["interp"]})
        joker_usable = len(joker_bombs) > 0 and W["D_JOKER"] and S["oppLen"] <= 3
        if not follows and not joker_usable:
            return None

        normals = [f for f in follows if not is_bomb_t(f["interp"]["type"])]
        bombs_l = [f for f in follows if is_bomb_t(f["interp"]["type"])]

        reserve = _find_reserve5(plan, lvl, tot_j, W["F_FLUSH_RESERVE"]) if W["D_RESERVE"] else None
        rs = reserve_state(my, lvl, S["oppLen"], reserve)
        r_free = rs["free"]
        reserve_ids = {c.id for c in reserve["cards"]} if reserve else set()

        def is_reserve(f):
            return bool(reserve) and any(c.id in reserve_ids for c in f["cards"])

        sig_set = {sig_of(g_["cards"]) for g_ in plan["all"]}

        def in_group(f):
            return sig_of(f["cards"]) in sig_set

        cnt_by_r = {}
        for c in my:
            if not is_joker(c):
                cnt_by_r[c.r] = cnt_by_r.get(c.r, 0) + 1

        def not_split(f):
            if any(c.r < 100 and cnt_by_r.get(c.r, 0) >= 4 for c in f["cards"] if not is_joker(c)):
                return False
            if any(not is_joker(c) and cnt_by_r.get(c.r, 0) >= 4 for c in f["cards"]):
                return False
            for b in plan["splitBombTargets"]:
                inside = [c for c in b["cards"] if any(x.id == c.id for x in f["cards"])]
                if inside and len(inside) < len(b["cards"]):
                    return False
            return True

        def clean(arr):
            out = arr
            if W["F_NOSPLITBOMB"]:
                nb = [f for f in out if not_split(f)]
                if nb:
                    out = nb
                if phase == 0 and W["PHASE_NOSPLIT"] == 1:
                    out = [f for f in out if not_split(f)]
                if phase == 0 and W["PHASE_NOSPLIT"] == 2:
                    out = [f for f in out
                           if not_split(f) or _junk_delta5(f["cards"], my, lvl, 0, W) >= 0]
            if W["F_NOWILD"]:
                def no_w(f):
                    return not any(is_wild(c, lvl) for c in f["cards"])
                nw = [f for f in out if no_w(f)]
                if nw:
                    out = nw
                if phase == 0 and W["PHASE_NOWILD"]:
                    out = [f for f in out if no_w(f)]
            return out

        legal_normals = normals
        illegal_normals = []
        sp_on = split_on(phase)
        for f in normals:
            f["__viol"], _al = _split_scan5(f["cards"], plan, lvl)
        if sp_on:
            legal_normals = [f for f in normals if not f["__viol"]]
            illegal_normals = [f for f in normals if f["__viol"]]
        pool_a = [f for f in legal_normals if in_group(f)] if (W["D_LAYER"] and W["F_GROUP"]) else []
        pool_b = ([f for f in legal_normals if not in_group(f)] if W["D_LAYER"]
                  else legal_normals)
        pool_a = clean(pool_a)
        pool_b = clean(pool_b)
        if not pool_a and not pool_b:
            pool_a, pool_b = legal_normals, []
        if rc_ids_f:
            fa = [f for f in pool_a if not any(c.id in rc_ids_f for c in f["cards"])]
            fb = [f for f in pool_b if not any(c.id in rc_ids_f for c in f["cards"])]
            if fa or fb:
                pool_a, pool_b = fa, fb
        pool_b2 = []
        split_blocked = False
        if sp_on and illegal_normals and not pool_a and not pool_b:
            fb = [f for f in illegal_normals
                  if not rc_ids_f or not any(c.id in rc_ids_f for c in f["cards"])]
            if W["FOLLOW_SPLIT"] == 1:
                split_blocked = True
            else:
                pool_b2 = fb

        pool_c = ([] if S["oppLen"] > W["BOMB_OPP_LEN"]
                  else [f for f in bombs_l
                        if reserve is None or bomb_cmp(f["interp"], reserve["interp"], tot_j) < 0])
        pool_d = [f for f in bombs_l if is_reserve(f)] if r_free else []
        pool_e = joker_bombs if (W["D_JOKER"] and S["oppLen"] <= 3) else []
        pool_e_on = pool_e if W["JOKER_E"] else []

        layers = [(1, pool_a), (2, pool_b), (7, pool_b2), (3, pool_c), (4, pool_d), (5, pool_e_on)]
        if split_blocked:
            layers = [(i, p) for i, p in layers if i not in (3, 4)]
        if phase == 0 and W["PHASE_FOLLOW_STRICT"]:
            layers = layers[:1]
        for _lid, pool in layers:
            if not pool:
                continue
            best = pick_in_layer(pool, my, lvl, plan, S, phase)
            if best is not None:
                return {"cards": best["cards"]}
        return None

    def decide(g, seat, ctx=None):
        ctx = ctx or {"hist": []}
        eg = _eg.solve(g, seat, ctx, not (g.cur is not None and g.cur["seat"] != seat))
        if eg:
            return {"cards": eg["cards"]}
        lvl = g.hand_lvl()
        S = sense(g, seat, ctx, lvl)
        if W["PHASE_PLAYS"] > 0:
            S["myHands"] = _phase_hands5(S["my"], lvl, W)
        if W["JOKER_EXACT"] and S["opp"] >= 0:
            oj = opp_joker_state(S["my"], S["opp"], ctx, lvl)
            S["oppJokers"] = oj
            S["oppBigJ"] = oj["bigJ"]
            S["oppSmJ"] = oj["smJ"]
            S["oppWild"] = oj["wild"]
        if g.cur is not None and g.cur["seat"] != seat:
            return decide_follow5(g, seat, S)
        return decide_lead5(g, seat, S)

    return decide


ai_decide_v5 = make_v5()

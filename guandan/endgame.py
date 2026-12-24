# -*- coding: utf-8 -*-
"""通用确定性残局解算器（移植 server/guandan-endgame.js，v2/v4/v5 共用）。

场景：
- opp1（对手剩 1 张）：牌型封锁——组合牌型对手接不住；singles ≤ 1 = 必赢
- opp2/3（对手剩 2~3 张、我方领牌）：张数封锁——组张数 > 对手手牌数则绝对接不住

与 JS 的差异（有意为之，已注明）：
- 时延闸 Date.now()（30ms）跨机器非确定 → Python 侧只保留节点预算 20000；
  差分测试时 JS 侧同样钉死 Date.now，保证两侧走同一条搜索路径。
"""

import math
from typing import Dict, List, Optional

from .rules import (Card, is_joker, is_wild, ord_val, parse_sel, is_bomb_t,
                    gen_leads, gen_follows, interp_pref)
from .organize import organize_hand

STYLES = [1, 2, 3, 6]
NODE_BUDGET = 20000

_rest_cache: Dict[str, int] = {}
LAST_SEARCH = {"status": "none", "nodes": 0}


def _face_key(hand, lvl):
    return f"{lvl}|" + ",".join(sorted(f"{c.r}:{c.s}" for c in hand))


def rest_hands(hand, cards, lvl) -> float:
    ids = {c.id for c in cards}
    rem = [c for c in hand if c.id not in ids]
    if not rem:
        return 0
    key = _face_key(rem, lvl)
    hit = _rest_cache.get(key)
    if hit is not None:
        return hit
    best = math.inf
    for st in STYLES:
        try:
            n = len([g for g in organize_hand(rem, lvl, st) if g.get("cards")])
        except NotImplementedError:
            n = math.inf
        if n < best:
            best = n
    if best == math.inf:
        best = len(rem)
    if len(_rest_cache) > 40000:
        _rest_cache.clear()
    _rest_cache[key] = best
    return best


def greedy_plans(hand, lvl):
    try:
        cands = gen_leads(hand, lvl)
    except Exception:
        cands = []
    pool = [c for c in cands if c[0] and len(c[0]) >= 2]  # (cards, interp) 元组

    def build(forced):
        used = set()
        groups = []
        if forced is not None:
            f_cards, f_it = forced
            groups.append({"type": f_it["type"], "cards": list(f_cards)})
            used.update(c.id for c in f_cards)
        rest = [c for c in pool if c is not forced]
        rest.sort(key=lambda m: -len(m[0]))
        for cards, it in rest:
            if any(c.id in used for c in cards):
                continue
            groups.append({"type": it["type"], "cards": list(cards)})
            used.update(c.id for c in cards)
        for c in hand:
            if c.id not in used:
                groups.append({"type": "single", "cards": [c]})
        return groups

    out = []
    base = build(None)
    if base:
        out.append(base)
    windows = [c for c in pool if c[1]["type"] in ("straight", "pairs", "plates")]
    for w in windows:
        g = build(w)
        if g:
            out.append(g)
    return out


def build_plans(hand, lvl, stop_on_win):
    plans = []

    def push(groups, tag):
        if not groups:
            return False
        single_cards = [c for g in groups if g["type"] == "single" for c in g["cards"]]
        sorted_ = sorted(single_cards, key=lambda c: ord_val(c.r, lvl))
        second_small = sorted_[1] if len(sorted_) >= 2 else (sorted_[0] if sorted_ else None)
        p = {"style": tag, "groups": groups, "singleCards": single_cards,
             "singles": len(single_cards), "secondSmall": second_small,
             "bestGroup": None, "bestRest": math.inf}
        plans.append(p)
        return bool(stop_on_win and p["singles"] <= 1)

    for st in STYLES:
        try:
            groups = organize_hand(hand, lvl, st)
        except NotImplementedError:
            continue
        groups = [g for g in (groups or []) if g.get("cards")]
        if push(groups, f"{st}号理牌"):
            return plans
    i = 0
    for groups in greedy_plans(hand, lvl):
        i += 1
        if push(groups, f"贪心覆盖#{i}"):
            return plans
    return plans


def best_group_of(plan, hand, lvl):
    if plan["bestGroup"]:
        return plan
    best_group = None
    best_rest = math.inf
    for g in plan["groups"]:
        if g["type"] == "single":
            continue
        rh = rest_hands(hand, g["cards"], lvl)
        if rh < best_rest or (rh == best_rest and best_group and len(g["cards"]) > len(best_group["cards"])):
            best_rest = rh
            best_group = g
    plan["bestGroup"] = best_group
    plan["bestRest"] = best_rest
    return plan


def solve_lead_plan(hand, lvl):
    if not hand:
        return {"cards": [], "singles": 0, "secondSmall": None, "win": True, "why": "手牌已空"}
    plans = build_plans(hand, lvl, True)
    if not plans:
        return None
    with_combo = [p for p in plans
                  if p["bestGroup"] is not None
                  or any(g["type"] != "single" for g in p["groups"])]

    if not with_combo:  # 分支 A：全单张 → 出最大单张
        all_singles = []
        seen = set()
        for p in plans:
            for c in p["singleCards"]:
                if c.id not in seen:
                    seen.add(c.id)
                    all_singles.append(c)
        if not all_singles:
            return None
        best = all_singles[0]
        for c in all_singles:
            if ord_val(c.r, lvl) > ord_val(best.r, lvl):
                best = c
        return {"cards": [best], "singles": 1, "secondSmall": best, "win": False,
                "why": "凑不出任何组合 → 出最大的单张"}

    def key2(p):
        return ord_val(p["secondSmall"].r, lvl) if p["secondSmall"] else -1

    good = [p for p in with_combo if p["singles"] <= 1]
    if good:
        min_singles = min(p["singles"] for p in good)
        pool2 = [p for p in good if p["singles"] == min_singles]
        chosen = sorted(pool2, key=lambda p: (-key2(p), p["bestRest"]))[0]
        win = True
    else:  # 分支 C：第二小单牌最大
        chosen = sorted(with_combo, key=lambda p: (-key2(p), p["bestRest"]))[0]
        win = False
    best_group_of(chosen, hand, lvl)
    cards = chosen["bestGroup"]["cards"] if chosen["bestGroup"] else None
    if not cards:
        return None
    return {"cards": list(cards), "singles": chosen["singles"],
            "secondSmall": chosen["secondSmall"], "win": win, "why": ""}


def solve_follow_plan(g, seat, lvl):
    my = g.hands[seat]
    if not my:
        return None
    req = g.cur["interp"] if g.cur else None
    if not req:
        return None
    fs = gen_follows(my, req, lvl, g.total_jokers)
    if not fs:
        return None

    if len(my) >= 4 and all(is_joker(c) for c in my):  # 王炸制胜
        jb = next((f for f in fs if f[1]["type"] == "joker"), None)
        if jb:
            return {"cards": list(jb[0]), "scene": "opp1-follow", "win": True,
                    "why": "4 张王 → 王炸出完当场赢"}

    cands = []
    for cards, it in fs:
        ids = {c.id for c in cards}
        rem = [c for c in my if c.id not in ids]
        sub = solve_lead_plan(rem, lvl)
        cands.append({
            "cards": cards, "it": it, "rem": rem,
            "singles": sub["singles"] if sub else len(rem),
            "second": ord_val(sub["secondSmall"].r, lvl) if (sub and sub["secondSmall"]) else -1,
            "win": bool(sub and sub["win"]),
        })
    if not cands:
        return None

    if req["type"] == "single":
        def is_safe(c):
            t = c["it"]["type"]
            if t == "joker":
                return True
            if t == "single" and c["it"]["key"] >= 1000:
                return True
            return is_bomb_t(t)

        safe = [c for c in cands if is_safe(c)]
        if safe:
            best = sorted(safe, key=lambda c: (c["singles"], -c["second"]))[0]
        else:
            best = cands[0]
            for c in cands:
                if c["it"]["key"] > best["it"]["key"]:
                    best = c
    else:
        best = sorted(cands, key=lambda c: (c["singles"], -c["second"]))[0]
    return {"cards": list(best["cards"]), "scene": "opp1-follow", "win": best["win"], "why": ""}


# ---------- rank 级枚举（opp2/3 张数封锁） ----------

def _ra(p):
    return 14 if (p == 1 or p == 14) else p


WIN5 = [[_ra(w + i) for i in range(5)] for w in range(1, 11)]
WIN3 = [[_ra(w + i) for i in range(3)] for w in range(1, 13)]
WIN2 = [[_ra(w + i) for i in range(2)] for w in range(1, 14)]
RANKS = list(range(2, 15))
_IDX = lambda r: r - 2


def _shape_of(demand):
    return {"size": sum(d[1] for d in demand), "demand": demand}


def shapes_at(r, cnt, w):
    out = []
    have = cnt[_IDX(r)]
    for k in range(1, 4):
        if have + w >= k:
            out.append(_shape_of([[r, k]]))
    max_k = have + min(w, 3)
    for k in range(4, max_k + 1):
        out.append(_shape_of([[r, k]]))
    if have + w >= 3:
        for r2 in RANKS:
            if r2 == r:
                continue
            if cnt[_IDX(r2)] + w >= 2:
                out.append(_shape_of([[r, 3], [r2, 2]]))
    for win in WIN5:
        if r in win:
            out.append(_shape_of([[x, 1] for x in win]))
    for win in WIN3:
        if r in win:
            out.append(_shape_of([[x, 2] for x in win]))
    for win in WIN2:
        if r in win:
            out.append(_shape_of([[x, 3] for x in win]))
    return out


def apply_shape(cnt, w, sh):
    need = 0
    nc = cnt[:]
    for rk, n in sh["demand"]:
        i = _IDX(rk)
        have = nc[i]
        take = have if have < n else n
        nc[i] = have - take
        need += n - take
    if need > w or need > 3:
        return None
    return {"cnt": nc, "W": w - need}


def one_rank_remainder(cnt, w, thr):
    r = -1
    total = w
    for i in range(len(cnt)):
        if not cnt[i]:
            continue
        if r >= 0:
            return False
        r = i + 2
        total += cnt[i]
    return 0 < total <= thr and total <= 3


def _lowest_rank(cnt):
    for i in range(len(cnt)):
        if cnt[i]:
            return i + 2
    return -1


def dfs_cover(cnt, w, thr, allow_small, budget, out):
    if budget["n"] <= 0:
        return False
    budget["n"] -= 1
    total = w + sum(cnt)
    if total == 0:
        return True
    if allow_small and one_rank_remainder(cnt, w, thr):
        out.append({"remainder": True, "cnt": cnt[:], "W": w})
        return True
    r = _lowest_rank(cnt)
    if r < 0:
        if w >= 4:
            out.append({"demand": [[0, w]], "size": w, "allWild": True})
            return True
        return False
    for sh in shapes_at(r, cnt, w):
        if sh["size"] <= thr:
            continue
        ap = apply_shape(cnt, w, sh)
        if ap is None:
            continue
        out.append(sh)
        if dfs_cover(ap["cnt"], ap["W"], thr, allow_small, budget, out):
            return True
        out.pop()
    return False


def _materialize_shape(hand, lvl, sh, wilds, wild_start):
    by_rank: Dict[int, List[Card]] = {}
    for c in hand:
        if is_joker(c) or is_wild(c, lvl):
            continue
        by_rank.setdefault(c.r, []).append(c)
    out = []
    wi = wild_start
    for rk, n in sh["demand"]:
        arr = by_rank.get(rk, [])
        for _ in range(n):
            if arr:
                out.append(arr.pop(0))
            else:
                out.append(wilds[wi])
                wi += 1
    return out, wi - wild_start


def find_win_plan(hand, lvl, thr, extra=None):
    ex = extra or {}
    jokers = [c for c in hand if is_joker(c)]
    big_j = [c for c in jokers if c.r == 101]
    small_j = [c for c in jokers if c.r == 100]
    wilds = [c for c in hand if is_wild(c, lvl)]

    total_jokers = ex.get("totalJokers") or 4
    decks = max(1, round(total_jokers / 2))
    table_big_j = 0
    for h in ex.get("hist") or []:
        for c in h.get("cards") or []:
            if c.r == 101:
                table_big_j += 1
    opp_big_j = max(0, decks - len(big_j) - table_big_j)
    free_j = big_j + (small_j if opp_big_j == 0 else [])
    locked_j = [] if opp_big_j == 0 else small_j

    cnt = [0] * 13
    for c in hand:
        if is_joker(c) or is_wild(c, lvl):
            continue
        cnt[_IDX(c.r)] += 1
    w = len(wilds)
    allow_small = len(locked_j) == 0

    budget = {"n": ex.get("nodes") or NODE_BUDGET}
    shapes = []
    global LAST_SEARCH
    LAST_SEARCH = {"status": "none", "nodes": 0}
    ok = dfs_cover(cnt, w, thr, allow_small, budget, shapes)
    used = (ex.get("nodes") or NODE_BUDGET) - budget["n"]
    if not ok:
        LAST_SEARCH = {"status": "budget" if budget["n"] <= 0 else "none", "nodes": used}
        return None
    LAST_SEARCH = {"status": "found", "nodes": used}

    groups = []
    wild_start = 0
    for sh in shapes:
        if sh.get("remainder"):
            by_rank: Dict[int, List[Card]] = {}
            for c in hand:
                if is_joker(c) or is_wild(c, lvl):
                    continue
                by_rank.setdefault(c.r, []).append(c)
            cards = []
            for i in range(len(sh["cnt"])):
                if not sh["cnt"][i]:
                    continue
                arr = by_rank.get(i + 2, [])
                for _ in range(sh["cnt"][i]):
                    cards.append(arr.pop(0))
            for k in range(sh["W"]):
                cards.append(wilds[wild_start + k])
            wild_used = sh["W"]
        elif sh.get("allWild"):
            cards = wilds[wild_start:wild_start + sh["size"]]
            wild_used = sh["size"]
        else:
            cards, wild_used = _materialize_shape(hand, lvl, sh, wilds, wild_start)
        wild_start += wild_used
        if not cards:
            return None
        groups.append({"cards": cards, "size": len(cards), "small": sh.get("remainder", False)})
    for c in free_j:
        groups.append({"cards": [c], "size": 1, "free": True})
    if locked_j:
        groups.append({"cards": list(locked_j), "size": len(locked_j), "small": True})

    for g in groups:  # 合法性自检
        if not g["cards"]:
            return None
        ps = parse_sel(g["cards"], lvl)
        if not ps:
            return None
        import functools
        ps.sort(key=functools.cmp_to_key(interp_pref))
        g["type"] = ps[0]["type"]
        g["bomb"] = is_bomb_t(ps[0]["type"])
    seen = set()
    for g in groups:
        for c in g["cards"]:
            if c.id in seen:
                return None
            seen.add(c.id)
    if len(seen) != len(hand):
        return None
    smalls = [g for g in groups if g.get("small")]
    if len(smalls) > 1:
        return None
    return {"groups": groups, "free": [g for g in groups if g.get("free")],
            "small": smalls[0] if smalls else None, "nodes": budget["n"]}


def solve_lead_plan_by_size(hand, lvl, thr, extra=None):
    if not hand:
        return None
    plan = find_win_plan(hand, lvl, thr, extra)
    if not plan:
        return None
    bigs = [g for g in plan["groups"] if not g.get("small") and not g.get("free")]
    if bigs:
        sorted_ = sorted(bigs, key=lambda g: (1 if g.get("bomb") else 0, len(g["cards"])))
        return {"cards": list(sorted_[0]["cards"]), "win": True, "why": ""}
    if plan["free"]:
        return {"cards": list(plan["free"][0]["cards"]), "win": True, "why": ""}
    if plan["small"]:
        return {"cards": list(plan["small"]["cards"]), "win": True, "why": ""}
    return None


def solve(g, seat, ctx, is_lead) -> Optional[Dict]:
    if not g or not g.hands or seat >= len(g.hands) or not g.hands[seat]:
        return None
    if not isinstance(is_lead, bool):
        return None
    lvl = g.hand_lvl()
    opp = next((s for s in range(len(g.seats))
                if s != seat and s < len(g.hands) and g.hands[s] and len(g.hands[s])), -1)
    if opp < 0:
        return None
    if len(g.hands[opp]) != 1:
        thr = 0
        for s in range(len(g.seats)):
            if s == seat:
                continue
            h = g.hands[s] if s < len(g.hands) else None
            if h and len(h) > thr:
                thr = len(h)
        if thr not in (2, 3):
            return None
        if not is_lead:
            return None
        rs = solve_lead_plan_by_size(g.hands[seat], lvl, thr,
                                     {"totalJokers": g.total_jokers,
                                      "hist": (ctx or {}).get("hist") or [],
                                      "seat": seat})
        if not rs or not rs["cards"]:
            return None
        mine2 = {c.id for c in g.hands[seat]}
        if not all(c.id in mine2 for c in rs["cards"]):
            return None
        if not parse_sel(rs["cards"], lvl):
            return None
        return {"cards": rs["cards"], "scene": f"opp{thr}-lead", "why": rs["why"],
                "win": True}

    r = solve_lead_plan(g.hands[seat], lvl) if is_lead else solve_follow_plan(g, seat, lvl)
    if not r or not r["cards"]:
        return None
    mine = {c.id for c in g.hands[seat]}
    if not all(c.id in mine for c in r["cards"]):
        return None
    if not parse_sel(r["cards"], lvl):
        return None
    return {"cards": r["cards"], "scene": "opp1-lead" if is_lead else "opp1-follow",
            "why": r.get("why", ""), "win": bool(r.get("win"))}

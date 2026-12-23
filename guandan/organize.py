# -*- coding: utf-8 -*-
"""理牌器 organizeHand（移植 engine.js 288~643 行）。

风格 1（分阶段贪心）/2（炸弹最多）/3（最少出手）/6（少单张贪心→炸弹最多收尾）
全部支持——endgame.js 的 STYLES=[1,2,3,6] 全都要用。风格 4/5 是纯排序视图
（UI 专用），AI 链路用不到，未移植。
"""

from typing import List, Dict, Optional

from .rules import (Card, is_joker, is_wild, ord_val, pos_to_rank, parse_sel,
                    is_bomb_t)

PRIO = {"joker": 1, "flush": 2, "bomb": 3, "plates": 4, "straight": 5,
        "pairs": 6, "triple2": 7, "triple": 8, "pair": 9, "single": 10,
        "sorted": 10, "suit": 10}
SORT_MAXG = 8
S6_ISO, S6_BOMB, S6_ITER, S6_EVAL = 50, 100, 40, 90


def sig_of(cards: List[Card]) -> str:
    return ",".join(sorted(c.id for c in cards))


def organize_hand(hand: List[Card], level: int, style: int) -> List[Dict]:
    if style not in (1, 2, 3, 6):
        raise NotImplementedError(f"organize_hand 风格 {style} 暂未移植（AI 链路只需 1/2/3/6）")

    wilds0 = [c for c in hand if is_wild(c, level)]
    jokers = [c for c in hand if is_joker(c)]
    pool: Dict[int, List[Card]] = {}
    for c in hand:
        if not is_joker(c) and not is_wild(c, level):
            pool.setdefault(c.r, []).append(c)
    wild_left: List[Card] = wilds0[:]
    groups: List[Dict] = []

    def cnt_of(r):
        return len(pool.get(r, []))

    def take_r(r, k) -> List[Card]:
        arr = pool.get(r, [])
        real = arr[:min(k, len(arr))]
        del arr[:len(real)]
        # 与 JS splice 一致：癞子不够时有多少给多少（调用方过滤 None/短组）
        n_wild = min(k - len(real), len(wild_left))
        return real + [wild_left.pop(0) for _ in range(n_wild)]

    def pick_rs(r, s) -> Optional[Card]:
        arr = pool.get(r, [])
        for i, c in enumerate(arr):
            if c.s == s:
                return arr.pop(i)
        return wild_left.pop(0) if wild_left else None

    def win_ranks(w):
        return [pos_to_rank(p) for p in range(w, w + 5)]

    def cands():
        out = []
        w_cap = min(len(wild_left), 3)
        if len(jokers) >= 4:
            out.append({"type": "joker", "n": len(jokers), "key": 999, "prio": PRIO["joker"]})
        for w in range(1, 11):
            for s in range(4):
                miss = sum(1 for r in win_ranks(w)
                           if not any(c.s == s for c in pool.get(r, [])))
                if miss <= w_cap:
                    out.append({"type": "flush", "n": 5, "key": w + 4,
                                "prio": PRIO["flush"], "win": w, "suit": s, "wild": miss > 0})
        for r in range(2, 15):
            c0 = cnt_of(r)
            max_k = c0 + (w_cap if c0 > 0 else 0)
            if max_k >= 4:
                kk = min(max_k if style != 1 else (max_k if c0 < 4 else c0), 27)
                out.append({"type": "bomb", "n": kk, "key": ord_val(r, level),
                            "prio": PRIO["bomb"], "r": r, "k": kk, "wild": c0 < 4})
        for w in range(1, 14):
            r1, r2 = pos_to_rank(w), pos_to_rank(w + 1)
            miss = max(0, 3 - cnt_of(r1)) + max(0, 3 - cnt_of(r2))
            if miss <= w_cap and cnt_of(r1) + cnt_of(r2) >= 3:
                out.append({"type": "plates", "n": 6, "key": w + 1, "prio": PRIO["plates"], "win": w})
        for rt in range(2, 15):
            use_w3 = max(0, 3 - cnt_of(rt))
            if use_w3 > w_cap:
                continue
            rp = None
            for r2 in range(2, 15):
                if r2 == rt:
                    continue
                left = w_cap - use_w3
                if cnt_of(r2) >= 2 or (cnt_of(r2) >= 1 and left >= 1):
                    if rp is None or ord_val(r2, level) < ord_val(rp, level):
                        rp = r2
            if rp is not None:
                out.append({"type": "triple2", "n": 5, "key": ord_val(rt, level),
                            "prio": PRIO["triple2"], "rt": rt, "rp": rp})
        for w in range(1, 13):
            rs = [pos_to_rank(w + i) for i in range(3)]
            miss = sum(max(0, 2 - cnt_of(r)) for r in rs)
            if miss <= w_cap:
                out.append({"type": "pairs", "n": 6, "key": w + 2, "prio": PRIO["pairs"], "win": w})
        for w in range(1, 11):
            miss = sum(1 for r in win_ranks(w) if cnt_of(r) == 0)
            if miss <= w_cap:
                out.append({"type": "straight", "n": 5, "key": w + 4,
                            "prio": PRIO["straight"], "win": w})
        for r in range(2, 15):
            if cnt_of(r) + (w_cap if cnt_of(r) > 0 else 0) >= 3:
                out.append({"type": "triple", "n": 3, "key": ord_val(r, level),
                            "prio": PRIO["triple"], "r": r, "k": max(3, min(cnt_of(r), 3))})
        return out

    def materialize(cd) -> List[Card]:
        cards: List[Optional[Card]] = []
        t = cd["type"]
        if t == "joker":
            cards = jokers[:]
            del jokers[:]
        elif t == "flush":
            cards = [pick_rs(pos_to_rank(p), cd["suit"]) for p in range(cd["win"], cd["win"] + 5)]
        elif t == "bomb":
            cards = take_r(cd["r"], cd["k"])
        elif t == "plates":
            cards = take_r(pos_to_rank(cd["win"]), 3) + take_r(pos_to_rank(cd["win"] + 1), 3)
        elif t == "triple2":
            cards = take_r(cd["rt"], 3) + take_r(cd["rp"], 2)
        elif t == "pairs":
            for i in range(3):
                cards += take_r(pos_to_rank(cd["win"] + i), 2)
        elif t == "straight":
            out = []
            for r in win_ranks(cd["win"]):
                got = take_r(r, 1)
                out.append(got[0] if got else None)
            cards = out
        elif t == "triple":
            cards = take_r(cd["r"], cd["k"])
        return [c for c in cards if c is not None]

    def better(a, b):
        if a["n"] != b["n"]:
            return a["n"] > b["n"]
        if a["prio"] != b["prio"]:
            return a["prio"] < b["prio"]
        return a["key"] < b["key"]

    if style == 6:
        # ===== 少单张：单张驱动贪心（每轮为每张单张枚举宿主，模拟取牌打分取最优）=====
        def real_interp(cs, host_type):
            if len(cs) != 5 or host_type != "straight":
                return None
            ps = parse_sel(cs, level)
            if not ps:
                return None
            bp = ps[0]
            for p in ps:  # 炸弹解释优先，其次 key 大者（与 interpPref 同语义）
                ab, bb = is_bomb_t(p["type"]), is_bomb_t(bp["type"])
                if ab != bb:
                    if ab:
                        bp = p
                    continue
                if not ab and p["key"] > bp["key"]:
                    bp = p
            return bp

        def strength_of(h_, cs):
            if is_bomb_t(h_["type"]):
                return 2
            ri = real_interp(cs, h_["type"])
            return 2 if (ri and is_bomb_t(ri["type"])) else 1

        def rest_of():
            a = [c for arr in pool.values() for c in arr]
            return a + jokers[:] + wild_left[:]

        hc: Dict[str, int] = {}

        def hands_of():
            h_ = rest_of()
            if not h_:
                return 0
            k = f"{len(h_)}|" + ",".join(sorted(f"{c.r}:{c.s}" for c in h_))
            hit = hc.get(k)
            if hit is not None:
                return hit
            try:
                v = len([g for g in organize_hand(h_, level, 3) if g.get("cards")])
            except Exception:
                v = -(-len(h_) // 3)
            if len(hc) > 20000:
                hc.clear()
            hc[k] = v
            return v

        def s6_iso():
            return sum(1 for arr in pool.values() if len(arr) == 1)

        def s6_flush():
            suits: Dict[int, set] = {}
            for arr in pool.values():
                for c in arr:
                    suits.setdefault(c.s, set()).add(c.r)
            n = 0
            for ranks in suits.values():
                used = set()
                for w in range(1, 11):
                    rs = [pos_to_rank(w + i) for i in range(5)]
                    if not all(r in ranks for r in rs):
                        continue
                    if any(r in used for r in rs):
                        continue
                    used.update(rs)
                    n += 1
            return n

        def s6_score():
            n_bomb = sum(1 for arr in pool.values() if len(arr) >= 4) + s6_flush()
            return -s6_iso() * S6_ISO + n_bomb * S6_BOMB - hands_of()

        def snap():
            return {r: arr[:] for r, arr in pool.items()}, wild_left[:]

        def back(st):
            pool.clear()
            pool.update(st[0])
            del wild_left[:]
            wild_left.extend(st[1])

        def hosts_for(r):
            out = []
            cw = min(len(wild_left), 3)
            c = cnt_of(r)
            if c + cw >= 3:
                out.append({"type": "triple", "n": 3, "key": ord_val(r, level),
                            "prio": PRIO["triple"], "r": r, "k": max(3, min(c, 3))})
                if c + cw >= 4:
                    kk = min(c + cw, 27)
                    out.append({"type": "bomb", "n": kk, "key": ord_val(r, level),
                                "prio": PRIO["bomb"], "r": r, "k": kk})
            lw = cw - max(0, 3 - c)
            if lw >= 0:
                for rp in range(2, 15):
                    if rp == r:
                        continue
                    if cnt_of(rp) >= 2 or (cnt_of(rp) >= 1 and lw >= 1):
                        out.append({"type": "triple2", "n": 5, "key": ord_val(r, level),
                                    "prio": PRIO["triple2"], "rt": r, "rp": rp})
            for rt in range(2, 15):
                if rt == r:
                    continue
                l2 = cw - max(0, 3 - cnt_of(rt))
                if l2 < 1:
                    continue
                if c >= 2 or (c >= 1 and l2 >= 1):
                    out.append({"type": "triple2", "n": 5, "key": ord_val(rt, level),
                                "prio": PRIO["triple2"], "rt": rt, "rp": r})
            for w in range(1, 11):
                rs = win_ranks(w)
                if r not in rs:
                    continue
                if sum(1 for x in rs if cnt_of(x) == 0) <= cw:
                    out.append({"type": "straight", "n": 5, "key": w + 4,
                                "prio": PRIO["straight"], "win": w})
                for s2 in range(4):
                    m = sum(1 for x in rs
                            if not any(c2.s == s2 for c2 in pool.get(x, [])))
                    if m <= cw:
                        out.append({"type": "flush", "n": 5, "key": w + 4,
                                    "prio": PRIO["flush"], "win": w, "suit": s2})
            for w in range(1, 13):
                rs = [pos_to_rank(w + i) for i in range(3)]
                if r not in rs:
                    continue
                if sum(max(0, 2 - cnt_of(x)) for x in rs) <= cw:
                    out.append({"type": "pairs", "n": 6, "key": w + 2,
                                "prio": PRIO["pairs"], "win": w})
            for w in range(1, 14):
                rs = [pos_to_rank(w + i) for i in range(2)]
                if r not in rs:
                    continue
                if max(0, 3 - cnt_of(rs[0])) + max(0, 3 - cnt_of(rs[1])) <= cw:
                    out.append({"type": "plates", "n": 6, "key": w + 1,
                                "prio": PRIO["plates"], "win": w})
            return out

        for _it in range(S6_ITER):
            iso = [r for r, arr in pool.items() if len(arr) == 1]
            if not iso:
                break
            iso.sort(key=lambda x: ord_val(x, level))
            base = s6_score()
            best = None
            best_s = base
            best_str = 0
            ev = 0
            done = False
            for r in iso:
                if done:
                    break
                for H in hosts_for(r):
                    ev += 1
                    if ev > S6_EVAL:
                        done = True
                        break
                    st = snap()
                    cs = materialize(H)
                    if len(cs) < (3 if H["type"] == "triple" else H["n"]):
                        back(st)
                        continue
                    s = s6_score()
                    back(st)
                    if s > best_s:
                        best_s, best, best_str = s, H, strength_of(H, cs)
                    elif s == best_s and best is not None:
                        str_ = strength_of(H, cs)
                        if str_ > best_str:
                            best, best_str = H, str_
            if best is None:
                break
            gcards = materialize(best)
            ri = real_interp(gcards, best["type"])
            gtype = ri["type"] if ri else best["type"]
            gkey = ri["key"] if ri else best["key"]
            groups.append({"type": gtype, "prio": PRIO[gtype], "key": gkey, "cards": gcards})

    if style in (2, 6):
        # ===== 炸弹最多：三层深度优先（同花顺子集 → 普通炸 → 剩余癞子），子集安全阀 512 =====
        while len(jokers) >= 4:
            groups.append({"type": "joker", "prio": PRIO["joker"], "key": 999,
                           "cards": [jokers.pop(0) for _ in range(4)]})
        w0 = len(wild_left)
        fs_cand = []
        for w in range(1, 11):
            for s in range(4):
                cards, ok = [], True
                for r in win_ranks(w):
                    c = next((x for x in pool.get(r, []) if x.s == s), None)
                    if not c:
                        ok = False
                        break
                    cards.append(c)
                if ok:
                    fs_cand.append({"w": w, "s": s, "ranks": win_ranks(w), "cards": cards})
        subsets: List[List[dict]] = [[]]
        for k in range(1, len(fs_cand) + 1):
            if len(subsets) >= 512:
                break

            def rec(start, cur):
                if len(cur) == k:
                    subsets.append(cur[:])
                    return
                for i in range(start, len(fs_cand)):
                    if len(subsets) >= 512:
                        return
                    f = fs_cand[i]
                    if any(c in g["_cards"] for g in cur for c in f["cards"]):
                        continue
                    cur.append({"w": f["w"], "s": f["s"], "ranks": f["ranks"], "_cards": f["cards"]})
                    rec(i + 1, cur)
                    cur.pop()

            rec(0, [])
        best = None
        for F in subsets:
            used = {c.id for f in F for c in f["_cards"]}
            rem = {r: [c for c in arr if c.id not in used] for r, arr in pool.items()}
            rem = {r: arr for r, arr in rem.items() if arr}
            w = w0
            plan_bombs, plan_flush3 = [], []
            b2 = 0
            for r in range(2, 15):
                arr = rem.get(r, [])
                while len(arr) >= 4:
                    del arr[0:4]
                    plan_bombs.append({"r": r, "real": 4, "wilds": 0})
                    b2 += 1
            for r in range(2, 15):
                arr = rem.get(r, [])
                if len(arr) == 3 and w >= 1:
                    del arr[0:3]
                    plan_bombs.append({"r": r, "real": 3, "wilds": 1})
                    w -= 1
                    b2 += 1
            fl3 = 0
            for fw in range(1, 11):
                if w < 1:
                    break
                for s in range(4):
                    if w < 1:
                        break
                    ranks = win_ranks(fw)
                    take, miss = [], 0
                    for r in ranks:
                        c = next((x for x in rem.get(r, []) if x.s == s), None)
                        if c:
                            take.append(c)
                        else:
                            miss += 1
                    if 0 < miss <= 3 and miss <= w:
                        for c in take:
                            rem[c.r].remove(c)
                        plan_flush3.append({"w": fw, "s": s, "ranks": ranks})
                        w -= miss
                        fl3 += 1
            b3 = 0
            for r in range(2, 15):
                arr = rem.get(r, [])
                if len(arr) >= 2 and w >= 2:
                    del arr[0:2]
                    plan_bombs.append({"r": r, "real": 2, "wilds": 2})
                    w -= 2
                    b3 += 1
            for r in range(2, 15):
                arr = rem.get(r, [])
                if len(arr) >= 1 and w >= 3:
                    del arr[0:1]
                    plan_bombs.append({"r": r, "real": 1, "wilds": 3})
                    w -= 3
                    b3 += 1
            total = len(F) + b2 + fl3 + b3
            if best is None or total > best[0]:
                best = (total, F, plan_bombs, plan_flush3)
        if best:
            _, F, plan_bombs, plan_flush3 = best
            for f in F:
                groups.append({"type": "flush", "prio": PRIO["flush"], "key": f["w"] + 4,
                               "win": f["w"], "cards": [pick_rs(r, f["s"]) for r in f["ranks"]]})
            for b in plan_bombs:
                groups.append({"type": "bomb", "prio": PRIO["bomb"],
                               "key": ord_val(b["r"], level),
                               "cards": take_r(b["r"], b["real"]) +
                                        [wild_left.pop(0) for _ in range(b["wilds"])],
                               "_r": b["r"]})
            for f in plan_flush3:
                groups.append({"type": "flush", "prio": PRIO["flush"], "key": f["w"] + 4,
                               "win": f["w"], "cards": [pick_rs(r, f["s"]) for r in f["ranks"]]})
        # 强化：剩余零牌并入同点炸；剩余癞子并入最小炸（组合癞子 ≤3）
        for r in range(2, 15):
            arr = pool.get(r)
            if not arr:
                continue
            bomb = next((g for g in groups if g["type"] == "bomb" and g.get("_r") == r), None)
            if bomb:
                bomb["cards"].extend(arr[:])
                del arr[:]
        back = []
        while wild_left:
            wl = wild_left.pop(0)
            cand = [g for g in groups if g["type"] == "bomb"
                    and sum(1 for c in g["cards"] if is_wild(c, level)) < 3]
            cand.sort(key=lambda g: g["key"])
            if cand:
                cand[0]["cards"].append(wl)
            else:
                back.append(wl)
        wild_left.extend(back)
        # 尾部：钢板→顺子→连对→三带二→三张
        for t in ("plates", "straight", "pairs", "triple2", "triple"):
            while True:
                cs = [c for c in cands() if c["type"] == t]
                if not cs:
                    break
                bt = cs[0]
                for c in cs:
                    if better(c, bt):
                        bt = c
                groups.append({"type": bt["type"], "prio": bt["prio"], "key": bt["key"],
                               "cards": materialize(bt)})
    elif style == 3:
        while True:  # 单遍贪心：张数最多优先
            cs = [c for c in cands() if c["n"] >= 3]
            if not cs:
                break
            best = cs[0]
            for c in cs:
                if better(c, best):
                    best = c
            groups.append({"type": best["type"], "prio": best["prio"], "key": best["key"],
                           "cards": materialize(best)})
    else:
        # 风格1：王炸→纯同花顺→补配同花顺→纯普通炸→补配普通炸→钢板→顺子→连对→三带二→三张
        phases = [
            lambda cs: [c for c in cs if c["type"] == "joker"],
            lambda cs: [c for c in cs if c["type"] == "flush" and not c["wild"]],
            lambda cs: [c for c in cs if c["type"] == "flush" and c["wild"]],
            lambda cs: [c for c in cs if c["type"] == "bomb" and not c["wild"]],
            lambda cs: [c for c in cs if c["type"] == "bomb" and c["wild"]],
            lambda cs: [c for c in cs if c["type"] == "plates"],
            lambda cs: [c for c in cs if c["type"] == "straight"],
            lambda cs: [c for c in cs if c["type"] == "pairs"],
            lambda cs: [c for c in cs if c["type"] == "triple2"],
            lambda cs: [c for c in cs if c["type"] == "triple"],
        ]
        for f in phases:
            while True:
                cs = f(cands())
                if not cs:
                    break
                best = cs[0]
                for c in cs:
                    if better(c, best):
                        best = c
                groups.append({"type": best["type"], "prio": best["prio"], "key": best["key"],
                               "cards": materialize(best)})

    # 终局捷径：按点数配对，余下单张
    tail = []
    bigs = [j for j in jokers if j.r == 101]
    smalls = [j for j in jokers if j.r == 100]
    for arr in (bigs, smalls):
        for i in range(0, len(arr) - 1, 2):
            tail.append({"type": "pair", "prio": 9, "key": 1000 if arr[0].r == 101 else 900,
                         "cards": [arr[i], arr[i + 1]]})
        if len(arr) % 2:
            tail.append({"type": "single", "prio": 10,
                         "key": 1000 if arr[0].r == 101 else 900,
                         "cards": [arr[-1]]})
    merged = {r: arr[:] for r, arr in pool.items()}
    if wild_left:
        merged.setdefault(level, [])
        merged[level] = merged[level] + wild_left[:]
    for r in sorted(merged.keys(), key=lambda x: ord_val(x, level)):
        arr = merged[r]
        for i in range(0, len(arr) - 1, 2):
            tail.append({"type": "pair", "prio": 9, "key": ord_val(r, level),
                         "cards": [arr[i], arr[i + 1]]})
        if len(arr) % 2:
            tail.append({"type": "single", "prio": 10, "key": ord_val(r, level),
                         "cards": [arr[-1]]})
    return sorted(groups + tail, key=lambda g: (g["prio"], g["key"]))

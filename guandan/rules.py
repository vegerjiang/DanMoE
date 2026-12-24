# -*- coding: utf-8 -*-
"""掼蛋规则层：牌、牌型解析、压牌判定、合法出牌枚举。

逐函数对齐 h5_game `server/guandan-engine.js`（vendor/guandan-engine.js 切片），
差异测试以 JS 引擎为准（tools/dump_cases.js + tests/test_engine_diff.py）。

牌：Card(id: str, r: int, s: int)。r: 2..14 普通点数、100 小王、101 大王；
s: 0♠ 1♥ 2♣ 3♦，王为 -1。id 形如 "17"（副1 第18张），与 JS 完全一致。
"""

from typing import NamedTuple, Optional, List, Dict, Tuple


class Card(NamedTuple):
    id: str
    r: int
    s: int


def is_joker(c: Card) -> bool:
    return c.r >= 100


def is_wild(c: Card, lvl: int) -> bool:
    """癞子（逢人配）= 当级红桃。"""
    return c.r == lvl and c.s == 1 and lvl <= 14


def ord_val(r: int, lvl: int) -> int:
    if r == 101:
        return 1000
    if r == 100:
        return 900
    if r == lvl:
        return 800
    return 1 if r == 2 else r


def card_ord(c: Card, lvl: int) -> int:
    return ord_val(c.r, lvl)


def pos_to_rank(p: int) -> int:
    return 14 if (p == 1 or p == 14) else p


def mulberry32(seed: int):
    """与 JS Math 同源的可复现随机流（32 位包裹运算逐位对齐）。返回可调用对象。"""
    class _Rng:
        __slots__ = ("a",)

        def __init__(self, a):
            self.a = a & 0xFFFFFFFF

        def __call__(self) -> float:
            a = (self.a + 0x6D2B79F5) & 0xFFFFFFFF
            t = ((a ^ (a >> 15)) * (a | 1)) & 0xFFFFFFFF
            # JS: t = (t + Math.imul(t ^ t>>>7, 61|t)) ^ t —— 异或作用于"和"
            t = ((t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) ^ t) & 0xFFFFFFFF
            self.a = a
            return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0
    return _Rng(seed)


def shuffle(cards: List, rng) -> None:
    """Fisher-Yates，与 JS shuffle 逐调用对齐（j = floor(rng()*(i+1))）。"""
    for i in range(len(cards) - 1, 0, -1):
        j = int(rng() * (i + 1))
        cards[i], cards[j] = cards[j], cards[i]


# ---------------------------------------------------------------------------
# 牌型解析（interp 用 dict: type/n/key/main/pairRank/win）
# ---------------------------------------------------------------------------

BOMB_TYPES = ("bomb", "joker", "flush")


def is_bomb_t(t: str) -> bool:
    return t in BOMB_TYPES


def straight_win(ranks) -> int:
    s = set(ranks)
    for w in range(1, 11):
        if all(pos_to_rank(p) in s for p in range(w, w + 5)):
            return w
    return 0


def run_win(ranks, k: int) -> int:
    s = set(ranks)
    for w in range(1, 16 - k):
        if all(pos_to_rank(p) in s for p in range(w, w + k)):
            return w
    return 0


def parse_no_wild(cs: List[Card], lvl: int) -> Optional[Dict]:
    n = len(cs)
    if not n:
        return None
    if all(is_joker(c) for c in cs) and n >= 4:
        return {"type": "joker", "n": n, "key": n}
    by: Dict[int, int] = {}
    for c in cs:
        by[c.r] = by.get(c.r, 0) + 1
    ranks = list(by.keys())
    cnt = lambda r: by.get(r, 0)

    if n == 1:
        return {"type": "single", "n": 1, "key": ord_val(ranks[0], lvl), "main": ranks[0]}
    if n == 2 and len(ranks) == 1:
        return {"type": "pair", "n": 2, "key": ord_val(ranks[0], lvl), "main": ranks[0]}
    if n == 3 and len(ranks) == 1:
        return {"type": "triple", "n": 3, "key": ord_val(ranks[0], lvl), "main": ranks[0]}
    if n == 5 and len(ranks) == 1:
        return {"type": "bomb", "n": 5, "key": ord_val(ranks[0], lvl), "main": ranks[0]}
    if n == 5 and len(ranks) == 2:
        t3 = p2 = None
        for r in ranks:
            if cnt(r) == 3:
                t3 = r
            if cnt(r) == 2:
                p2 = r
        if t3 is not None and p2 is not None:
            if p2 >= 100:
                return None
            return {"type": "triple2", "n": 5, "key": ord_val(t3, lvl), "main": t3, "pairRank": p2}
        return None
    if n == 5 and len(ranks) == 5 and not any(r >= 100 for r in ranks):
        w = straight_win(ranks)
        if not w:
            return None
        if all(c.s == cs[0].s for c in cs):
            return {"type": "flush", "n": 5, "key": w + 4, "win": w}
        return {"type": "straight", "n": 5, "key": w + 4, "win": w}
    if n == 6 and len(ranks) == 1:
        return {"type": "bomb", "n": 6, "key": ord_val(ranks[0], lvl), "main": ranks[0]}
    if n == 6 and len(ranks) == 3 and all(cnt(r) == 2 for r in ranks):
        w = run_win(ranks, 3)
        return {"type": "pairs", "n": 6, "key": w + 2, "win": w} if w else None
    if n == 6 and len(ranks) == 2 and all(cnt(r) == 3 for r in ranks):
        w = run_win(ranks, 2)
        return {"type": "plates", "n": 6, "key": w + 1, "win": w} if w else None
    if n >= 4 and len(ranks) == 1:
        r0 = ranks[0]
        if r0 >= 100:
            return {"type": "joker", "n": n, "key": n}
        return {"type": "bomb", "n": n, "key": ord_val(r0, lvl), "main": r0}
    return None


def parse_sel(cs: List[Card], lvl: int) -> List[Dict]:
    """一组选牌的全部合法解释（癞子可多解），去重键 type|key|n。"""
    wilds = [c for c in cs if is_wild(c, lvl)]
    base = parse_no_wild(cs, lvl)
    out: Dict[str, Dict] = {}
    if base:
        out[f"{base['type']}|{base['key']}|{base['n']}"] = base
    nw = len(wilds)
    if not nw or nw > 3:  # 每组合癞子上限 3 张
        return list(out.values())
    others = [c for c in cs if not is_wild(c, lvl)]

    def put(p):
        out[f"{p['type']}|{p['key']}|{p['n']}"] = p

    # 非同花顺：癞子按点数替，非降枚举
    rs: List[int] = []

    def rec(i):
        if i == nw:
            all_cs = others + [
                Card(id=f"w:{r}_{j}", r=r, s=0) for j, r in enumerate(rs)
            ]
            p = parse_no_wild(all_cs, lvl)
            if p and p["type"] != "flush":
                put(p)
            return
        lo = rs[i - 1] if i > 0 else 2
        for r in range(lo, 15):
            rs.append(r)
            rec(i + 1)
            rs.pop()

    rec(0)
    # 同花顺：癞子按 (窗口, 花色) 定点补缺
    if len(cs) == 5:
        for w in range(1, 11):
            for s in range(4):
                slots = {f"{pos_to_rank(p)}:{s}" for p in range(w, w + 5)}
                seen = set()
                bad = False
                for c in others:
                    k = f"{c.r}:{c.s}"
                    if k not in slots or k in seen:
                        bad = True
                        break
                    seen.add(k)
                if not bad and len(seen) < 5 and 5 - len(seen) <= nw:
                    put({"type": "flush", "n": 5, "key": w + 4, "win": w})
    return list(out.values())


def bomb_cmp(a: Dict, b: Dict, tot_j: int) -> int:
    ta = a["type"] == "joker" and a["n"] == tot_j
    tb = b["type"] == "joker" and b["n"] == tot_j
    if ta and not tb:
        return 1
    if tb and not ta:
        return -1
    if a["n"] != b["n"]:
        return a["n"] - b["n"]
    cls = lambda t: 3 if t == "joker" else 2 if t == "flush" else 1
    ca, cb = cls(a["type"]), cls(b["type"])
    if ca != cb:
        return ca - cb
    return a["key"] - b["key"]


def can_beat(a: Dict, b: Dict, tot_j: int) -> bool:
    if is_bomb_t(b["type"]):
        if not is_bomb_t(a["type"]):
            return False
        return bomb_cmp(a, b, tot_j) > 0
    if is_bomb_t(a["type"]):
        return True
    return a["type"] == b["type"] and a["n"] == b["n"] and a["key"] > b["key"]


# ---------------------------------------------------------------------------
# 合法出牌枚举
# ---------------------------------------------------------------------------

def _win_ranks(w: int) -> List[int]:
    return [pos_to_rank(p) for p in range(w, w + 5)]


def gen_follows(hand: List[Card], req: Dict, lvl: int, tot_j: int) -> List[Tuple[List[Card], Dict]]:
    """跟牌枚举（req = 桌上待压的 interp）。返回 (cards, interp) 列表，排序与 JS 一致。"""
    res: Dict[str, Tuple[List[Card], Dict]] = {}
    wild_cards = [c for c in hand if is_wild(c, lvl)]
    nw_cards = [c for c in hand if not is_wild(c, lvl)]
    by_r: Dict[int, List[Card]] = {}
    for c in nw_cards:
        by_r.setdefault(c.r, []).append(c)
    wilds = min(len(wild_cards), 3)  # 癞子参与组合上限 3

    def take_w(k):
        return wild_cards[:k]

    def put(mv, interp):
        if mv is None or any(c is None for c in mv):
            return
        kk = f"{interp['type']}|{interp['key']}|{interp['n']}" + (
            f"|{interp['pairRank']}" if "pairRank" in interp else "")
        if kk not in res:
            res[kk] = (mv, interp)

    def count_r(r):
        return len(by_r.get(r, []))

    def pick_r(r, k):
        return by_r.get(r, [])[:k]

    if req["type"] == "single":
        for r in list(range(2, 15)) + [100, 101]:
            k = ord_val(r, lvl)
            if k <= req["key"]:
                continue
            if count_r(r) >= 1:
                put(pick_r(r, 1), {"type": "single", "n": 1, "key": k, "main": r})
            elif r <= 14 and wilds >= 1:
                put(take_w(1), {"type": "single", "n": 1, "key": k, "main": r})

    if req["type"] in ("pair", "triple"):
        k = 2 if req["type"] == "pair" else 3
        for r in list(range(2, 15)) + [100, 101]:
            key = ord_val(r, lvl)
            if key <= req["key"]:
                continue
            real = count_r(r)
            w = wilds if r <= 14 else 0  # 逢人配不能替王
            if real + w >= k:
                mv = pick_r(r, min(real, k)) + (take_w(k - real) if real < k else [])
                put(mv, {"type": req["type"], "n": k, "key": key, "main": r})

    if is_bomb_t(req["type"]):  # 跟炸弹类：枚举能压的普通炸
        for r in range(2, 15):
            real0 = count_r(r)
            k = 4
            while k <= 27:
                if real0 + wilds < k:
                    break
                cand = {"type": "bomb", "n": k, "key": ord_val(r, lvl)}
                if bomb_cmp(cand, req, tot_j) > 0:
                    mv = pick_r(r, min(real0, k)) + (take_w(k - real0) if real0 < k else [])
                    put(mv, cand)
                k += 1

    if req["type"] == "triple2":
        for rt in list(range(2, 15)) + [100, 101]:
            key = ord_val(rt, lvl)
            if key <= req["key"]:
                continue
            realt = count_r(rt)
            wt = wilds if rt <= 14 else 0
            if realt + wt < 3:
                continue
            use_w3 = max(0, 3 - realt) if rt <= 14 else 0
            left_w = wilds - use_w3
            for rp in range(2, 15):
                if rp == rt:
                    continue
                realp = count_r(rp)
                if realp + left_w < 2:
                    continue
                use_wp = max(0, 2 - realp)
                mv = (pick_r(rt, min(realt, 3)) + take_w(use_w3)
                      + pick_r(rp, min(realp, 2)) + wild_cards[use_w3:use_w3 + use_wp])
                put(mv, {"type": "triple2", "n": 5, "key": key, "main": rt, "pairRank": rp})

    if req["type"] == "straight":
        for w in range(1, 11):
            key = w + 4
            if key <= req["key"]:
                continue
            rs = _win_ranks(w)
            miss = sum(1 for r in rs if count_r(r) == 0)
            if miss <= wilds:
                mv = [pick_r(r, 1)[0] for r in rs if count_r(r) > 0] + take_w(miss)
                put(mv, {"type": "straight", "n": 5, "key": key, "win": w})

    # 同花顺始终全枚举（压非炸无条件成立；压炸类按 bombCmp）
    for w in range(1, 11):
        rs = _win_ranks(w)
        for s in range(4):
            have = [next((c for c in nw_cards if c.r == r and c.s == s), None) for r in rs]
            miss = sum(1 for c in have if c is None)
            if miss > wilds:
                continue
            interp = {"type": "flush", "n": 5, "key": w + 4, "win": w}
            if req["type"] == "flush":
                good = interp["key"] > req["key"]
            elif is_bomb_t(req["type"]):
                good = bomb_cmp(interp, req, tot_j) > 0
            else:
                good = True
            if good:
                put([c for c in have if c is not None] + take_w(miss), interp)

    if req["type"] == "pairs":
        for w in range(1, 13):
            key = w + 2
            if key <= req["key"]:
                continue
            rs = [pos_to_rank(w + i) for i in range(3)]
            miss = sum(max(0, 2 - count_r(r)) for r in rs)
            if miss <= wilds:
                mv = []
                wi = 0
                for r in rs:
                    real = min(count_r(r), 2)
                    mv += pick_r(r, real)
                    need = 2 - real
                    if need > 0:
                        mv += wild_cards[wi:wi + need]
                        wi += need
                put(mv, {"type": "pairs", "n": 6, "key": key, "win": w})

    if req["type"] == "plates":
        for w in range(1, 14):
            key = w + 1
            if key <= req["key"]:
                continue
            rs = [pos_to_rank(w + i) for i in range(2)]
            miss = sum(max(0, 3 - count_r(r)) for r in rs)
            if miss <= wilds:
                mv = []
                wi = 0
                for r in rs:
                    real = min(count_r(r), 3)
                    mv += pick_r(r, real)
                    need = 3 - real
                    if need > 0:
                        mv += wild_cards[wi:wi + need]
                        wi += need
                put(mv, {"type": "plates", "n": 6, "key": key, "win": w})

    if not is_bomb_t(req["type"]):  # 非炸要求 → 可出任意普通炸
        for r in range(2, 15):
            real = count_r(r)
            k = 4
            while k <= 27:
                if real + wilds < k:
                    break
                mv = pick_r(r, min(real, k)) + (take_w(k - real) if real < k else [])
                put(mv, {"type": "bomb", "n": k, "key": ord_val(r, lvl), "main": r})
                k += 1

    jok = [c for c in hand if is_joker(c)]
    for k in range(4, len(jok) + 1):
        interp = {"type": "joker", "n": k, "key": k}
        good = bomb_cmp(interp, req, tot_j) > 0 if is_bomb_t(req["type"]) else True
        if good:
            put(jok[:k], interp)

    arr = list(res.values())
    arr.sort(key=lambda m: (1 if is_bomb_t(m[1]["type"]) else 0, m[1]["key"]))
    return arr


def gen_leads(hand: List[Card], lvl: int) -> List[Tuple[List[Card], Dict]]:
    """领出枚举。逢人配可补对子、三张、三带二、炸弹、顺子、同花顺、连对、钢板。
    王可组单张、同点对子/三张；四张及以上王按张数组王炸。"""
    out: List[Tuple[List[Card], Dict]] = []
    nw = [c for c in hand if not is_wild(c, lvl)]
    wild_cards = [c for c in hand if is_wild(c, lvl)]
    by_r: Dict[int, List[Card]] = {}
    for c in nw:
        by_r.setdefault(c.r, []).append(c)
    cnt = lambda r: len(by_r.get(r, []))
    wilds = min(len(wild_cards), 3)  # 与 parseSel / genFollows 的逢人配上限一致

    def pick(r: int, k: int) -> List[Card]:
        return by_r.get(r, [])[:k]

    def with_wild(cards: List[Card], need: int) -> List[Card]:
        return cards + (wild_cards[:need] if need > 0 else [])

    for r in list(range(2, 15)) + [100, 101]:
        if cnt(r) + (len(wild_cards) if r <= 14 else 0) >= 1:
            cards = [by_r[r][0]] if by_r.get(r) else [wild_cards[0]]
            out.append((cards, {"type": "single", "n": 1, "key": ord_val(r, lvl), "main": r}))
    for r in list(range(2, 15)) + [100, 101]:
        real = cnt(r)
        w = wilds if r <= 14 else 0  # 逢人配不能替王
        if real + w >= 2:
            out.append((with_wild(pick(r, min(real, 2)), max(0, 2 - real) if r <= 14 else 0),
                        {"type": "pair", "n": 2, "key": ord_val(r, lvl), "main": r}))
    for r in list(range(2, 15)) + [100, 101]:
        realt = cnt(r)
        wt = wilds if r <= 14 else 0
        if realt + wt < 3:
            continue
        use_w3 = max(0, 3 - realt) if r <= 14 else 0
        cs3 = with_wild(pick(r, min(realt, 3)), use_w3)
        best = None
        best_pair: List[Card] = []
        left_w = wilds - use_w3
        for rp in range(2, 15):
            if rp == r:
                continue
            realp = cnt(rp)
            if realp + left_w < 2:
                continue
            if best is None or ord_val(rp, lvl) < ord_val(best, lvl):
                best = rp
                best_pair = pick(rp, min(realp, 2)) + wild_cards[use_w3:use_w3 + max(0, 2 - realp)]
        out.append((cs3, {"type": "triple", "n": 3, "key": ord_val(r, lvl), "main": r}))
        if best is not None:
            out.append((cs3 + best_pair,
                        {"type": "triple2", "n": 5, "key": ord_val(r, lvl), "main": r, "pairRank": best}))
    for k in range(4, 28):
        for r in range(2, 15):
            real = cnt(r)
            if real + wilds >= k:
                out.append((with_wild(pick(r, min(real, k)), max(0, k - real)),
                            {"type": "bomb", "n": k, "key": ord_val(r, lvl), "main": r}))
    for w in range(1, 11):
        rs = _win_ranks(w)
        miss = sum(1 for r in rs if cnt(r) == 0)
        if miss <= wilds:
            mv = [pick(r, 1)[0] for r in rs if cnt(r) > 0] + wild_cards[:miss]
            out.append((mv, {"type": "straight", "n": 5, "key": w + 4, "win": w}))
        for s in range(4):
            have = [next((c for c in nw if c.r == r and c.s == s), None) for r in rs]
            miss_f = sum(1 for c in have if c is None)
            if miss_f <= wilds:
                out.append(([c for c in have if c is not None] + wild_cards[:miss_f],
                            {"type": "flush", "n": 5, "key": w + 4, "win": w}))
    for w in range(1, 13):
        rs = [pos_to_rank(w + i) for i in range(3)]
        miss = sum(max(0, 2 - cnt(r)) for r in rs)
        if miss <= wilds:
            mv: List[Card] = []
            wi = 0
            for r in rs:
                real = min(cnt(r), 2)
                mv += pick(r, real)
                need = 2 - real
                if need > 0:
                    mv += wild_cards[wi:wi + need]
                    wi += need
            out.append((mv, {"type": "pairs", "n": 6, "key": w + 2, "win": w}))
    for w in range(1, 14):
        rs = [pos_to_rank(w + i) for i in range(2)]
        miss = sum(max(0, 3 - cnt(r)) for r in rs)
        if miss <= wilds:
            mv = []
            wi = 0
            for r in rs:
                real = min(cnt(r), 3)
                mv += pick(r, real)
                need = 3 - real
                if need > 0:
                    mv += wild_cards[wi:wi + need]
                    wi += need
            out.append((mv, {"type": "plates", "n": 6, "key": w + 1, "win": w}))
    jok = [c for c in hand if is_joker(c)]
    for k in range(4, len(jok) + 1):
        out.append((jok[:k], {"type": "joker", "n": k, "key": k}))
    return out


def interp_pref(a: Dict, b: Dict, tot_j: int = 99) -> int:
    """同一组牌多种解释的偏好：炸弹类强者在前，普通类 key 大者在前。返回 -1/1。"""
    ab, bb = is_bomb_t(a["type"]), is_bomb_t(b["type"])
    if ab != bb:
        return -1 if ab else 1
    if ab:
        return -bomb_cmp(a, b, tot_j)
    return b["key"] - a["key"]

# -*- coding: utf-8 -*-
"""掼蛋对局引擎（Python 移植版）。

对齐 vendor/guandan-engine.js 的对局核心：newGame/startMatch/startHand/
validatePlay/applyMove/applyPass/settleHand 及进贡还贡全套。
1v1（FFA）与偶数隔位组队均支持；训练默认用 1v1。

同步铁律：本文件的一切行为以 JS 引擎为准，改任何一边都必须跑
`node tools/dump_cases.js | python tests/test_engine_diff.py` 全绿。
"""

from typing import List, Optional, Dict

from .rules import (Card, is_joker, is_wild, ord_val, card_ord, mulberry32,
                    shuffle, parse_sel, bomb_cmp, can_beat, interp_pref,
                    gen_follows, gen_leads, is_bomb_t)

AI_UID = "__AI__"


def mk_deck(d: int) -> List[Card]:
    """一副 54 张，id 与 JS 完全一致（字符串）。"""
    cs = []
    for s in range(4):
        for r in range(2, 15):
            cs.append(Card(str(d * 54 + len(cs)), r, s))
    cs.append(Card(str(d * 54 + 52), 100, -1))
    cs.append(Card(str(d * 54 + 53), 101, -1))
    return cs


def build_pool(n_players: int, lvls, rng) -> List[Card]:
    """N 人牌池。1v1（N=2）：两副牌随机弃 54 留 54；王与当级红桃永不去除。"""
    lvls = list(lvls)
    is_w = lambda c: c.s == 1 and c.r in lvls
    pool: List[Card] = []
    if n_players == 2:
        pool = mk_deck(0) + mk_deck(1)
        elig = [c for c in pool if not is_joker(c) and not is_w(c)]
        shuffle(elig, rng)
        drop = {c.id for c in elig[:54]}
        pool = [c for c in pool if c.id not in drop]
    elif n_players % 2 == 0:
        for d in range(n_players // 2):
            pool += mk_deck(d)
    else:
        q = (n_players - 1) // 2
        for d in range(q):
            pool += mk_deck(d)
        deck_q = mk_deck(q)
        extra = [c for c in deck_q if is_joker(c) or is_w(c)]
        rest = [c for c in deck_q if not is_joker(c) and not is_w(c)]
        shuffle(rest, rng)
        extra += rest[:27 - len(extra)]
        pool += extra
    shuffle(pool, rng)
    return pool


def count_jokers(pool) -> int:
    return sum(1 for c in pool if is_joker(c))


class Game:
    """对局状态。字段与 JS 的 G 一一对应。"""

    def __init__(self):
        self.phase = "wait"
        self.seats: List[str] = []
        self.nicks: Dict[str, str] = {}
        self.ai: Dict[str, bool] = {}
        self.level = [2, 2]
        self.hand_num = 0
        self.last_winner = None
        self.hands: List[List[Card]] = []
        self.total_jokers = 0
        self.turn = -1
        self.cur = None            # {"interp":…, "cards":[…], "seat":int} | None
        self.done: List[int] = []
        self.passed_by: List[int] = []
        self.last_play: List = []
        self.last_pass: List[bool] = []
        self.trib = None
        self.trib_leader = -1
        self.pending_returns = None
        self.match_winner = None
        self.forfeit = None
        self.reveal = False
        self.teams = "ffa"
        self.first_seat = -1
        self._rng = None

    # ---- 基础 ----
    def team_of(self, s: int) -> int:
        return s % 2 if self.teams == "alt" else s

    def hand_lvl(self) -> int:
        t = self.last_winner
        if t is None:
            return 2
        return self.level[self.team_of(t)] or 2

    def active_seats(self) -> List[int]:
        # JS 的 G.hands[s] 对越界返回 undefined（首副重发前 hands=[]），此处同语义
        return [s for s in range(len(self.seats))
                if s < len(self.hands) and self.hands[s] and len(self.hands[s]) > 0]

    def next_active(self, frm: int) -> int:
        n = len(self.seats)
        for k in range(1, n + 1):
            cand = (frm + k) % n
            if cand < len(self.hands) and self.hands[cand] and len(self.hands[cand]):
                return cand
        return -1

    def remaining_order(self) -> List[int]:
        lv = self.hand_lvl()
        n = len(self.seats)
        anchor = self.first_seat if self.first_seat >= 0 else 0

        def desc_sig(h):
            return [card_ord(c, lv) for c in sorted(h, key=lambda c: -card_ord(c, lv))]

        act = self.active_seats()
        act.sort(key=lambda s: (
            len(self.hands[s]),
            tuple(-x for x in desc_sig(self.hands[s])),
            (s - anchor + n) % n))
        return act

    def full_rank(self) -> List[int]:
        return self.done + self.remaining_order()

    def trib_plan(self, ranks_in=None) -> List[Dict]:
        ranks = ranks_in if ranks_in is not None else self.full_rank()
        n0 = len(ranks)
        head = ranks[0]
        head_team = self.team_of(head)
        pairs = []
        if self.teams == "alt":
            for i in range(n0 // 2):
                better, worse = ranks[i], ranks[n0 - 1 - i]
                if self.team_of(worse) != head_team and self.team_of(better) == head_team:
                    pairs.append({"from": worse, "to": better, "rank": i})
        elif n0 >= 2:
            pairs.append({"from": ranks[n0 - 1], "to": head, "rank": 0})
        return pairs

    # ---- 对局流程 ----
    def start_match(self, seat_uids, nicks, seed: int):
        rng = mulberry32(seed & 0xFFFFFFFF)
        prev_ai = self.ai or {}
        self.seats = list(seat_uids[:16])
        self.nicks = dict(nicks)
        self.ai = {u: True for u in self.seats if prev_ai.get(u)}
        if len(self.seats) == 1:
            self.seats.append(AI_UID)
            self.nicks[AI_UID] = "AI·东"
            self.ai[AI_UID] = True
        self.teams = "alt" if (len(self.seats) % 2 == 0 and len(self.seats) > 2) else "ffa"
        n_track = 2 if self.teams == "alt" else len(self.seats)
        self.level = [2] * n_track
        self.hand_num = 0
        self.last_winner = None
        self.match_winner = None
        self.forfeit = None
        self.reveal = False
        self.phase = "playing"
        self._rng = rng
        self.start_hand()

    def start_hand(self):
        self.hand_num += 1
        self.phase = "playing"
        n = len(self.seats)
        ranks = self.full_rank()  # 须在重置前算（上一副终局态）
        pool = build_pool(n, [self.hand_lvl()], self._rng)
        self.total_jokers = count_jokers(pool)
        self.hands = [pool[s * 27:s * 27 + 27] for s in range(n)]
        self.cur = None
        self.done = []
        self.passed_by = []
        self.last_play = [None] * n
        self.last_pass = [False] * n
        self.trib = None
        self.pending_returns = None
        self.reveal = False

        if self.hand_num == 1:
            self.turn = int(self._rng() * n)
        else:
            head = ranks[0]
            pairs = self.trib_plan(ranks)
            need_bj = 2 if self.total_jokers / 2 <= 2 else self.total_jokers / 2
            from_seats = [p["from"] for p in pairs]
            bj = sum(1 for s in from_seats for c in self.hands[s] if c.r == 101)
            if bj >= need_bj:
                self.trib = {"resist": True}
                self.turn = head
            elif pairs:
                raws = []
                lv = self.hand_lvl()
                for p in pairs:
                    elig = [c for c in self.hands[p["from"]] if not is_wild(c, lv)]
                    tc = elig[0]
                    for c in elig:
                        if card_ord(c, lv) > card_ord(tc, lv):
                            tc = c
                    raws.append({"from": p["from"], "card": tc, "rank": p["rank"]})
                raws.sort(key=lambda x: -card_ord(x["card"], lv))
                tos = sorted(pairs, key=lambda p: p["rank"])
                tos = [p["to"] for p in tos]
                items = []
                for i, rw in enumerate(raws):
                    to = tos[i] if i < len(tos) else head
                    self.hands[rw["from"]] = [c for c in self.hands[rw["from"]] if c.id != rw["card"].id]
                    self.hands[to].append(rw["card"])
                    items.append({"from": rw["from"], "to": to, "card": rw["card"], "ret": None})
                self.trib = {"resist": False, "items": items}
                self.pending_returns = [
                    {"idx": i, "seat": it["to"]}
                    for i, it in enumerate(items) if not self.ai.get(self.seats[it["to"]])
                ]
                for i in range(len(items)):
                    if self.ai.get(self.seats[items[i]["to"]]):
                        self.auto_return(items, i)
                self.turn = -1  # 等待还贡
                self.trib_leader = items[0]["from"]
                if not self.pending_returns:
                    self.turn = self.trib_leader
            else:
                self.trib = {"resist": False, "items": []}
                self.turn = head

        if self.turn >= 0:
            self.enter_play()
        self.sort_hands()

    def auto_return(self, items, i):
        it = items[i]
        w = self.hands[it["to"]]
        lv = self.hand_lvl()
        rets = [c for c in w if c.r <= 10]
        if rets:
            rc = rets[0]
            for c in rets:
                if card_ord(c, lv) < card_ord(rc, lv):
                    rc = c
        else:
            rc = w[0]
            for c in w:
                if card_ord(c, lv) < card_ord(rc, lv):
                    rc = c
        self.hands[it["to"]] = [c for c in self.hands[it["to"]] if c.id != rc.id]
        self.hands[it["from"]].append(rc)
        it["ret"] = rc

    def smallest_return(self, w: List[Card]) -> Card:
        lv = self.hand_lvl()
        rets = [c for c in w if c.r <= 10]
        pool2 = rets if rets else w
        rc = pool2[0]
        for c in pool2:
            if card_ord(c, lv) < card_ord(rc, lv):
                rc = c
        return rc

    def apply_return_card(self, seat: int, card_id: str) -> bool:
        if self.pending_returns is None:
            return False
        pr = next((p for p in self.pending_returns if p["seat"] == seat), None)
        if not pr:
            return False
        it = self.trib["items"][pr["idx"]]
        w = self.hands[seat]
        give = next((c for c in w if c.id == card_id and c.r <= 10), None) or self.smallest_return(w)
        if not give:
            return False
        self.hands[seat] = [c for c in self.hands[seat] if c.id != give.id]
        self.hands[it["from"]].append(give)
        it["ret"] = give
        self.pending_returns = [p for p in self.pending_returns if p is not pr]
        if not self.pending_returns:
            self.turn = self.trib_leader
            self.enter_play()
        self.sort_hands()
        return True

    # ---- 训练用：贡/还候选枚举与延迟进贡（预训练方案新增，不改既有 start_hand 行为）----

    def legal_tribute(self, seat: int) -> List[Card]:
        """进贡候选：非癞子手牌中 card_ord 并列最大的所有牌。
        通常 1 张（点数唯一最大）；打 2 持 ♠2/♦2 这类同点异色时多张 —— 颜色由模型选。
        红桃级牌是癞子，天然不在候选里（房规「当级红心可避贡」）。"""
        lv = self.hand_lvl()
        elig = [c for c in self.hands[seat] if not is_wild(c, lv)]
        if not elig:
            return []
        m = max(card_ord(c, lv) for c in elig)
        return [c for c in elig if card_ord(c, lv) == m]

    def apply_tribute_card(self, seat: int, card_id: str) -> bool:
        """延迟进贡路径：把指定贡牌从 giver 移到 receiver，登记还贡等待（模型决策，
        不走 auto_return）。要求 self.trib 已由训练器设成单贡 item（card=None）。"""
        if not (self.trib and not self.trib.get("resist") and self.trib.get("items")):
            return False
        it = self.trib["items"][0]          # 1v1 单贡
        c = next((x for x in self.hands[seat] if x.id == card_id), None)
        if c is None:
            return False
        self.hands[seat] = [x for x in self.hands[seat] if x.id != card_id]
        it["card"] = c
        self.hands[it["to"]].append(c)
        self.pending_returns = [{"idx": 0, "seat": it["to"]}]
        self.sort_hands()
        return True

    def legal_return(self, seat: int) -> List[Card]:
        """还贡候选：≤10 的牌（房规；无 ≤10 牌时退化为整手，与 auto_return 同兜底）。"""
        rets = [c for c in self.hands[seat] if c.r <= 10]
        return rets if rets else list(self.hands[seat])

    def enter_play(self):
        self.phase = "playing"
        self.first_seat = self.turn
        self.last_play = [None] * len(self.seats)
        self.last_pass = [False] * len(self.seats)
        self.passed_by = []

    def sort_hands(self):
        lv = self.hand_lvl()
        for h in self.hands:
            h.sort(key=lambda c: (card_ord(c, lv), c.r))

    # ---- 出牌 / 过牌 ----
    def legal_moves(self, seat: int) -> List[Dict]:
        """该座位当前全部合法着法：[{cards, interp}]，与 JS genFollows/genLeads 同序。"""
        hand = self.hands[seat]
        lv = self.hand_lvl()
        if self.cur is not None and self.cur["seat"] != seat:
            return [{"cards": cs, "interp": it}
                    for cs, it in gen_follows(hand, self.cur["interp"], lv, self.total_jokers)]
        return [{"cards": cs, "interp": it} for cs, it in gen_leads(hand, lv)]

    def validate_play(self, seat: int, cards: List[Card]):
        if self.phase != "playing" or self.turn != seat:
            return {"err": "未轮到你"}
        ids = {c.id for c in self.hands[seat]}
        if not all(c.id in ids for c in cards):
            return {"err": "手牌不存在"}
        interps = parse_sel(cards, self.hand_lvl())
        if not interps:
            return {"err": "不是合法牌型"}
        if self.cur is not None and self.cur["seat"] != seat:
            ok = [p for p in interps if can_beat(p, self.cur["interp"], self.total_jokers)]
            if not ok:
                return {"err": "管不上"}
            import functools
            ok.sort(key=functools.cmp_to_key(lambda x, y: interp_pref(x, y, self.total_jokers)))
            return {"interp": ok[0]}
        if self.cur is not None and self.cur["seat"] == seat:
            return {"err": "你已出过"}
        import functools
        interps.sort(key=functools.cmp_to_key(lambda x, y: interp_pref(x, y, self.total_jokers)))
        return {"interp": interps[0]}

    def apply_move(self, seat: int, cards: List[Card], interp: Dict) -> Dict:
        ids = {c.id for c in cards}
        self.hands[seat] = [c for c in self.hands[seat] if c.id not in ids]
        self.cur = {"interp": interp, "cards": list(cards), "seat": seat}
        self.last_play[seat] = {"cards": list(cards), "interp": interp}
        self.last_pass[seat] = False
        self.passed_by = []
        if not len(self.hands[seat]):
            self.done.append(seat)
            if len(self.done) >= len(self.seats) - 1:
                return {"handEnd": True}
            act = self.active_seats()
            if (self.teams == "alt" and len(act) > 1
                    and all(self.team_of(s) == self.team_of(act[0]) for s in act)):
                return {"handEnd": True}
            self.turn = self.next_active(seat)
            if self.turn == -1:
                return {"handEnd": True}
            return {}
        self.turn = self.next_active(seat)
        if self.turn == -1 or self.turn == seat:
            return {"handEnd": True}
        return {}

    def apply_pass(self, seat: int) -> Dict:
        if (self.phase != "playing" or self.turn != seat or self.cur is None
                or self.cur["seat"] == seat):
            return {"err": "不能过"}
        self.last_pass[seat] = True
        self.last_play[seat] = None
        self.passed_by.append(seat)
        active = self.active_seats()
        contenders = [s for s in active if s != self.cur["seat"]]
        if not contenders or all(s in self.passed_by for s in contenders):
            owner = self.cur["seat"]
            self.cur = None
            self.passed_by = []
            self.last_play = [None] * len(self.seats)
            self.last_pass = [False] * len(self.seats)
            if not len(self.hands[owner]):
                if self.teams == "alt":
                    mate = -1
                    for k in range(1, len(self.seats)):
                        cand = (owner + k) % len(self.seats)
                        if self.hands[cand] and len(self.hands[cand]) \
                                and self.team_of(cand) == self.team_of(owner):
                            mate = cand
                            break
                    self.turn = mate if mate >= 0 else self.next_active(owner)
                else:
                    self.turn = self.next_active(owner)
            else:
                self.turn = owner
        else:
            self.turn = self.next_active(seat)
        return {}

    def settle_hand(self) -> Dict:
        n = len(self.seats)
        head = self.done[0]
        winner_team = self.team_of(head)
        led_by_other = (self.last_winner is None
                        or self.team_of(self.last_winner) != winner_team)
        if self.teams == "alt":
            mates = [s for s in self.done if self.team_of(s) == winner_team]
            r = self.done.index(mates[1]) + 1 if len(mates) > 1 else n
            up = 3 if r == 2 else 2 if r == 3 else 1 if r == 4 else 0
            if led_by_other:
                up = max(0, up - 1)
        else:
            up = 1 if led_by_other else 2
        match_end = False
        if self.level[winner_team] == 14:
            match_end = (not led_by_other) and up >= 2
        self.last_winner = head
        if match_end:
            self.phase = "matchover"
            self.match_winner = self.seats[head]
            self.reveal = True
        else:
            if self.level[winner_team] == 2 and led_by_other:
                up = 0
            self.level[winner_team] = min(14, max(2, self.level[winner_team] + up))
            self.phase = "handover_hand"
        return {"up": up, "matchEnd": match_end, "head": head}

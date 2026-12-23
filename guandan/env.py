# -*- coding: utf-8 -*-
"""1v1 训练环境：单副对局生成（可插拔策略），产出 DMC 样本。

用法：
    g = new_table(seed, level)
    winner, samples = play_hand(g, policy_a, policy_b, eps=0.05, rng=np.random.default_rng(0))
    # samples: [(seat, feat_chosen[FEAT_DIM], z±1), ...]

约定：跟随时的「过牌」作为第 0 个动作（特征全零），其余动作接在后面。
demo 阶段事件流记录实际出牌点数（癞子按牌面）；正式 tokenizer 版再按 interp 声称点数细化。
"""

import random
from typing import Callable, List, Tuple

import numpy as np

from .engine import Game
from .encode import encode_state, FEAT_DIM
from .rules import is_wild, is_joker


def new_table(seed: int, level: int) -> Game:
    """与 bench.js newTable 同构：钉级数的单副 1v1。"""
    g = Game()
    g.ai = {"A": True, "B": True}
    g.start_match(["A", "B"], {"A": "AI0", "B": "AI1"}, seed & 0xFFFFFFFF)
    g.level[0] = g.level[1] = level
    g.last_winner = 0
    g.hand_num = 0
    g.start_hand()
    g._events = []
    g._jokers_out = 0
    return g


def _legal_with_pass(g: Game, seat: int):
    """返回 (动作列表, 是否可过)。跟随时可过（动作 0 = 过，特征全零）。

    引擎的 genLeads/genFollows 不枚举王对（对子分支只到 14），但
    validatePlay/parseSel 认两张同点王为合法对子（key 900/1000，压一切普通对）。
    动作空间按真实规则补齐（与 v4 注释里的「引擎能力对照」一致）。"""
    legal = g.legal_moves(seat)
    hand = g.hands[seat]
    following = g.cur is not None and g.cur["seat"] != seat
    req = g.cur["interp"] if following else None
    from .rules import is_joker
    for jr, key in ((100, 900), (101, 1000)):
        same = [c for c in hand if c.r == jr]
        if len(same) >= 2:
            ok = (not following) or (req["type"] == "pair" and req["key"] < key)
            if ok:
                legal.append({"cards": same[:2],
                              "interp": {"type": "pair", "n": 2, "key": key, "main": jr}})
    if following:
        return legal, True
    return legal, False


def _resolve(pol, g, seat, legal, can_pass, feats, eps, rng):
    """统一策略接口：fn(g, seat, legal, can_pass, feats) -> idx。
    idx=0 且 can_pass 表示过牌；否则为 legal 下标（can_pass 时 +1）。"""
    idx = pol(g, seat, legal, can_pass, feats)
    if eps > 0 and rng is not None and rng.random() < eps:
        n = len(legal) + (1 if can_pass else 0)
        idx = int(rng.integers(0, n))
    n = len(legal) + (1 if can_pass else 0)
    return max(0, min(idx, n - 1))


def ids_index(legal, can_pass, ids):
    """按 card-id 集合在动作表中定位（AI 移植版返回 mv['cards'] 用）。"""
    want = sorted(ids)
    off = 1 if can_pass else 0
    for i, mv in enumerate(legal):
        if sorted(c.id for c in mv["cards"]) == want:
            return i + off
    return None  # 找不到由调用方兜底（直接 validate_play 施加）


def v1_policy(g, seat, legal, can_pass, feats):
    """v1 对手（引擎 aiDecide 的 Python 移植版）的策略包装。
    返回动作下标；若选了动作表外的合法牌（王对等），返回 ("raw", cards)。"""
    from .ais import ai_decide_v1
    mv = ai_decide_v1(g, seat)
    if mv is None:
        return 0
    idx = ids_index(legal, can_pass, [c.id for c in mv["cards"]])
    return idx if idx is not None else ("raw", mv["cards"])


def play_hand(g: Game, policy: Callable, opponent: Callable = None,
              eps: float = 0.0, rng=None, collect: bool = True
              ) -> Tuple[int, List[Tuple[int, np.ndarray, float]]]:
    """打完一副。策略签名 fn(g, seat, legal, can_pass, feats) -> idx。"""
    if opponent is None:
        opponent = policy
    samples = []
    guard = 0
    while g.phase == "playing":
        if g.pending_returns:  # 双 AI 时 start_hand 已自动还贡，兜底
            for pr in list(g.pending_returns):
                g.apply_return_card(pr["seat"], None)
            continue
        seat = g.turn
        if seat < 0 or (guard := guard + 1) > 3000:
            raise RuntimeError("死循环或等待态")
        legal, can_pass = _legal_with_pass(g, seat)
        lvl = g.hand_lvl()
        wild_used = [sum(1 for c in mv["cards"] if is_wild(c, lvl)) for mv in legal]
        toks, feats = encode_state(g, seat, legal, wild_used=wild_used)
        if can_pass:
            feats = np.vstack([np.zeros((1, FEAT_DIM), dtype=np.float32), feats])
        pol = policy if seat == 0 else opponent
        ret = pol(g, seat, legal, can_pass, feats)
        if eps > 0 and rng is not None and rng.random() < eps and not isinstance(ret, tuple):
            n = len(legal) + (1 if can_pass else 0)
            ret = int(rng.integers(0, n))
        raw_cards = None
        if isinstance(ret, tuple):          # ("raw", cards)：动作表外的合法牌
            raw_cards = ret[1]
            idx = 0
        else:
            idx = max(0, min(int(ret), len(legal) + (1 if can_pass else 0) - 1))

        if raw_cards is None and collect and seat == 0:
            samples.append((seat, feats[idx].copy(), 0.0))
        if raw_cards is None and collect and seat == 1:
            samples.append((seat, feats[idx].copy(), 0.0))

        if raw_cards is not None:
            cards = raw_cards
        elif can_pass and idx == 0:
            g.apply_pass(seat)
            g._events.append({"kind": "pass", "seat": seat})
            continue
        else:
            mv = legal[idx - 1] if can_pass else legal[idx]
            cards = mv["cards"]
        v = g.validate_play(seat, cards)
        if "err" in v:
            raise RuntimeError(f"非法出牌(编码器/策略错位): {v['err']}")
        g._jokers_out = getattr(g, "_jokers_out", 0) + sum(1 for c in cards if is_joker(c))
        r = g.apply_move(seat, cards, v["interp"])
        g._events.append({
            "kind": "play", "seat": seat, "interp": v["interp"],
            "ranks": sorted({c.r for c in cards}),
            "cards": list(cards),
        })
        if r.get("handEnd"):
            g.settle_hand()
    winner = g.done[0] if g.done else -1
    z = 1.0 if winner == 0 else -1.0
    samples = [(s, f, z if s == 0 else -z) for s, f, _ in samples]
    return winner, samples


def random_policy(seat: int, feats: np.ndarray) -> int:
    return int(np.random.randint(0, len(feats)))


def greedy_policy_factory(q_fn):
    """q_fn(feats[N,F]) -> [N] 标量。"""
    def policy(seat, feats):
        return int(np.argmax(q_fn(feats)))
    return policy


def make_cases(n: int, seed: int):
    """与 bench.js makeCases 同源的种子公式（级别独立 mulberry）。"""
    from .rules import mulberry32
    levels = list(range(2, 14))
    rng = mulberry32(seed & 0xFFFFFFFF)
    out = []
    for i in range(n):
        level = levels[int(rng() * len(levels)) % len(levels)]
        case_seed = ((seed & 0xFFFFFFFF) * 1000003 + i * 7919) & 0xFFFFFFFF
        out.append((case_seed, level))
    return out


def hist_of(g):
    """本副出牌历史（v2 记牌用）：[{seat, cards}]。"""
    return [{"seat": ev["seat"], "cards": ev["cards"]}
            for ev in getattr(g, "_events", []) if ev["kind"] == "play"]


def v2_policy(g, seat, legal, can_pass, feats):
    from .ais import ai_decide_v2
    mv = ai_decide_v2(g, seat, {"hist": hist_of(g)})
    if mv is None:
        return 0
    idx = ids_index(legal, can_pass, [c.id for c in mv["cards"]])
    return idx if idx is not None else ("raw", mv["cards"])


def _ai_policy(ai_fn):
    def p(g, seat, legal, can_pass, feats):
        mv = ai_fn(g, seat, {"hist": hist_of(g)})
        if mv is None:
            return 0
        idx = ids_index(legal, can_pass, [c.id for c in mv["cards"]])
        return idx if idx is not None else ("raw", mv["cards"])
    return p


def v4_policy(g, seat, legal, can_pass, feats):
    from .ais import ai_decide_v4
    mv = ai_decide_v4(g, seat, {"hist": hist_of(g)})
    if mv is None:
        return 0
    idx = ids_index(legal, can_pass, [c.id for c in mv["cards"]])
    return idx if idx is not None else ("raw", mv["cards"])


def v5_policy(g, seat, legal, can_pass, feats):
    from .ais import ai_decide_v5
    mv = ai_decide_v5(g, seat, {"hist": hist_of(g)})
    if mv is None:
        return 0
    idx = ids_index(legal, can_pass, [c.id for c in mv["cards"]])
    return idx if idx is not None else ("raw", mv["cards"])


def _dealer_rank(mv) -> tuple:
    """越小越先出。非炸弹比点数再比张数；炸弹按引擎炸弹强弱，弱的先出。"""
    from .rules import is_bomb_t
    it = mv["interp"]
    n = int(it.get("n", len(mv["cards"])))
    key = int(it.get("key", 0))
    if not is_bomb_t(it["type"]):
        return (0, key, n, 0)
    # 四王最强，放最后；其余先比张数，再比同花顺/王，再比点数
    joker_four = 1 if it["type"] == "joker" and n >= 4 else 0
    cls = 3 if it["type"] == "joker" else 2 if it["type"] == "flush" else 1
    return (1, joker_four, n, cls, key)


def dealer_policy(g, seat, legal, can_pass, feats):
    """1v1 考官：移植 guan-dan-poker 庄家规则。

    先手出当前合法牌里最小的一手；跟牌出能压过的最小一手；
    压不过且手牌不超过 10 张时，打出能压过的最小炸弹；否则过牌。
    原实现里跟牌合法集已经包含能压的炸弹，所以炸弹分支只在合法集漏掉炸弹时才会走到。
    """
    from .rules import is_bomb_t
    if not can_pass:
        if not legal:
            raise RuntimeError("先手没有合法出牌")
        best = min(range(len(legal)), key=lambda i: _dealer_rank(legal[i]))
        return best
    if legal:
        best = min(range(len(legal)), key=lambda i: _dealer_rank(legal[i]))
        return best + 1
    if len(g.hands[seat]) <= 10:
        bombs = [i for i, mv in enumerate(legal) if is_bomb_t(mv["interp"]["type"])]
        if bombs:
            best = min(bombs, key=lambda i: _dealer_rank(legal[i]))
            return best + 1
    return 0

# -*- coding: utf-8 -*-
"""1v1 编码器：把对局状态编码成（token 序列, 手牌×候选动作特征）双流输入。

设计（自写，思路引自 DouZero/DanZero/DanLM 论文的表示法）：
- 词表 32：PAD(0) BOS(1) 点数 2..14/100/101 共 15 个 rank token(2..16)、
  10 个牌型 token(17..26)、P0 P1(27,28)、TRIB RET(29,30)、PASS(31)。
- 序列 = [BOS, level_rank, (进贡/还贡事件...), 出牌历史...]，每事件
  「P_i 牌型 [点数...]」或「P_i PASS」。1v1 上限 256。
- 特征（FEAT_DIM）：手牌点数计数15 + 手长1 + 癞子1 + 对手剩牌1 + 级数onehot13 +
  已出王数1 + 候选动作(牌型10+主点15+张数1+癞子1+key1=28) + 桌面待压(牌型10+key1) + 领出标记1 = 72。
"""

import numpy as np

from .rules import is_wild, is_joker, ord_val
from .engine import Game

VOCAB = 32
PAD, BOS = 0, 1
RANK_BASE = 2            # rank r → token = RANK_BASE + rank_idx
RANKS = list(range(2, 15)) + [100, 101]     # 15 个点数
TYPE_NAMES = ["single", "pair", "triple", "triple2", "bomb", "joker",
              "flush", "straight", "pairs", "plates"]
TYPE_BASE = 17           # 17..26
P0, P1 = 27, 28
TRIB, RET = 29, 30
PASS = 31
MAX_SEQ = 256

N_RANKS = len(RANKS)
N_TYPES = len(TYPE_NAMES)

# 特征维度（与 build_features 严格同步）
FEAT_DIM = (N_RANKS          # 手牌点数计数 /4
            + 1              # 手牌张数 /27
            + 1              # 癞子数 /3
            + 1              # 对手剩牌 /27
            + 13             # 级数 one-hot(2..14)
            + 1              # 已打出的王 /4
            + N_TYPES + N_RANKS + 3   # 候选动作：牌型 one-hot + 主点 one-hot + 张数/癞子/key
            + N_TYPES + 1    # 桌面待压：牌型 one-hot + key
            + 1)             # 领出标记


def rank_tok(r: int) -> int:
    return RANK_BASE + RANKS.index(r)


def type_tok(t: str) -> int:
    return TYPE_BASE + TYPE_NAMES.index(t)


def hand_counts(hand, lvl):
    """手牌按点数计数（癞子按其牌面=级数计入）。"""
    v = np.zeros(N_RANKS, dtype=np.float32)
    for c in hand:
        v[RANKS.index(c.r)] += 0.25
    return v


def action_feat(interp, lvl):
    """候选动作的 28 维子特征。"""
    f = np.zeros(N_TYPES + N_RANKS + 3, dtype=np.float32)
    f[TYPE_NAMES.index(interp["type"])] = 1.0
    main = interp.get("main", interp.get("win"))
    if main is None:
        main = interp.get("key")
    if main is not None and main in RANKS:
        f[N_TYPES + RANKS.index(main)] = 1.0
    f[N_TYPES + N_RANKS] = interp["n"] / 8.0
    f[N_TYPES + N_RANKS + 1] = 0.0   # 由调用方按实际癞子使用数填
    f[N_TYPES + N_RANKS + 2] = min(interp["key"], 15.0) / 15.0
    return f


def encode_state(g: Game, seat: int, legal, wild_used=None):
    """返回 (tokens:list[int], feats:np.ndarray[n_legal, FEAT_DIM])。"""
    lvl = g.hand_lvl()
    toks = [BOS, rank_tok(lvl)]
    # 进贡/还贡事件（手1无贡；抗贡无 items）
    if g.trib and not g.trib.get("resist") and g.trib.get("items"):
        for it in g.trib["items"]:
            toks += [TRIB, P0 if it["from"] == 0 else P1,
                     P0 if it["to"] == 0 else P1, rank_tok(it["card"].r)]
            if it.get("ret") is not None:
                toks += [RET, rank_tok(it["ret"].r)]
    # 出牌历史：从 lastPlay 无法全量回放——引擎不存完整历史，由 env 层增量喂入。
    # 这里约定：env 维护本副事件流并传入 g._events（list[dict]）。
    for ev in getattr(g, "_events", []):
        if ev["kind"] == "play":
            toks.append(P0 if ev["seat"] == 0 else P1)
            toks.append(type_tok(ev["interp"]["type"]))
            for r in ev["ranks"]:
                toks.append(rank_tok(r))
        elif ev["kind"] == "pass":
            toks += [P0 if ev["seat"] == 0 else P1, PASS]
    toks = toks[:MAX_SEQ]

    # 特征
    hand = g.hands[seat]
    opp = 1 - seat
    feats = np.zeros((len(legal), FEAT_DIM), dtype=np.float32)
    for i, mv in enumerate(legal):
        f = feats[i]
        o = 0
        f[o:o + N_RANKS] = hand_counts(hand, lvl); o += N_RANKS
        f[o] = len(hand) / 27.0; o += 1
        f[o] = sum(1 for c in hand if is_wild(c, lvl)) / 3.0; o += 1
        f[o] = len(g.hands[opp]) / 27.0 if opp < len(g.hands) else 0.0; o += 1
        f[o + (lvl - 2)] = 1.0; o += 13
        f[o] = getattr(g, "_jokers_out", 0) / 4.0; o += 1
        af = action_feat(mv["interp"], lvl)
        if wild_used is not None:
            af[N_TYPES + N_RANKS + 1] = wild_used[i] / 3.0
        f[o:o + len(af)] = af; o += len(af)
        if g.cur is not None and g.cur["seat"] != seat:
            f[o + TYPE_NAMES.index(g.cur["interp"]["type"])] = 1.0
            f[o + N_TYPES] = min(g.cur["interp"]["key"], 15.0) / 15.0
        o += N_TYPES + 1
        f[o] = 1.0 if (g.cur is None or g.cur["seat"] == seat) else 0.0
    return toks, feats

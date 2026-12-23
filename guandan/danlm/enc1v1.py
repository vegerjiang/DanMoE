# -*- coding: utf-8 -*-
"""DanLM 编码 ↔ 1v1 房规引擎的桥接层（预训练方案的全部 4人→2人 改动集中于此）。

与 DanLM 的差异只有两类：
  ① 相对座位取模 %4 → %2（P0=自己、P1=对手；P2/P3 恒不出现，embedding 行闲置无害）
  ② rest 四家 → 两家（trick 终阈值公式随存活数自然退化，公式本身不改）

其余一切与 DanLM 完全一致：91 词表、事件格式 [座位,牌型,主点,牌...]、
[hand54 | action80]=134 特征、贡/还/抗贡 token、决策流尾补 P0。
vendor 的 encoder.py / model.py 零改动，本文件只做桥接。

== 桥接约定（engine.Card → DanLM 物理牌 id）==
我方 s: 0♠ 1♥ 2♣ 3♦（王 -1）→ DanLM suit-major id//13（0♥ 1♠ 2♣ 3♦，H<S<C<D）
点数 r: 2..14 → rank idx '2'=0..'A'=12（idx = r-2）；100 小王→52；101 大王→53
癞子 = 当级红桃（我方 s==1 ↔ DanLM suit 0），is_wildcard 语义两侧对齐。

== interp → DanLM (ptype, key_rank) ==
single1 / pair2 / triple3 / triple2→4(fullhouse) / pairs→5(tube) / plates→6 /
straight7 / bomb8 / flush9 / joker(王炸)10 / pass0。
key_rank = 主点 rank idx：ranked 型用 interp["main"]；序列型用 interp["win"]+跨度
（win 是申报最低点，顶张 = win+{顺子/同花顺:4, 连对:2, 钢板:1}）；
王炸/过牌无 key（与 DanLM play_to_feat 的跳过规则一致）。

== 贡/还的编码（模型决策点）==
贡期决策前把 TRI_GIVE 压进流（相位信号），决策后补 [P收,P付,牌] 三段 ——
合起来正好是 DanLM 的单贡事件格式，token 不重复；还期同理用 TRI_BACK。
抗贡无决策：一次性发 DanLM 哨兵事件 [TRI_GIVE, P收, P付, 大王token]。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .encoder import (DanTokenizer, CARD_OFFSET, PLAYER_OFFSET, TRI_GIVE, TRI_BACK,
                      FLAG_SUB, FLAG_WIND, PTYPE_FINISHED, decision_feats, card2array)
from ..rules import Card

# ---------------- 牌/点数映射 ----------------
_SUIT2D = {0: 1, 1: 0, 2: 2, 3: 3}   # 我方 ♠♥♣♦ → DanLM ♥♠♣♦（id//13 次序）


def to_did(c: Card) -> int:
    """engine.Card → DanLM 物理牌 id（0..53）。"""
    if c.r >= 100:
        return 52 if c.r == 100 else 53
    return _SUIT2D[c.s] * 13 + (c.r - 2)


def rank_idx(r: int) -> int:
    """原始点数 → DanLM rank idx（'2'=0..'A'=12，小王13，大王14）。"""
    if r >= 100:
        return 13 if r == 100 else 14
    return r - 2


_TYPE2P = {"pass": 0, "single": 1, "pair": 2, "triple": 3, "triple2": 4,
           "pairs": 5, "plates": 6, "straight": 7, "bomb": 8, "flush": 9,
           "joker": 10}
_SPAN = {"straight": 4, "flush": 4, "pairs": 2, "plates": 1}   # win → 顶张


def interp_ptype_key(interp: Dict, cards=None) -> Tuple[int, Optional[int]]:
    """引擎 interp → (DanLM ptype, key_rank)。王炸/过牌 key 为 None。

    注意 genFollows 合成的 bomb 候选 interp 只有 key 没有 main/win
    （rules.py genFollows 的 cand），此时从牌面取众数点数兜底。"""
    t = interp["type"]
    p = _TYPE2P[t]
    if p in (0, 10):
        return p, None
    if interp.get("main") is not None:
        return p, rank_idx(interp["main"])
    if interp.get("win") is not None:
        return p, rank_idx(interp["win"] + _SPAN[t])
    if cards:
        from collections import Counter
        rs = [c.r for c in cards if c.r < 100]
        if rs:
            return p, rank_idx(Counter(rs).most_common(1)[0][0])
    return p, None


# ---------------- 2 人 tokenizer ----------------
class Dan1v1Tokenizer(DanTokenizer):
    """2 人版：rel=(seat-my)%2、rest 两位。事件格式与 4 人版逐 token 一致。"""

    def __init__(self, level_idx: int, my_seat: int):
        super().__init__(level_idx, my_seat)
        self.rest = [27, 27]

    def _rel(self, seat: int) -> int:
        return (seat - self.my_seat) % 2

    def reset(self, level_idx: int, my_seat: int):
        super().reset(level_idx, my_seat)
        self.rest = [27, 27]

    def observe_play(self, seat: int, cards, ptype: int, key_rank, rest=None):
        """cards 已是 DanLM id；rest = 施加后各家剩牌（两位）。"""
        rel = self._rel(seat)
        self.toks.append(PLAYER_OFFSET + rel)
        self._emit_play(ptype, key_rank, cards)
        if rest is not None:
            self.rest = [int(r) for r in rest]
        if ptype == 0:
            self._pass_streak += 1
            active = sum(1 for r in self.rest if r > 0)
            max_alive = (self.max_player is not None and self.max_player < 2
                         and self.rest[self.max_player] > 0)
            threshold = active - (1 if max_alive else 0)
            if self._pass_streak >= max(threshold, 1):
                if (self.max_player is not None and self.max_player < 2
                        and self.rest[self.max_player] == 0):
                    self.toks.append(FLAG_WIND)
                else:
                    self.toks.append(FLAG_SUB)
                self._pass_streak = 0
        else:
            self._pass_streak = 0
            self.max_player = seat
            if rest is not None and rest[seat] == 0 and seat not in self.finished:
                self.finished.add(seat)
                self.toks.append(PLAYER_OFFSET + rel)
                self.toks.append(PTYPE_FINISHED)

    # ---- 贡/还：1v1 只有单贡，直接给原子方法（不经父类的 gives+returns 合批格式）----
    def mark_phase(self, tok: int):
        """贡/还期相位信号：决策前先压事件首 token（TRI_GIVE / TRI_BACK）。"""
        self.toks.append(tok)

    def complete_trib(self, receiver: int, giver: int, card_id: int):
        """决策后补完事件尾三段 [P收, P付, 牌] —— 与先压的相位 token 合成完整事件。"""
        self.toks += [PLAYER_OFFSET + self._rel(receiver),
                      PLAYER_OFFSET + self._rel(giver),
                      CARD_OFFSET + card_id]

    def observe_anti(self, giver: int, receiver: int):
        """抗贡哨兵（无决策）：[TRI_GIVE, P收, P付, 大王token]（上游 card=-1 的既定映射）。"""
        self.toks += [TRI_GIVE,
                      PLAYER_OFFSET + self._rel(receiver),
                      PLAYER_OFFSET + self._rel(giver),
                      CARD_OFFSET + 53]


# ---------------- 一局的编码编排 ----------------
class Episode1v1:
    """持有双座 tokenizer，吃引擎事件，产决策输入 (tokens, feats[A,134])。

    训练器主循环用法：
        ep = Episode1v1(level)
        ep.observe_anti(giver, banker)                        # 抗贡（如有）
        toks, feats = ep.trib_decision(giver, hand, cands)    # 贡期（相位 token 自动压入）
        ...模型选 idx → ep.complete_tribute(giver, banker, cands[idx])
        toks, feats = ep.return_decision(banker, hand, cands) # 还期
        ...ep.complete_return(banker, giver, cands[idx])
        toks, feats = ep.play_decision(seat, hand, legal, can_pass)   # 出牌期
        ...ep.observe_play(seat, cards, interp)               # 施加后喂事件（rest 由调用方给）
    feats 行序：can_pass 时第 0 行 = 过牌（DanLM decision_feats 原生约定）。
    """

    def __init__(self, level: int):
        li = rank_idx(level)          # 引擎级数 2..14 → DanLM rank idx
        self.tk = [Dan1v1Tokenizer(li, 0), Dan1v1Tokenizer(li, 1)]

    @staticmethod
    def hand54(cards) -> np.ndarray:
        return card2array([to_did(c) for c in cards])

    # ---- 贡/还 ----
    def trib_decision(self, seat: int, hand, cand_cards) -> Tuple[List[int], np.ndarray]:
        for t in self.tk:
            t.mark_phase(TRI_GIVE)
        cands = [([to_did(c)], 1, rank_idx(c.r)) for c in cand_cards]   # 单张动作
        feats = decision_feats(cands, self.hand54(hand), pass_included=False)
        return self.tk[seat].decision_tokens(), feats

    def return_decision(self, seat: int, hand, cand_cards) -> Tuple[List[int], np.ndarray]:
        for t in self.tk:
            t.mark_phase(TRI_BACK)
        cands = [([to_did(c)], 1, rank_idx(c.r)) for c in cand_cards]   # 单张动作
        feats = decision_feats(cands, self.hand54(hand), pass_included=False)
        return self.tk[seat].decision_tokens(), feats

    def complete_tribute(self, giver: int, banker: int, card: Card):
        did = to_did(card)
        for t in self.tk:
            t.complete_trib(banker, giver, did)

    def complete_return(self, banker: int, giver: int, card: Card):
        did = to_did(card)
        for t in self.tk:
            t.complete_trib(banker, giver, did)      # TRI_BACK 已由 return_decision 压入

    def observe_anti(self, giver: int, banker: int):
        for t in self.tk:
            t.observe_anti(giver, banker)

    # ---- 自动执行场景（考试/基线局：贡/还由引擎默认策略执行，事件照进流）----
    def observe_trib_done(self, giver: int, banker: int, card: Card):
        for t in self.tk:
            t.mark_phase(TRI_GIVE)
            t.complete_trib(banker, giver, to_did(card))

    def observe_ret_done(self, banker: int, giver: int, card: Card):
        for t in self.tk:
            t.mark_phase(TRI_BACK)
            t.complete_trib(banker, giver, to_did(card))

    # ---- 出牌 ----
    def play_decision(self, seat: int, hand, legal: List[Dict],
                      can_pass: bool) -> Tuple[List[int], np.ndarray]:
        cands = []
        for m in legal:
            p, k = interp_ptype_key(m["interp"], m["cards"])
            cands.append(([to_did(c) for c in m["cards"]], p, k))
        feats = decision_feats(cands, self.hand54(hand), pass_included=can_pass)
        return self.tk[seat].decision_tokens(), feats

    def observe_play(self, seat: int, cards, interp: Dict, rest):
        p, k = interp_ptype_key(interp, cards)
        dids = [to_did(c) for c in cards]
        for t in self.tk:
            t.observe_play(seat, dids, p, k, rest)

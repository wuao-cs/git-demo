# -*- coding: utf-8 -*-
r"""LeetCode 76. 最小覆盖子串 (Minimum Window Substring)

难度：Hard（本系列以 Medium 为主；本题作为「滑动窗口」的进阶变式选入，
      与 2026-11-17 练习的 LC 3「无重复字符的最长子串」构成同一专题的递进）
标签：滑动窗口 / 哈希表 / 双指针 / 字符串

【题目描述】
给定字符串 s 和 t，返回 s 中涵盖 t 全部字符的最短子串。
  - t 中每个字符都必须出现，且出现次数不少于 t 中的次数（重复字符按次数计）；
  - 子串必须连续，但子串内字符的相对顺序不限；
  - 若 s 中不存在这样的子串，返回空字符串 ""；
  - 若存在多个等长的最短子串，返回任意一个均可（本实现返回最靠左的那个）。
示例：s = "ADOBECODEBANC", t = "ABC"  ->  "BANC"
      s = "a", t = "aa"             ->  ""
      s = "bba", t = "ab"           ->  "ba"

【解题思路（主解：need/window 计数 + 滑动窗口）】
1. need 统计 t 中每个字符的需求次数；window 统计当前窗口内「相关字符」的次数。
2. right 从左往右扩张窗口，只处理出现在 need 中的字符：
   当 window[ch] 恰好追平 need[ch] 时，说明这一「字符种类」已满足，valid 加 1。
   （只在恰好相等时加 1，可避免同一字符多次出现导致 valid 被重复累加。）
3. 当 valid == len(need)，即所有字符种类都达标时，窗口可行：
   先用当前窗口更新最短答案，再持续右移 left 收缩，直到窗口重新不可行。
4. 收缩时的关键：若被移出的字符在移出前正好处于「刚满足」状态，
   则移出后该种类不再达标，valid 必须减 1，否则会误判窗口仍然可行。
每个字符最多被 right 加入一次、被 left 移出一次，因此整体是线性的。

【复杂度分析】
- 主解 min_window：
  时间 O(|s| + |t|)（双指针各扫一遍，哈希表操作均摊 O(1)）；
  空间 O(k)，k 为 t 中不同字符的个数（need 与 window 两张表）。
- 对照解 min_window_filtered（先过滤无关字符再滑窗）：
  时间 O(|s| + |t|)；空间 O(n')，n' 为 s 中属于 t 的字符数，需额外存 (下标, 字符) 列表。
  优点是窗口只在有效字符上滑动、收缩次数更少；缺点是多一份内存，
  且要用过滤序列两端的原始下标才能切出正确答案。
- 基准解 min_window_bruteforce（枚举左右端点逐个校验）：
  时间 O(|s|^2 * k)，空间 O(k)；只用于小规模随机对拍，验证两个线性解的正确性。

【思路对比】
- 与 LC 3「无重复字符的最长子串」对比：两者共用「right 扩张 / left 收缩 / 维护一个
  判定量」的模板，但方向相反 —— LC 3 求最长、约束是窗口内无重复，出现重复就收缩；
  本题求最短、约束是窗口必须覆盖 t，只有覆盖达成后才收缩。
- 与「过滤版窗口」对比：过滤版是官方给出的常数优化，把无关字符提前剔除，
  逻辑与主解等价但需 O(n') 额外空间；主解不额外存序列，空间更省，通用性更好。
- 与暴力枚举对比：暴力要枚举 O(n^2) 个子串并逐个按 need 校验，窗口法把重复校验
  摊销到两次线性扫描上，是该题的标准最优解。
- 为何不能用「排序 + 二分」或「前缀和」：子串要求连续，且字符集非数值、无单调性，
  前缀和/二分都无从下手；哈希表 + 双指针才是匹配本题约束的结构。
"""

from __future__ import annotations

import random
import time
from typing import Dict, List, Optional, Tuple


def min_window(s: str, t: str) -> str:
    """主解：need/window 双哈希表 + valid 计数的滑动窗口，O(|s|+|t|) / O(k)。"""
    # 边界：t 为空或比 s 还长时，不可能存在覆盖子串
    if not s or not t or len(t) > len(s):
        return ""

    need: Dict[str, int] = {}
    for ch in t:
        need[ch] = need.get(ch, 0) + 1

    window: Dict[str, int] = {}
    valid = 0  # 已满足需求次数的字符「种类」数
    best_start = 0
    best_len = float("inf")
    left = 0

    for right, ch in enumerate(s):
        if ch in need:
            window[ch] = window.get(ch, 0) + 1
            # 仅在「恰好追平」时计数，避免重复字符让 valid 被多加
            if window[ch] == need[ch]:
                valid += 1

        # 窗口已覆盖 t：持续收缩左边界，直到重新不可行
        while valid == len(need) and left <= right:
            cur_len = right - left + 1
            if cur_len < best_len:
                best_len = cur_len
                best_start = left

            left_ch = s[left]
            if left_ch in need:
                # 移出前若正好满足，移出后该种类不达标，valid 要减 1
                if window[left_ch] == need[left_ch]:
                    valid -= 1
                window[left_ch] -= 1
            left += 1

    return "" if best_len == float("inf") else s[best_start:best_start + best_len]


def min_window_filtered(s: str, t: str) -> str:
    """对照解：先过滤出 t 中出现的字符（保留原下标），再在过滤序列上滑窗。

    时间 O(|s|+|t|)，空间 O(n')；窗口内不含无关字符，收缩次数更少。
    """
    if not s or not t or len(t) > len(s):
        return ""

    need: Dict[str, int] = {}
    for ch in t:
        need[ch] = need.get(ch, 0) + 1

    # 只保留对覆盖有贡献的字符，并记住它在原串中的位置
    filtered: List[Tuple[int, str]] = [
        (idx, ch) for idx, ch in enumerate(s) if ch in need
    ]

    have: Dict[str, int] = {}
    valid = 0
    left = 0
    best_start = 0
    best_len = float("inf")

    for right in range(len(filtered)):
        ch = filtered[right][1]
        have[ch] = have.get(ch, 0) + 1
        if have[ch] == need[ch]:
            valid += 1

        while valid == len(need) and left <= right:
            # 用过滤序列两端的原始下标还原真实窗口长度与切片位置
            start_idx = filtered[left][0]
            end_idx = filtered[right][0]
            cur_len = end_idx - start_idx + 1
            if cur_len < best_len:
                best_len = cur_len
                best_start = start_idx

            left_ch = filtered[left][1]
            if have[left_ch] == need[left_ch]:
                valid -= 1
            have[left_ch] -= 1
            left += 1

    return "" if best_len == float("inf") else s[best_start:best_start + best_len]


def min_window_bruteforce(s: str, t: str) -> str:
    """基准解：枚举每个起点向右扩张到首次覆盖即停，O(n^2*k)，仅用于对拍。"""
    if not s or not t or len(t) > len(s):
        return ""

    need: Dict[str, int] = {}
    for ch in t:
        need[ch] = need.get(ch, 0) + 1

    best = ""
    best_len = float("inf")
    for i in range(len(s)):
        cnt: Dict[str, int] = {}
        for j in range(i, len(s)):
            ch = s[j]
            cnt[ch] = cnt.get(ch, 0) + 1
            # 固定左端点后，首个满足覆盖的 j 就是该起点下最短的可行子串
            if all(cnt.get(c, 0) >= r for c, r in need.items()):
                cur_len = j - i + 1
                if cur_len < best_len:
                    best_len = cur_len
                    best = s[i:j + 1]
                break
    return best


def _covers(sub: str, t: str) -> bool:
    """校验子串是否覆盖 t（含重复次数），用于结果合法性检查。"""
    cnt: Dict[str, int] = {}
    for ch in sub:
        cnt[ch] = cnt.get(ch, 0) + 1
    need: Dict[str, int] = {}
    for ch in t:
        need[ch] = need.get(ch, 0) + 1
    return all(cnt.get(c, 0) >= r for c, r in need.items())


def _check(s: str, t: str, expected: Optional[str] = None) -> bool:
    """三解一致性 + 答案合法性校验；expected 为 None 时只做一致性检查。"""
    a = min_window(s, t)
    b = min_window_filtered(s, t)
    c = min_window_bruteforce(s, t)
    consistent = a == b == c
    legal = a == "" or _covers(a, t)
    ok = consistent and legal and (expected is None or a == expected)
    print(f"  s={s!r:<18} t={t!r:<8} -> 主解={a!r:<10} "
          f"过滤版={b!r:<10} 暴力={c!r:<10} {'PASS' if ok else 'FAIL'}")
    return ok


def _random_cross_check(rounds: int = 3000) -> int:
    """随机对拍：小字符集 + 短串，三解必须一致，且结果必须真的覆盖 t。"""
    rng = random.Random(20261208)  # 固定种子，失败可复现
    alphabet = "ABCD"
    failures = 0
    for _ in range(rounds):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 14)))
        t = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 5)))
        a = min_window(s, t)
        b = min_window_filtered(s, t)
        c = min_window_bruteforce(s, t)
        if not (a == b == c) or (a and not _covers(a, t)):
            failures += 1
            if failures <= 3:
                print(f"  [不一致] s={s!r} t={t!r} 主={a!r} 过滤={b!r} 暴力={c!r}")
    return failures


if __name__ == "__main__":
    print("=== 定点用例（含边界情况） ===")
    # (s, t, 期望)；期望为 None 时只校验三解一致性与结果合法性
    cases: List[Tuple[str, str, Optional[str]]] = [
        ("ADOBECODEBANC", "ABC", "BANC"),   # 官方示例，含大量无关字符
        ("a", "a", "a"),                    # 单字符恰好覆盖
        ("a", "aa", ""),                    # t 比 s 长，直接无解
        ("aa", "aa", "aa"),                 # t 含重复字符，需求次数大于 1
        ("bba", "ab", "ba"),                # 必须丢弃左侧多余的 b
        ("", "a", ""),                      # 空 s
        ("abc", "", ""),                    # 空 t
        ("abc", "z", ""),                   # t 的字符根本不在 s 中
        ("aA", "A", "A"),                   # 大小写敏感，小写 a 不计入
        ("ABC", "ACB", "ABC"),              # t 字符顺序与 s 不同，顺序无关
        ("aaaaab", "ab", "ab"),             # 尾部才凑齐最后一个所需字符
        ("ABBBBBCA", "ABC", "BCA"),         # 长重复段，最优窗口落在尾部
    ]
    passed = sum(1 for s, t, expected in cases if _check(s, t, expected))
    print(f"定点用例：{passed}/{len(cases)} 通过\n")

    print("=== 随机对拍 ===")
    rounds = 3000
    failures = _random_cross_check(rounds)
    print(f"随机对拍：{rounds} 组，不一致 {failures} 组\n")

    print("=== 性能粗测（长串） ===")
    rng = random.Random(7)
    long_s = "".join(rng.choice("ABCDEF") for _ in range(200_000))
    long_t = "ACF"
    for name, fn in (("主解    ", min_window), ("过滤版  ", min_window_filtered)):
        t0 = time.perf_counter()
        res = fn(long_s, long_t)
        cost_ms = (time.perf_counter() - t0) * 1000  # 秒转毫秒，别直接打印秒数
        print(f"  {name}: {cost_ms:6.1f} ms, 结果长度={len(res)}, "
              f"覆盖校验={_covers(res, long_t)}")

    print("\n=== 汇总 ===")
    print("全部用例通过" if passed == len(cases) and failures == 0
          else "存在失败用例，请检查上方输出")

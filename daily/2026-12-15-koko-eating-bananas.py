# -*- coding: utf-8 -*-
r"""
LeetCode 875. 爱吃香蕉的珂珂 (Koko Eating Bananas)

难度: 中等 (Medium)
标签: 二分答案 / 二分查找

题目描述:
    珂珂喜欢吃香蕉。这里有 n 堆香蕉，第 i 堆中有 piles[i] 根香蕉。警卫已经离开了，
    将在 h 小时后回来。珂珂可以决定她吃香蕉的速度 k（单位：根/小时）。每个小时，
    她将会选择一堆香蕉，从中吃掉 k 根。如果这堆香蕉少于 k 根，她将吃掉这堆的所有香蕉，
    然后这一小时内不会再吃更多的香蕉。
    珂珂喜欢慢慢吃，但仍然想在警卫回来前吃掉所有的香蕉。
    返回她可以在 h 小时内吃掉所有香蕉的最小整数速度 k。

    约束: 1 <= piles.length <= 10^4; piles.length <= h <= 10^9; 1 <= piles[i] <= 10^9。

解题思路（二分答案 / 对答案二分）:
    对“最小速度 k”做二分，而不是在有序数组里查找元素。核心是「可行性单调」：
      - 速度越大，吃完所需小时数越少（单调不增）；
      - 若速度 k 能在 h 小时内吃完，则任何 k' > k 也一定能吃完。
    于是答案具备“左边不可行、右边可行”的二段性，可二分求第一个可行值（lower bound）。

    可行性判定: 一堆 p 根香蕉，速度 k 需要 ceil(p / k) 小时；整数上取整用
        hours += (p + k - 1) // k
    累加所有堆得 total_hours，若 total_hours <= h 则该速度可行。

    搜索区间取 k ∈ [1, max(piles)]：k=1 一定最慢，k=max(piles) 时每堆恰好 1 小时，
    必然可行（因题设 h >= n），故右端点是可行上界。

三实现互相对拍:
    1. min_eating_speed            —— 主解，标准 while lo < hi 的 lower-bound 二分。
    2. min_eating_speed_inclusive  —— 对照解，闭区间 [lo, hi] + 记录 ans 的二分模板。
    3. min_eating_speed_bruteforce —— 线性扫描基准（O(n*M)，仅用于小规模对拍验证）。

复杂度分析:
    设 n = len(piles)，M = max(piles)。
    - 主解 / 闭区间对照解: 每次判定 O(n)，二分 O(log M) 次 → 时间 O(n log M)，空间 O(1)。
    - 暴力基准: 时间 O(n * M)，空间 O(1)。
    M <= 1e9 时 log M <= 30，故主解约 30n 次操作，远优于线性枚举。

思路对比:
    - 二分答案 vs 二分查找（如 LC 33 搜索旋转排序数组）: 后者在“已排序的数据”上定位目标；
      前者在“答案的取值范围”上二分，需要一个 O(n) 的可行性函数把判定转成布尔。
    - 两种二分模板: while lo < hi 直接收敛到答案，代码短但需保证右端点可行；
      闭区间 + ans 记录模板不依赖右端点可行，更通用但多一个变量。
    - 上取整技巧: ceil(p/k) = (p + k - 1) // k，避免浮点误差；
      等价写法 (p - 1) // k + 1，两种都在对照解中体现。
"""


from typing import List


def _hours_needed(piles: List[int], k: int) -> int:
    """以速度 k 吃完所有堆所需的小时数；用整数运算实现向上取整，避免浮点误差。"""
    total = 0
    for p in piles:
        total += (p + k - 1) // k  # ceil(p / k)
    return total


def min_eating_speed(piles: List[int], h: int) -> int:
    """主解：在 [1, max(piles)] 上对速度二分，求 h 小时内吃完的最小整数速度。"""
    left, right = 1, max(piles)  # right 一定可行（每堆 1 小时，共 n <= h 小时）
    while left < right:
        mid = (left + right) // 2
        if _hours_needed(piles, mid) <= h:
            right = mid  # mid 可行，尝试更慢的速度（向左收缩）
        else:
            left = mid + 1  # mid 太慢，必须吃得更快（向右收缩）
    return left


def min_eating_speed_inclusive(piles: List[int], h: int) -> int:
    """对照解：闭区间 [left, right] + ans 记录模板，不依赖右端点可行。"""
    left, right, ans = 1, max(piles), max(piles)
    while left <= right:
        mid = (left + right) // 2
        hours = sum((p - 1) // mid + 1 for p in piles)  # 等价 ceil(p/mid) 之和
        if hours <= h:
            ans = mid  # 记录当前可行解，尝试更慢
            right = mid - 1
        else:
            left = mid + 1
    return ans


def min_eating_speed_bruteforce(piles: List[int], h: int) -> int:
    """暴力基准：从速度 1 逐个试到 max(piles)，返回第一个可行的速度。"""
    for k in range(1, max(piles) + 1):
        if _hours_needed(piles, k) <= h:
            return k
    return max(piles)  # 理论上不会走到（题设保证右端点可行）


if __name__ == "__main__":
    # (piles, h, 期望最小速度) —— 含官方示例与边界情况
    cases = [
        ([3, 6, 7, 11], 8, 4),            # 官方示例1: k=4 恰好 8 小时
        ([30, 11, 23, 4, 20], 5, 30),     # 官方示例2: h=n，须每堆 1 小时
        ([1], 1, 1),                      # 单堆单根
        ([1, 1, 1, 1], 4, 1),             # 全为 1，最慢速度即可
        ([100], 1, 100),                  # 单堆但时间紧，须一次吃完
        ([2, 2, 2, 2], 4, 2),             # h=n，速度 2 每堆 1 小时
        ([1, 2, 3, 4, 5], 6, 4),          # 非整堆边界: k=3 要 7 小时，k=4 要 6 小时
    ]

    print("=== 定点用例 ===")
    all_ok = True
    for piles, h, expected in cases:
        r1 = min_eating_speed(piles, h)
        r2 = min_eating_speed_inclusive(piles, h)
        r3 = min_eating_speed_bruteforce(piles, h)
        ok = (r1 == expected == r2 == r3)
        all_ok &= ok
        print(f"piles={piles}, h={h}: 主解={r1}, 闭区间={r2}, 暴力={r3}, 期望={expected} -> {'PASS' if ok else 'FAIL'}")

    # 随机对拍：三种实现在小规模随机数据上必须完全一致
    import random
    rng = random.Random(875)
    mismatch = 0
    for _ in range(2000):
        n = rng.randint(1, 10)
        piles = [rng.randint(1, 30) for _ in range(n)]
        h = rng.randint(n, 60)
        a = min_eating_speed(piles, h)
        b = min_eating_speed_inclusive(piles, h)
        c = min_eating_speed_bruteforce(piles, h)
        if not (a == b == c):
            mismatch += 1
            print(f"  不一致: piles={piles}, h={h} -> {a}/{b}/{c}")
    print(f"\n=== 随机对拍 2000 组: {'全部一致 PASS' if mismatch == 0 else f'{mismatch} 组不一致 FAIL'} ===")

    # 性能：大规模数据下主解耗时（log M 约为常数级轮数）
    big_piles = [rng.randint(1, 10 ** 9) for _ in range(20000)]
    import time
    t0 = time.perf_counter()
    ans = min_eating_speed(big_piles, 10 ** 9)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    print(f"\n=== 性能: n=20000, M=1e9 -> 最小速度={ans}, 耗时={elapsed_ms:.1f} ms ===")

    assert all_ok and mismatch == 0, "存在未通过的用例"
    print("\n所有用例与对拍全部通过。")

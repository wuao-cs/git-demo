# -*- coding: utf-8 -*-
"""LeetCode 560 · 和为 K 的子数组 (Subarray Sum Equals K)

题目编号与名称：LeetCode 560 · 和为 K 的子数组
难度：中等
标签：数组、哈希表、前缀和

题目描述
--------
给定一个整数数组 nums 和一个整数 k，请统计并返回该数组中「和为 k 的连续子数组」的数目。
子数组必须连续且非空。数组中既可能出现正数，也可能出现负数和 0。

示例：
    nums = [1, 1, 1], k = 2  -> 2   （子数组 [1,1] 出现在下标 0..1 与 1..2）
    nums = [1, 2, 3], k = 3  -> 2   （[1,2] 与 [3]）

解题思路
--------
记 prefix[i] = nums[0] + nums[1] + ... + nums[i-1]，即前 i 个元素之和（prefix[0] = 0）。
则区间 [i, j) 的子数组和为 prefix[j] - prefix[i]。
若该和等于 k，则必有 prefix[i] = prefix[j] - k。

于是从左到右扫描，维护变量 cur = 当前前缀和（即 prefix[j]），并用哈希表 cnt 记录
「此前出现过的每个前缀值」的次数：
    1. 先把 cnt[0] 初始化为 1，代表空前缀 prefix[0] = 0，使从下标 0 开始的子数组也能被统计；
    2. 每读到一个数就更新 cur += num；
    3. 以当前位置为右端点的合法子数组个数 = cnt[cur - k]，累加进答案；
    4. 最后把 cnt[cur] 加 1，供后续位置查询。

为什么不能套滑动窗口？滑动窗口依赖「扩大右边界和增大窗口和」的单调性，而本题含负数，
窗口和不再单调，因此必须用前缀和 + 哈希表。

时间与空间复杂度分析
--------------------
主解（前缀和 + 哈希表）：时间 O(n)，每个元素只做一次哈希查询与更新；
    空间 O(n)，哈希表最多存 n+1 个不同的前缀和。
对照解一（前缀和数组 + 双循环）：时间 O(n²)，空间 O(n)。
对照解二（三重暴力枚举）：时间 O(n³)，空间 O(1)。

必要的思路对比
--------------
- 三重暴力：枚举左右端点后重新累加区间和，最朴素但最慢，仅作正确性基准。
- 前缀和数组：先预处理出 prefix 数组，再用两层循环枚举 i<j 判断 prefix[j]-prefix[i]==k，
  相比暴力省去内层重复累加，降至 O(n²)。
- 哈希表一次遍历：把「找一个之前的 prefix[i]」变成 O(1) 查表，一遍扫描即可，是最优解。
  注意 cnt 统计的是「出现次数」而非布尔存在性——同一个前缀值出现多次时，
  每一个都能与当前右端点组成一个合法子数组，必须全部计入。
"""

import time
from collections import defaultdict
from typing import Dict, List


def subarray_sum(nums: List[int], k: int) -> int:
    """前缀和 + 哈希表：返回和为 k 的连续子数组个数，时间 O(n)、空间 O(n)。"""
    # cnt[p] 表示此前前缀和为 p 的出现次数；空前缀先记一次
    cnt: Dict[int, int] = defaultdict(int)
    cnt[0] = 1
    cur = 0  # 当前前缀和
    ans = 0

    for num in nums:
        cur += num
        # 之前有多少个前缀等于 cur-k，就有多少个以当前位置结尾的合法子数组
        ans += cnt[cur - k]
        cnt[cur] += 1

    return ans


def subarray_sum_prefix_array(nums: List[int], k: int) -> int:
    """对照解：前缀和数组 + 双循环枚举，时间 O(n²)、空间 O(n)。"""
    n = len(nums)
    prefix = [0] * (n + 1)
    for i, num in enumerate(nums):
        prefix[i + 1] = prefix[i] + num  # 逐步累计前缀和

    ans = 0
    for left in range(n):
        for right in range(left + 1, n + 1):
            if prefix[right] - prefix[left] == k:
                ans += 1
    return ans


def subarray_sum_bruteforce(nums: List[int], k: int) -> int:
    """朴素基准：三重循环暴力枚举，时间 O(n³)、空间 O(1)。"""
    n = len(nums)
    ans = 0
    for left in range(n):
        for right in range(left, n):
            total = 0
            for i in range(left, right + 1):
                total += nums[i]  # 每次重新累加区间和
            if total == k:
                ans += 1
    return ans


if __name__ == "__main__":
    # 定点用例：(nums, k, 期望值, 说明)，含空数组/单元素/负数/全 0 等边界
    test_cases = [
        ([1, 1, 1], 2, 2, "示例：全正数，两个 [1,1]"),
        ([1, 2, 3], 3, 2, "示例：[1,2] 与 [3]"),
        ([1, -1, 0], 0, 3, "含负数与 0：[1,-1]、[1,-1,0]、[0]"),
        ([-1, -2, -3], -3, 2, "全负数：[-1,-2] 与 [-3]"),
        ([0, 0, 0, 0], 0, 10, "全 0：任意子数组和为 0，共 4*5/2=10"),
        ([5], 5, 1, "单元素命中"),
        ([5], 3, 0, "单元素未命中"),
        ([], 7, 0, "空数组边界"),
    ]

    all_pass = True
    for nums, k, expected, desc in test_cases:
        got = subarray_sum(nums, k)
        ok = got == expected
        all_pass = all_pass and ok
        print(f"[{'PASS' if ok else 'FAIL'}] {desc}: nums={nums}, k={k}, 期望={expected}, 实际={got}")

    # 随机对拍：三种实现结果必须完全一致（暴力法作正确性基准）
    import random

    random.seed(20261202)
    for _ in range(2000):
        n = random.randint(0, 25)
        nums = [random.randint(-6, 6) for _ in range(n)]
        k = random.randint(-12, 12)
        a = subarray_sum(nums, k)
        b = subarray_sum_prefix_array(nums, k)
        c = subarray_sum_bruteforce(nums, k)
        if not (a == b == c):
            print(f"[FAIL] 随机对拍不一致: nums={nums}, k={k}, 主解={a}, 前缀数组={b}, 暴力={c}")
            all_pass = False
            break
    else:
        print("[PASS] 随机对拍 2000 组：三解结果一致")

    # 性能粗测：主解走大规模数据，两个 O(n²) 对照解用小数据
    big = [random.randint(-100, 100) for _ in range(200000)]
    t0 = time.perf_counter()
    subarray_sum(big, 137)
    t1 = time.perf_counter()
    print(f"性能：主解 n=200000 耗时 {(t1 - t0) * 1000:.1f} ms")

    small = [random.randint(-50, 50) for _ in range(1500)]
    t0 = time.perf_counter()
    subarray_sum_prefix_array(small, 37)
    t1 = time.perf_counter()
    print(f"性能：前缀和数组 n=1500 耗时 {(t1 - t0) * 1000:.1f} ms")

    print("全部用例通过" if all_pass else "存在失败用例，请检查")

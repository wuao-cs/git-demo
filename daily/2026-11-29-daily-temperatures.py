#!/usr/bin/env python3
"""LeetCode 739. 每日温度（Daily Temperatures）

难度：中等
标签：栈、单调栈、数组

题目描述：
    给定一个整数数组 temperatures 表示每天的温度，返回一个数组 answer，
    其中 answer[i] 是指对于第 i 天，还要等待多少天才能出现更高的温度。
    如果之后没有更高的温度，answer[i] == 0。

    示例：
        输入：temperatures = [73,74,75,71,69,72,76,73]
        输出：[1,1,4,2,1,1,0,0]
        输入：temperatures = [30,40,50,60]
        输出：[1,1,1,0]
        输入：temperatures = [30,60,90]
        输出：[1,1,0]

解题思路（主解：从左往右单调递减栈）：
    维护一个下标栈，栈内对应的温度从栈底到栈顶单调递减。
    遍历每一天 i：只要当前温度 > 栈顶下标对应的温度，说明「栈顶那天等到了更热的天」，
    弹出栈顶 j 并记录 answer[j] = i - j；重复此过程直到栈顶不小于当前温度，
    然后把 i 入栈。每个下标最多入栈/出栈各一次，因此是 O(n)。

思路对比：
    1) 从右往左单调栈（对照解）：预先按 i..n-1 顺序把下标入栈，遇到更热的天也弹栈。
       与主解本质相同，只是方向相反；主解可以边读边算、缓存更友好，右往左版需要
       先拿到完整数组（本题天然有，两者均可）。实现上用栈存「温度」，直接比较更直观。
    2) 暴力法（基准解）：对每一天向右线性扫描，找到第一个更热的天。
       最坏 O(n^2)（如严格递减序列），仅用于小规模对拍验证。
    3) 跳跃回溯法（非本题实现，供对比思路）：从右往左利用已算好的 answer 跳着找，
       平均效果好但最坏仍是 O(n^2)；单调栈才是严格 O(n)。

复杂度分析（主解）：
    时间 O(n)：每个下标至多入栈一次、出栈一次。
    空间 O(n)：栈最坏存全部下标（温度严格递减时）；输出数组不计入。
"""

from typing import List


def daily_temperatures(temperatures: List[int]) -> List[int]:
    """主解：从左往右单调递减栈。

    栈存「还没等到更热天」的下标；栈底到栈顶对应温度单调递减。
    当前温度高于栈顶对应温度时，连续弹栈并结算等待天数。
    """
    n: int = len(temperatures)
    answer: List[int] = [0] * n
    stack: List[int] = []  # 存下标，对应温度从栈底到栈顶递减
    for i in range(n):
        # 当前天比栈顶那天更热 => 栈顶那天的答案就是距离 i - j
        while stack and temperatures[i] > temperatures[stack[-1]]:
            j = stack.pop()
            answer[j] = i - j
        stack.append(i)  # 当前天入栈，等待之后的更热天
    # 留在栈里的下标后面没有更热天，answer 已初始化为 0，无需处理
    return answer


def daily_temperatures_reverse(temperatures: List[int]) -> List[int]:
    """对照解：从右往左单调栈（栈存温度与最近更热天的距离）。

    对每天 i，先把比它「不热」的天从栈里弹掉（它们不会是 i 的答案），
    此时栈顶（若存在）就是右边第一个更热的天，距离即答案。
    """
    n: int = len(temperatures)
    answer: List[int] = [0] * n
    stack: List[tuple[int, int]] = []  # (温度, 下标)，栈底到栈顶温度递减
    for i in range(n - 1, -1, -1):
        # 弹掉所有不超过当前温度的天：它们不可能是 i 的「更热天」
        while stack and stack[-1][0] <= temperatures[i]:
            stack.pop()
        # 此时栈顶即右边第一个严格更热的天，距离用下标差直接算
        answer[i] = stack[-1][1] - i if stack else 0
        stack.append((temperatures[i], i))
    return answer


def daily_temperatures_brute(temperatures: List[int]) -> List[int]:
    """基准解：暴力线性扫描，O(n^2)，仅用于小规模对拍。"""
    n: int = len(temperatures)
    answer: List[int] = [0] * n
    for i in range(n):
        for j in range(i + 1, n):  # 向右找第一个更热的天
            if temperatures[j] > temperatures[i]:
                answer[i] = j - i
                break
    return answer


if __name__ == "__main__":
    # ---------- 定点用例（含边界情况） ----------
    cases: List[tuple[List[int], List[int]]] = [
        ([73, 74, 75, 71, 69, 72, 76, 73], [1, 1, 4, 2, 1, 1, 0, 0]),  # 官方示例
        ([30, 40, 50, 60], [1, 1, 1, 0]),                              # 严格递增，末位无解
        ([30, 60, 90], [1, 1, 0]),                                     # 大幅递增，末位无解
        ([89, 88, 87, 86], [0, 0, 0, 0]),                              # 严格递减：全 0，栈最坏情形
        ([55], [0]),                                                   # 单元素边界
        ([70, 70, 70], [0, 0, 0]),                                     # 全相等：无「更高」温度
        ([73, 74, 75, 75, 76], [1, 1, 2, 1, 0]),                       # 相等温度须等待下一更高（严格大于）
        ([100, 1, 100, 1, 101], [4, 1, 2, 1, 0]),                      # 忽高忽低，验证结算距离正确
    ]
    all_ok: bool = True
    for idx, (temp_in, expected) in enumerate(cases, 1):
        r1 = daily_temperatures(temp_in)
        r2 = daily_temperatures_reverse(temp_in)
        r3 = daily_temperatures_brute(temp_in)
        ok = (r1 == expected) and (r2 == expected) and (r3 == expected)
        all_ok &= ok
        print(f"用例 {idx}: 输入={temp_in}")
        print(f"  期望={expected}")
        print(f"  单调栈={r1} 右往左栈={r2} 暴力={r3}  ->  {'PASS' if ok else 'FAIL'}")

    # ---------- 随机对拍：主解/对照解 vs 暴力基准 ----------
    import random
    random.seed(20261129)
    mismatches: int = 0
    for _ in range(2000):
        n = random.randint(0, 40)  # 含空数组边界
        arr = [random.randint(20, 45) for _ in range(n)]
        a1 = daily_temperatures(arr)
        a2 = daily_temperatures_reverse(arr)
        a3 = daily_temperatures_brute(arr)
        if not (a1 == a2 == a3):
            mismatches += 1
            print(f"对拍不一致: 输入={arr} 主解={a1} 对照={a2} 暴力={a3}")
    print(f"随机对拍 2000 组: 不一致 {mismatches} 组")
    all_ok &= (mismatches == 0)

    # ---------- 性能小测：10 万天 ----------
    import time
    big = [random.randint(15, 45) for _ in range(100_000)]
    t0 = time.perf_counter()
    daily_temperatures(big)
    t1 = time.perf_counter()
    print(f"n=100000 单调栈耗时: {(t1 - t0) * 1000:.1f} ms（O(n)，暴力同规模需秒级）")

    print("全部通过" if all_ok else "存在失败用例！")

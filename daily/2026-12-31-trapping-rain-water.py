"""LeetCode 42 · 接雨水（Trapping Rain Water）

难度：Hard（经典面试高频题，双指针 / 单调栈代表题型）
标签：数组、双指针、单调栈、前缀和（前后缀最大值）

题目描述：
    给定 n 个非负整数表示每个宽度为 1 的柱子的高度图，计算按此排列的柱子，下雨之后能接多少雨水。
    例：height = [0,1,0,2,1,0,1,3,2,1,2,1] → 6
        height = [4,2,0,3,2,5]           → 9

解题思路（主解：相向双指针）：
    对每个下标 i，其能接到的雨水量 = min(左侧最高柱, 右侧最高柱) - height[i]（小于 0 记 0）。
    若预先算出每个位置的 left_max / right_max，需 O(n) 额外空间。
    双指针的巧妙之处在于「短板决定水位」：
      - 维护左指针 left、右指针 right，以及 left_max、right_max（各自走过区域的最大值）。
      - 当 height[left] < height[right] 时，left_max 一定是当前的全局短板：
        由于右侧至少存在 height[right] > left_max，所以 right_max >= left_max 必然成立，
        left 处的水位可直接由 left_max 确定，贡献 left_max - height[left]，随后 left 右移；
      - 否则对称处理 right 处，贡献 right_max - height[right]，随后 right 左移。
    这样每个下标只被访问一次，且不需要预处理数组。

复杂度分析：
    主解 trap               ：时间 O(n)，空间 O(1)（最优解）。
    单调栈 trap_monotonic_stack：时间 O(n)，空间 O(n)；按「凹槽」横向逐层结算水量。
    前后缀最大值 trap_prefix_suffix：时间 O(n)，空间 O(n)；最贴合公式、最易理解。
    暴力基准 trap_brute_force：时间 O(n²)，空间 O(1)；用于小规模随机对拍校验。

思路对比：
    - 前后缀最大值：直觉上直接套用公式，两次预扫描 + 一次求和，适合先写出正确版本。
    - 单调栈：栈中保存尚未找到右侧更高柱的下标且高度单调递减；遇到更高柱时，
      不断弹出栈顶并以其为「凹槽底」，左右两边较高者为挡板，按高度差 × 宽度横向累计水量。
      适合求解「以某柱为底的最大矩形」这类变式（如 LC 84 柱状图最大矩形）。
    - 双指针：把「二维的前后缀表」压缩成两个随指针滚动的标量，是空间最优解；
      正确性核心是每次只结算当前较小一侧的短板，被结算的一侧水位已确定不会再变。
"""

from __future__ import annotations

import random
from typing import Sequence


def trap(height: Sequence[int]) -> int:
    """相向双指针计算接雨水总量，时间 O(n)、空间 O(1)。"""
    if any(h < 0 for h in height):
        raise ValueError("柱子高度必须为非负整数")

    left, right = 0, len(height) - 1
    left_max = right_max = 0
    water = 0

    while left < right:
        # 较小一侧决定当前水位：若左侧柱更矮，则左侧最大值 <= 右侧最大值，left 处水位已确定
        if height[left] < height[right]:
            if height[left] >= left_max:
                left_max = height[left]  # 自己就是新的左挡板，接不到水
            else:
                water += left_max - height[left]
            left += 1
        else:
            if height[right] >= right_max:
                right_max = height[right]
            else:
                water += right_max - height[right]
            right -= 1

    return water


def trap_monotonic_stack(height: Sequence[int]) -> int:
    """单调递减栈（存下标），按凹槽横向结算，时间 O(n)、空间 O(n)。"""
    stack: list[int] = []
    water = 0

    for i, h in enumerate(height):
        # 当前柱高于栈顶，说明栈顶柱子右侧找到了更高的挡板，凹槽可以结算
        while stack and h > height[stack[-1]]:
            bottom = stack.pop()
            if not stack:
                break  # 凹槽左侧没有挡板，无法蓄水
            boundary_height = min(height[stack[-1]], h)
            width = i - stack[-1] - 1
            water += (boundary_height - height[bottom]) * width
        stack.append(i)

    return water


def trap_prefix_suffix(height: Sequence[int]) -> int:
    """前缀最大值 + 后缀最大值，直接套用接水公式，时间 O(n)、空间 O(n)。"""
    n = len(height)
    if n < 3:
        return 0

    left_max = [0] * n
    right_max = [0] * n
    left_max[0] = height[0]
    right_max[-1] = height[-1]

    for i in range(1, n):
        left_max[i] = max(left_max[i - 1], height[i])
    for i in range(n - 2, -1, -1):
        right_max[i] = max(right_max[i + 1], height[i])

    return sum(min(left_max[i], right_max[i]) - height[i] for i in range(n))


def trap_brute_force(height: Sequence[int]) -> int:
    """暴力基准：逐个下标向左右扫描最高柱，时间 O(n²)、空间 O(1)。"""
    n = len(height)
    water = 0
    for i in range(1, n - 1):
        left_max = max(height[:i])
        right_max = max(height[i + 1:])
        water += max(0, min(left_max, right_max) - height[i])
    return water


def _check_all(height: Sequence[int], expected: int | None = None) -> int:
    """用四种实现互相校验；expected 为 None 时不检查具体值，只检查一致性。"""
    actual = trap(height)
    others = (
        trap_monotonic_stack(height),
        trap_prefix_suffix(height),
        trap_brute_force(height),
    )
    assert all(v == actual for v in others), f"实现不一致: {height} -> {actual}, {others}"
    if expected is not None:
        assert actual == expected, f"期望 {expected}，实际 {actual}，输入 {list(height)}"
    return actual


if __name__ == "__main__":
    cases: list[tuple[list[int], int]] = [
        # 官方示例一：经典凹槽，答案为 6
        ([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1], 6),
        # 官方示例二：答案为 9
        ([4, 2, 0, 3, 2, 5], 9),
        # 边界：空数组、不足三根柱子
        ([], 0),
        ([2, 1], 0),
        # 边界：等高、严格递减、严格递增都无法蓄水
        ([3, 3, 3, 3], 0),
        ([5, 4, 3, 2, 1], 0),
        ([1, 2, 3, 4, 5], 0),
        # 简单盆地与双凹槽
        ([3, 0, 3], 3),
        ([2, 0, 2, 0, 2], 4),
    ]
    for heights, expected in cases:
        got = _check_all(heights, expected)
        print(f"height={heights} -> {got}（期望 {expected}）OK")

    # 负高度非法输入校验
    try:
        trap([1, -1, 2])
    except ValueError as exc:
        print(f"负高度校验 OK: {exc}")

    # 随机小规模对拍：四种实现结果必须完全一致
    rng = random.Random(20261231)
    for _ in range(2000):
        sample = [rng.randint(0, 12) for _ in range(rng.randint(0, 30))]
        _check_all(sample)
    print("2000 组随机对拍：四种实现全部一致 OK")

    # 规模性能测试（主解与单调栈都是线性时间）
    import time

    large = [rng.randint(0, 1000) for _ in range(200_000)]
    t0 = time.perf_counter()
    r1 = trap(large)
    t1 = time.perf_counter()
    r2 = trap_monotonic_stack(large)
    t2 = time.perf_counter()
    assert r1 == r2
    print(f"n=200000：双指针 {(t1 - t0) * 1000:.1f}ms，单调栈 {(t2 - t1) * 1000:.1f}ms，水量={r1}")

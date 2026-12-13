"""LeetCode 56. 合并区间（Merge Intervals）

难度：中等
标签：数组、排序、贪心

题目描述：
    给定一个区间集合 intervals，其中单个区间为 [start, end]。
    请合并所有重叠的区间，并返回一个不重叠的区间数组，结果覆盖输入中的全部区间。
    两个区间 [a, b] 与 [c, d] 在 b >= c 且 d >= a 时重叠（端点相接也算重叠）。
    结果中的区间按起始位置升序排列。

解题思路：
    1. 按区间起点升序排序，起点相同时按终点升序排列。
    2. 依次考察每个区间，维护结果数组最后一个区间：
       - 若当前区间起点大于结果末区间的终点，则不重叠，直接追加；
       - 否则发生重叠，把结果末区间的终点更新为两者终点的较大值。
    排序后，当前区间只需与结果末尾比较：更早的区间若还能与当前区间重叠，
    它们必然已经与结果末尾合并，因此无需回头检查。

时间与空间复杂度：
    主实现 merge_intervals 时间 O(n log n)，空间 O(n)（排序与结果数组）。
    若只计算额外空间而不计结果，排序开销为 O(n)。

思路对比：
    1. 排序后一次扫描（本实现）：O(n log n)，是最直接的通用解法。
    2. 按起点排序 + 按终点降序插入链表：同样 O(n log n)，但指针操作更复杂。
    3. 不断扫描所有区间并合并任意重叠对，直到不变：最坏 O(n^3)，仅适合暴力对照。
    贪心的正确性在于：排序后重叠关系具有连续性，合并不会漏掉后续仍与已合并区间相交的区间。
"""

from collections.abc import Iterable


Interval = tuple[int, int]


def _validate_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """复制输入并检查每个区间是否满足 start <= end。"""
    result: list[Interval] = []
    for interval in intervals:
        start, end = interval
        if start > end:
            raise ValueError(f"非法区间：{interval}，起点不能大于终点")
        result.append((start, end))
    return result


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """合并所有重叠区间，返回按起点升序排列的新列表，不修改输入。"""
    ordered = sorted(_validate_intervals(intervals), key=lambda item: (item[0], item[1]))
    if not ordered:
        return []

    merged: list[Interval] = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start > last_end:
            # 与最后一个已合并区间也不重叠，开始一个新的合并段。
            merged.append((start, end))
        else:
            # 相交或端点相接：扩展末区间终点，起点保持不变。
            merged[-1] = (last_start, max(last_end, end))
    return merged


def merge_intervals_brute_force(intervals: Iterable[Interval]) -> list[Interval]:
    """O(n^3) 暴力基准：反复寻找一对重叠区间并合并，直到不再变化。"""
    remaining = sorted(_validate_intervals(intervals))
    while True:
        combined = False
        for i in range(len(remaining)):
            for j in range(i + 1, len(remaining)):
                a_start, a_end = remaining[i]
                b_start, b_end = remaining[j]
                if a_start <= b_end and b_start <= a_end:
                    # 用新区间替换两对端，再从头扫描，直到完全不存在重叠对。
                    remaining = [
                        interval
                        for index, interval in enumerate(remaining)
                        if index not in (i, j)
                    ]
                    remaining.append((min(a_start, b_start), max(a_end, b_end)))
                    combined = True
                    break
            if combined:
                break
        if not combined:
            return sorted(remaining)


def run_tests() -> None:
    """运行边界用例、非法输入校验，以及随机数据下的贪心/暴力对拍。"""
    import random

    cases: list[tuple[list[Interval], list[Interval]]] = [
        ([], []),                                      # 空输入
        ([(1, 3)], [(1, 3)]),                          # 单区间
        ([(1, 4), (4, 5)], [(1, 5)]),                  # 端点相接也算重叠
        ([(1, 3), (2, 6), (8, 10), (15, 18)],
         [(1, 6), (8, 10), (15, 18)]),                 # 官方示例
        ([(1, 4), (0, 2), (3, 5)], [(0, 5)]),          # 完全包含与链式重叠
        ([(2, 3), (1, 9), (5, 7)], [(1, 9)]),          # 小区间被大区间吞并
        ([(5, 5), (1, 2), (3, 3), (3, 4)],
         [(1, 2), (3, 4), (5, 5)]),                    # 零长度区间、互不相交
        ([(-5, -1), (-3, 0), (10, 10)],
         [(-5, 0), (10, 10)]),                         # 负坐标
    ]

    for index, (intervals, expected) in enumerate(cases, start=1):
        original = list(intervals)
        actual = merge_intervals(intervals)
        assert actual == expected, f"用例 {index} 失败：{actual} != {expected}"
        assert merge_intervals_brute_force(intervals) == expected
        assert intervals == original, f"用例 {index} 意外修改了输入"
    print(f"定点用例：{len(cases)}/{len(cases)} 通过")

    try:
        merge_intervals([(3, 1)])
    except ValueError:
        print("非法区间校验：通过")
    else:
        raise AssertionError("非法区间应抛出 ValueError")

    rng = random.Random(20261213)
    for _ in range(2000):
        intervals = [
            (start := rng.randint(-20, 20), start + rng.randint(0, 12))
            for _ in range(rng.randint(0, 20))
        ]
        greedy_result = merge_intervals(intervals)
        brute_result = merge_intervals_brute_force(intervals)
        assert greedy_result == brute_result, (intervals, greedy_result, brute_result)
        for index in range(1, len(greedy_result)):
            assert greedy_result[index - 1][1] < greedy_result[index][0]
    print("随机对拍：2000/2000 通过（贪心结果与暴力基准一致）")


if __name__ == "__main__":
    run_tests()

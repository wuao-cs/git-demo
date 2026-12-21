"""LeetCode 347. 前 K 个高频元素（Medium）

标签：数组、哈希表、堆、分桶、快速选择
题目描述：
    给定整数数组 nums 和整数 k，请返回其中出现频率前 k 高的元素。
    你可以按任意顺序返回答案。题目保证 k 合法且答案唯一。

解题思路：
    1. 主解（计数 + 分桶）：先用哈希表统计频率，再把相同频率的数字放进对应桶。
       频率范围只有 1..n，从高频桶向低频桶扫描，凑满 k 个即可，避免排序。
    2. 对照（计数 + 小顶堆）：维护大小 k 的堆，堆顶是当前候选中的最低频率。
       遍历其余元素，频率更高才替换堆顶；最后按频率降序输出。
    3. 基准（计数 + 排序）：直接按频率降序排序，实现最直观，作为对拍基准。

    本题 k 合法（1 <= k <= 不同数字的数量），函数本身也做防御性校验。

复杂度分析：
    主解：时间 O(n)，空间 O(n)（哈希表、桶和答案）。
    堆解：时间 O(n log k)，空间 O(n)（含哈希表；堆本身 O(k)）。
    排序：时间 O(n log n)，空间 O(n)。
    题目允许并列频率任选；实现输出按频率降序，并列元素的具体顺序不保证。
    分桶法在 k 很小时通常也很快；堆解在建堆前可对较大 n 用小顶堆控制堆大小。

思路对比：
    计数是共同前提，三者仅在选择高频元素的策略上不同。分桶利用频率不超过 n
    取得线性时间；小顶堆只保留 k 个候选，适合流式场景（此实现仍先完成计数）；
    排序代码最短，但时间稍差。LeetCode 的常规期望是 O(n) 主解。
"""

from collections import Counter
from heapq import heappush, heapreplace


def top_k_frequent(nums: list[int], k: int) -> list[int]:
    """计数 + 分桶，返回按频率降序排列的前 k 个高频元素。"""
    n = len(nums)
    if not 1 <= k <= n:
        raise ValueError("k 必须在 1 到数组长度之间")
    if k > len(set(nums)):
        raise ValueError("k 不能超过不同数字的数量")

    frequency: dict[int, int] = Counter(nums)
    buckets: list[list[int]] = [[] for _ in range(n + 1)]
    for value, count in frequency.items():
        buckets[count].append(value)

    result: list[int] = []
    # 频率越高桶下标越大，因此倒序收集即可保证结果按频率降序。
    for count in range(n, 0, -1):
        for value in buckets[count]:
            result.append(value)
            if len(result) == k:
                return result
    raise AssertionError("合法输入下不可能提前耗尽桶")


def top_k_frequent_heap(nums: list[int], k: int) -> list[int]:
    """对照解：大小 k 的小顶堆，堆元素为 (频率, 数字)，均摊 O(n log k)。"""
    if not 1 <= k <= len(nums):
        raise ValueError("k 必须在 1 到数组长度之间")
    if k > len(set(nums)):
        raise ValueError("k 不能超过不同数字的数量")

    heap: list[tuple[int, int]] = []
    for value, count in Counter(nums).items():
        if len(heap) < k:
            heappush(heap, (count, value))
        elif count > heap[0][0]:
            # 只有频率严格更大才替换；并列频率按题意可以任选。
            heapreplace(heap, (count, value))
    return [value for _, value in sorted(heap, reverse=True)]


def top_k_frequent_sort(nums: list[int], k: int) -> list[int]:
    """基准解：按频率降序排序，便于验证其他实现。"""
    if not 1 <= k <= len(nums):
        raise ValueError("k 必须在 1 到数组长度之间")
    if k > len(set(nums)):
        raise ValueError("k 不能超过不同数字的数量")
    ordered = sorted(Counter(nums).items(), key=lambda item: item[1], reverse=True)
    return [value for value, _ in ordered[:k]]


if __name__ == "__main__":
    cases: list[tuple[list[int], int, list[int]]] = [
        ([1, 1, 1, 2, 2, 3], 2, [1, 2]),       # 官方示例
        ([1], 1, [1]),                          # 单元素
        ([4, 4, 4, 4], 1, [4]),                  # 所有数字相同
        ([1, 2, 3, 4], 4, [1, 2, 3, 4]),         # 全部并列，顺序任意
        ([-1, -1, -1, 2, 2, 4, 4, 4, 3], 2, [-1, 4]),  # 负数
        ([7, 7, 8, 8, 9], 3, [7, 8, 9]),         # k 包含全部不同数字，顺序任意
        ([0, -2, 10, -2, 0, -2, 10, 10, 7], 2, [-2, 10]),  # 负数与零
    ]
    implementations = [top_k_frequent, top_k_frequent_heap, top_k_frequent_sort]
    for index, (nums, k, expected) in enumerate(cases, 1):
        for implementation in implementations:
            actual = implementation(nums, k)
            assert len(actual) == k and len(set(actual)) == k
            # 同频候选顺序任意，但不同频率的入选集合必须一致。
            assert set(actual) == set(expected), (implementation.__name__, nums, k, actual, expected)
        print(f"用例 {index} 通过: nums={nums}, k={k}, result={top_k_frequent(nums, k)}")

    # 非法 k 应明确报错，而不是返回不完整答案。
    for implementation in implementations:
        for nums, k in [([], 1), ([1], 0), ([1], 2), ([1, 1, 2], 3)]:
            try:
                implementation(nums, k)
            except ValueError:
                pass
            else:
                raise AssertionError(f"{implementation.__name__} 未拒绝非法 k={k}")
    print("全部 7 组用例、3 种实现及非法输入校验通过。")

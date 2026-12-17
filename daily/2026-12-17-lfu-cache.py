"""LeetCode 460. LFU 缓存（LFU Cache）

难度：困难（设计题）
标签：设计、哈希表、双向链表、 OrderedDict
题目描述：
设计并实现最不经常使用（LFU）缓存数据结构。它支持 get 与 put：
- get(key)：若 key 存在，返回对应 value，并将该键的使用频率加 1；否则返回 -1。
- put(key, value)：写入或更新键值。新键超过容量时，在写入前淘汰频率最小的键；
  若多个键频率相同，则淘汰其中最久未使用的键。更新已有键同样使其频率加 1。
- 容量为 0 时不存储任何键；get、put 的平均时间复杂度都要求 O(1)。

解题思路：
1. 用 key -> [value, frequency] 的哈希表实现 O(1) 定位。
2. 用 frequency -> OrderedDict(key -> None) 保存每个频率的键，OrderedDict 的头部
   就是该频率下最久未使用的键；同频率 put 新键时自然追加到尾部。
3. 用 min_frequency 记录全局最小频率。get / put 命中时把键从旧频率桶移动到
  新频率桶；旧桶变空且它正好是最小频率时，min_frequency 加 1。
4. 淘汰时只取 min_frequency 桶的第一个键，因此无需扫描全部缓存。
5. 所有键的频率严格递增或新键从 1 开始，故最小频率每次最多增加 1。

思路对比：
- 扫描全部键找最小值：直观但 get / put 退化为 O(n)。
- 有序容器按 (frequency, 时间戳) 全局排序：需要自定义比较或平衡树，实现更重。
- 频率桶 + 每桶有序键：将查找最小值降为 O(1)，是本实现采用的结构。

复杂度分析（n 为缓存容量）：
- get / put：平均时间复杂度 O(1)，空间复杂度 O(n)。
- 最坏情况下单次操作涉及常数个桶，仍为 O(1)；哈希表理论最坏为 O(n)。
"""

from collections import OrderedDict
from typing import Dict


class LFUCache:
    """频率分桶的 LFU 缓存；每个桶内按最近使用顺序排列。"""

    def __init__(self, capacity: int) -> None:
        if capacity < 0:
            raise ValueError("capacity 不能为负数")
        self.capacity = capacity
        # 同时保存值和频率，避免另开一张频率表。
        self._values: Dict[int, list[int]] = {}
        # 频率 -> 有序键集合；OrderedDict 头部是同频率最久未使用的键。
        self._buckets: Dict[int, OrderedDict[int, None]] = {}
        self._min_frequency = 0

    def _insert(self, key: int, value: int) -> None:
        """新键总是以频率 1 加入，并成为当前最小频率。"""
        self._values[key] = [value, 1]
        self._buckets.setdefault(1, OrderedDict())[key] = None
        self._min_frequency = 1

    def _touch(self, key: int) -> None:
        """把命中键从旧频率桶移到下一频率桶，保持桶内 LRU 顺序。"""
        value, old_frequency = self._values[key]
        old_bucket = self._buckets[old_frequency]
        del old_bucket[key]

        # 只有空桶恰好是最小频率时才需要推进；例如桶 1 未空时不能跳到 2。
        if not old_bucket:
            del self._buckets[old_frequency]
            if self._min_frequency == old_frequency:
                self._min_frequency = old_frequency + 1

        new_frequency = old_frequency + 1
        self._buckets.setdefault(new_frequency, OrderedDict())[key] = None
        self._values[key] = [value, new_frequency]

    def get(self, key: int) -> int:
        """命中则返回值并把频率加 1；未命中返回 -1。"""
        if key not in self._values:
            return -1
        self._touch(key)
        return self._values[key][0]

    def put(self, key: int, value: int) -> None:
        """写入或更新键值；超容量时先淘汰当前 LFU 键。"""
        if self.capacity == 0:
            return
        if key in self._values:
            self._values[key][0] = value
            self._touch(key)
            return

        if len(self._values) >= self.capacity:
            # popitem(last=False) 移除并返回桶头部，即同频率最久未使用的键。
            oldest_key, _ = self._buckets[self._min_frequency].popitem(last=False)
            del self._values[oldest_key]
            if not self._buckets[self._min_frequency]:
                del self._buckets[self._min_frequency]

        self._insert(key, value)


if __name__ == "__main__":
    # 每个用例包含：操作序列、预期返回序列、预期最终缓存内容。
    cases = [
        (
            "官方示例：更新旧键与同频淘汰",
            [("put", 1, 1), ("put", 2, 2), ("get", 1), ("put", 3, 3),
             ("get", 2), ("get", 3), ("put", 4, 4), ("get", 1), ("get", 3), ("get", 4)],
            [None, None, 1, None, -1, 3, None, -1, 3, 4],
            {3: [3, 3], 4: [4, 2]},
        ),
        (
            "容量为零",
            [("put", 1, 10), ("get", 1)],
            [None, -1],
            {},
        ),
        (
            "容量为一与更新值",
            [("put", 1, 10), ("put", 2, 20), ("get", 1), ("put", 2, 22),
             ("get", 2), ("put", 3, 30), ("get", 2)],
            [None, None, -1, None, 22, None, -1],
            {3: [30, 1]},
        ),
        (
            "频率优先于最近使用",
            [("put", 1, 1), ("put", 2, 2), ("get", 2), ("get", 1), ("get", 2),
             ("put", 3, 3), ("get", 1)],
            [None, None, 2, 1, 2, None, -1],
            {2: [2, 3], 3: [3, 1]},
        ),
        (
            "同频率按最久未使用淘汰",
            [("put", 1, 1), ("put", 2, 2), ("get", 1), ("put", 3, 3),
             ("get", 2), ("get", 1)],
            [None, None, 1, None, -1, 1],
            {1: [1, 3], 3: [3, 1]},
        ),
        (
            "高频键保留且最小频率正确回退",
            [("put", 1, 1), ("put", 2, 2), ("get", 1), ("get", 1), ("put", 3, 3),
             ("get", 2), ("get", 3), ("put", 4, 4), ("get", 1)],
            [None, None, 1, 1, None, -1, 3, None, 1],
            {1: [1, 4], 4: [4, 1]},
        ),
    ]

    for name, operations, expected_results, expected_cache in cases:
        cache = LFUCache(2 if name != "容量为零" and name != "容量为一与更新值" else
                         (0 if name == "容量为零" else 1))
        actual_results = []
        for operation in operations:
            if operation[0] == "put":
                cache.put(operation[1], operation[2])
                actual_results.append(None)
            else:
                actual_results.append(cache.get(operation[1]))
        assert actual_results == expected_results, (name, actual_results, expected_results)
        assert cache._values == expected_cache, (name, cache._values, expected_cache)
        print(f"PASS {name}: {actual_results}")

    try:
        LFUCache(-1)
    except ValueError:
        print("PASS 负容量校验")
    else:
        raise AssertionError("负容量应抛出 ValueError")

    print("全部用例通过")

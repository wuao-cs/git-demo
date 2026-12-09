"""LeetCode 146 · LRU 缓存（LRU Cache）

难度：Medium
标签：设计 / 哈希表 / 双向链表 / 有序字典

题目描述
--------
设计并实现一个满足 LRU（最近最少使用）淘汰约束的数据结构。
- LRUCache(capacity)：以容量 capacity 初始化缓存。
- get(key)：key 存在则返回对应值，否则返回 -1。
- put(key, value)：key 存在则改值；不存在则插入；插入后超出容量时逐出最久未使用的 key。
要求 get 与 put 的平均时间复杂度均为 O(1)。

解题思路
--------
「快速查找」交给哈希表，「快速调整顺序」交给双向链表：
- 哈希表 key -> 链表节点，O(1) 定位。
- 双向链表维护访问时序：头部为最近使用（MRU），尾部为最久未使用（LRU）。
- 哨兵头/尾节点（dummy head / dummy tail）消除判空分支，指针操作统一。
- get 命中后把节点搬到链表头，未命中返回 -1（未命中不改变时序）。
- put 已存在则改值并搬到头；不存在则新建节点插到头并登记哈希，超容量时
  删除尾节点并同步从哈希中移除。
所有指针改接都是常数次，故 get/put 均为 O(1)。

时间与空间复杂度
----------------
- get / put：O(1) 平均时间（一次哈希查找 + 常数次指针改接）。
- 空间：O(capacity)，哈希表与链表各存至多 capacity 个节点。

思路对比
--------
1. 哈希表 + 双向链表（本文件主解）：严格 O(1)，面试标准答案；代价是要自己维护指针。
2. collections.OrderedDict（标准库对照解）：底层同样是哈希 + 双向链表，
   move_to_end / popitem(last=False) 已封装好，代码最短且同为 O(1)；
   用它对拍可验证主解指针操作的正确性。
3. 普通 list 计时序（暴力基准）：get/put 都需线性扫描并搬移元素，O(n)，
   仅用于小数据对拍，不能作为正式实现。

关键取舍：不能用「单向链表 + 尾指针」做到 O(1) 删除——删除节点需要前驱信息，
必须用双向链表；也不能用「数组 + 时间戳」做 O(1) 逐出——找最小时间戳仍是 O(n)。
"""

from collections import OrderedDict
from typing import Dict, List, Optional


class _Node:
    """双向链表节点；key 用于淘汰时从哈希表反查删除。"""

    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key: int = 0, value: int = 0) -> None:
        self.key: int = key
        self.value: int = value
        self.prev: Optional[_Node] = None
        self.next: Optional[_Node] = None


class LRUCache:
    """主解：哈希表 + 带哨兵的双向链表，get/put 均 O(1)。"""

    def __init__(self, capacity: int) -> None:
        if capacity < 0:
            raise ValueError("capacity 不能为负数")
        self._capacity: int = capacity
        self._size: int = 0
        self._nodes: Dict[int, _Node] = {}
        # 哨兵头尾：head.next 是 MRU，tail.prev 是 LRU
        self._head: _Node = _Node()
        self._tail: _Node = _Node()
        self._head.next = self._tail
        self._tail.prev = self._head

    def _detach(self, node: _Node) -> None:
        """把节点从链表中摘下（不改动哈希表）。"""
        assert node.prev is not None and node.next is not None
        node.prev.next = node.next
        node.next.prev = node.prev

    def _attach_to_head(self, node: _Node) -> None:
        """把节点插到哨兵头之后，即标记为最近使用。"""
        first = self._head.next
        assert first is not None
        node.prev = self._head
        node.next = first
        self._head.next = node
        first.prev = node

    def _touch(self, node: _Node) -> None:
        """已将节点置为 MRU：先摘再插。"""
        self._detach(node)
        self._attach_to_head(node)

    def _evict_lru(self) -> int:
        """淘汰尾部 LRU 节点，返回其 key。"""
        lru = self._tail.prev
        assert lru is not None and lru is not self._head
        self._detach(lru)
        return lru.key

    def get(self, key: int) -> int:
        node = self._nodes.get(key)
        if node is None:
            return -1  # 未命中不改变访问时序
        self._touch(node)
        return node.value

    def put(self, key: int, value: int) -> None:
        node = self._nodes.get(key)
        if node is not None:
            node.value = value
            self._touch(node)  # 改值也算一次访问
            return
        new_node = _Node(key, value)
        self._nodes[key] = new_node
        self._attach_to_head(new_node)
        self._size += 1
        if self._size > self._capacity:
            evicted_key = self._evict_lru()
            del self._nodes[evicted_key]
            self._size -= 1


class LRUCacheOrderedDict:
    """对照解：标准库 OrderedDict，代码最短，同为 O(1)，用于对拍。"""

    def __init__(self, capacity: int) -> None:
        if capacity < 0:
            raise ValueError("capacity 不能为负数")
        self._capacity: int = capacity
        self._data: "OrderedDict[int, int]" = OrderedDict()

    def get(self, key: int) -> int:
        if key not in self._data:
            return -1
        self._data.move_to_end(key)  # 命中后置为最近使用
        return self._data[key]

    def put(self, key: int, value: int) -> None:
        if key in self._data:
            self._data.move_to_end(key)  # 已存在：改值并刷新时序
        self._data[key] = value
        if len(self._data) > self._capacity:
            self._data.popitem(last=False)  # 淘汰最久未使用（头部）


class LRUCacheList:
    """暴力基准：list 的头部表示 MRU，尾部表示 LRU，get/put 均为 O(n)。"""

    def __init__(self, capacity: int) -> None:
        if capacity < 0:
            raise ValueError("capacity 不能为负数")
        self._capacity: int = capacity
        self._data: List[List[int]] = []  # 每项为 [key, value]

    def get(self, key: int) -> int:
        for i, pair in enumerate(self._data):
            if pair[0] == key:
                self._data.insert(0, self._data.pop(i))  # 搬到头部
                return pair[1]
        return -1

    def put(self, key: int, value: int) -> None:
        for i, pair in enumerate(self._data):
            if pair[0] == key:
                pair[1] = value
                self._data.insert(0, self._data.pop(i))
                return
        self._data.insert(0, [key, value])
        if len(self._data) > self._capacity:
            self._data.pop()  # 尾部即 LRU


def _run_trace(cache_cls, capacity: int, operations) -> List[Optional[int]]:
    """按顺序执行操作，返回每次 get 的结果（put 记为 None）。"""
    cache = cache_cls(capacity)
    trace: List[Optional[int]] = []
    for op in operations:
        if op[0] == "get":
            trace.append(cache.get(op[1]))
        else:
            cache.put(op[1], op[2])
            trace.append(None)
    return trace


if __name__ == "__main__":
    import random
    import time

    all_ok = True

    def check(name: str, expected, actual) -> None:
        global all_ok
        ok = expected == actual
        all_ok = all_ok and ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: expected={expected}, actual={actual}")

    # 三条定点用例（含容量 0、单容量、改值刷新时序、未命中不改变时序等边界）
    cases = [
        (
            "官方样例 capacity=2",
            2,
            [
                ("put", 1, 1), ("put", 2, 2), ("get", 1, None),
                ("put", 3, 3), ("get", 2, None), ("get", 3, None),
            ],
            [None, None, 1, None, -1, 3],
        ),
        (
            "capacity=1 反复覆盖",
            1,
            [
                ("put", 1, 1), ("get", 1, None), ("put", 2, 2),
                ("get", 1, None), ("get", 2, None),
            ],
            [None, 1, None, -1, 2],
        ),
        (
            "capacity=0 边界",
            0,
            [("put", 1, 1), ("get", 1, None), ("put", 2, 2), ("get", 2, None)],
            [None, -1, None, -1],
        ),
        (
            "put 已存在的 key 会刷新时序",
            2,
            [
                ("put", 1, 1), ("put", 2, 2), ("put", 1, 10),
                ("put", 3, 3), ("get", 2, None), ("get", 1, None), ("get", 3, None),
            ],
            [None, None, None, None, -1, 10, 3],
        ),
        (
            "get 未命中不改变 LRU 顺序",
            2,
            [
                ("put", 1, 1), ("put", 2, 2), ("get", 3, None),
                ("put", 3, 3), ("get", 1, None), ("get", 2, None), ("get", 3, None),
            ],
            [None, None, -1, None, -1, 2, 3],
        ),
        (
            "容量大于写入量（无淘汰）",
            5,
            [
                ("put", 1, 10), ("put", 2, 20), ("get", 1, None),
                ("get", 2, None), ("get", 9, None),
            ],
            [None, None, 10, 20, -1],
        ),
    ]

    for name, capacity, ops, expected in cases:
        for cls in (LRUCache, LRUCacheOrderedDict, LRUCacheList):
            check(f"{name} / {cls.__name__}", expected, _run_trace(cls, capacity, ops))

    # 随机对拍：三种实现结果必须完全一致
    rng = random.Random(20261209)
    for trial in range(2000):
        capacity = rng.randint(0, 6)
        ops = []
        for _ in range(40):
            key = rng.randint(0, 9)
            if rng.random() < 0.5:
                ops.append(("get", key))
            else:
                ops.append(("put", key, rng.randint(0, 999)))
        expected = _run_trace(LRUCacheList, capacity, ops)
        a = _run_trace(LRUCache, capacity, ops)
        b = _run_trace(LRUCacheOrderedDict, capacity, ops)
        if not (a == b == expected):
            all_ok = False
            print(f"[FAIL] 随机对拍 trial={trial}: 三实现不一致")
            break
    else:
        print("[PASS] 随机对拍 2000 组 × 3 实现结果一致")

    # 非法容量校验
    for cls in (LRUCache, LRUCacheOrderedDict, LRUCacheList):
        try:
            cls(-1)
            all_ok = False
            print(f"[FAIL] {cls.__name__} 未拒绝负容量")
        except ValueError:
            print(f"[PASS] {cls.__name__} 正确拒绝负容量")

    # 性能抽查：主解 20 万次写 + 20 万次读
    perf_cache = LRUCache(1000)
    t0 = time.perf_counter()
    for i in range(200_000):
        perf_cache.put(i, i)
    for i in range(200_000):
        perf_cache.get(i)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    print(f"[INFO] 主解 20 万 put + 20 万 get 耗时 {elapsed_ms:.1f} ms")

    print("=== 全部通过 ===" if all_ok else "=== 存在失败用例 ===")

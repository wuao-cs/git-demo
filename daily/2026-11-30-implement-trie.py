"""LC 208. 实现 Trie (前缀树) — Implement Trie (Prefix Tree)

难度：中等
标签：设计 | 字典树 Trie | 哈希表 | 字符串

题目描述：
Trie（发音类似 "try"）或者说 前缀树 是一种树形数据结构，用于高效地存储和检索
字符串数据集中的键。这一数据结构有相当多的应用情景，例如自动补全和拼写检查。

请你实现 Trie 类：
  - Trie() 初始化前缀树对象。
  - void insert(String word) 向前缀树中插入字符串 word。
  - boolean search(String word) 如果字符串 word 在前缀树中，返回 true
    （即，在检索之前已经插入）；否则，返回 false。
  - boolean startsWith(String prefix) 如果之前已经插入的字符串 word 的
    前缀之一为 prefix，返回 true；否则，返回 false。

示例：
  输入
    ["Trie", "insert", "search", "search", "startsWith",
     "insert", "search"]
    [[], ["apple"], ["apple"], ["app"], ["app"], ["app"], ["app"]]
  输出
    [null, null, true, false, true, null, true]

解题思路：
前缀树是一棵多叉树，每条边代表一个字符，从根到某个标记节点的路径拼接成一个
完整单词。核心是每个节点维护两样东西：
  1) children —— 子节点映射（字符 -> 子节点）；
  2) is_end   —— 该节点是否是某个完整单词的结尾。
insert 沿着已有边逐字符下探，缺边就新建；search 与 startsWith 走同样的
下探逻辑，区别只在于最后一步：search 必须额外检查 is_end，startsWith
只要节点存在即可。

时间与空间复杂度（设单词最大长度为 L，已插入字符总长度为 S）：
  - insert / search / startsWith 均为 O(L) 时间，与已存储的单词数无关；
  - 空间最坏 O(S * Σ)，Σ 为字符集大小（哈希实现按需分配，实际近似 O(S)；
    数组实现每节点固定 26 槽，最坏 26*S）。

思路对比：
  1) dict 哈希子节点（本文件主解）：节点按需创建，支持任意字符集，
     空间系数小；单个字符查找是哈希 O(1)，常数略大于数组直接下标。
  2) 固定 26 长度数组子节点（本文件对照解）：下标访问常数更小、缓存友好，
     但每个节点都要付出 26 个指针的内存（常见节点远不满），且被限定在
     小写字母集。适合字符集小且固定的竞赛/嵌入式场景。
  3) 另一种常见做法是把整个单词集合放进一个 set，search 是 O(1) 哈希，
     但 startsWith 只能退化为 O(S * L) 的全量扫描，前缀场景完全不达标，
     这正是前缀树存在的意义。
"""

from typing import Optional


class TrieNode:
    """哈希版节点：children 按需分配，is_end 标记单词结尾。"""

    __slots__ = ("children", "is_end")  # 固定属性槽，省内存也防手误

    def __init__(self) -> None:
        self.children: dict[str, "TrieNode"] = {}
        self.is_end: bool = False


class Trie:
    """LC 208 主解：dict 哈希子节点的前缀树。"""

    def __init__(self) -> None:
        self.root = TrieNode()

    def insert(self, word: str) -> None:
        """沿已有边逐字符下探，缺边新建；时间 O(L)。"""
        node = self.root
        for ch in word:
            if ch not in node.children:      # 缺这条边就挂一个新节点
                node.children[ch] = TrieNode()
            node = node.children[ch]
        node.is_end = True                   # 只有走到头才标记完整单词

    def _walk(self, s: str) -> Optional[TrieNode]:
        """公共下探逻辑：返回 s 走到的节点，走不通返回 None。"""
        node = self.root
        for ch in s:
            if ch not in node.children:      # 中途断边，直接失败
                return None
            node = node.children[ch]
        return node

    def search(self, word: str) -> bool:
        """完整单词存在（节点可达且 is_end）；时间 O(L)。"""
        node = self._walk(word)
        return node is not None and node.is_end

    def startsWith(self, prefix: str) -> bool:
        """前缀存在（节点可达即可，不要求 is_end）；时间 O(L)。"""
        return self._walk(prefix) is not None


class TrieNodeArray:
    """对照解节点：固定 26 槽子节点，仅支持小写字母。"""

    __slots__ = ("children", "is_end")

    def __init__(self) -> None:
        self.children: list[Optional["TrieNodeArray"]] = [None] * 26
        self.is_end: bool = False


class TrieArray:
    """对照解：26 槽数组子节点的前缀树，思路同主解，仅换存储结构。"""

    def __init__(self) -> None:
        self.root = TrieNodeArray()

    def insert(self, word: str) -> None:
        node = self.root
        for ch in word:
            idx = ord(ch) - ord("a")         # 'a'..'z' 映射到 0..25
            if node.children[idx] is None:
                node.children[idx] = TrieNodeArray()
            node = node.children[idx]
        node.is_end = True

    def _walk(self, s: str) -> Optional[TrieNodeArray]:
        node = self.root
        for ch in s:
            idx = ord(ch) - ord("a")
            node = node.children[idx]
            if node is None:                 # 断边失败
                return None
        return node

    def search(self, word: str) -> bool:
        node = self._walk(word)
        return node is not None and node.is_end

    def startsWith(self, prefix: str) -> bool:
        return self._walk(prefix) is not None


def _collect_words(node: TrieNode, path: str, out: list[str]) -> None:
    """辅助：深度优先收集树中全部完整单词，用于对拍与规模校验。"""
    if node.is_end:
        out.append(path)
    for ch, child in node.children.items():
        _collect_words(child, path + ch, out)


def _run_ops_on_trie(ops: list[tuple], trie_cls) -> list:
    """按指令序列驱动任一 Trie 实现，返回各查询的返回值（insert 记 None）。

    ops 元素形如 ("insert", "apple") / ("search", "apple") /
    ("startsWith", "app")，与 LC 题目接口一一对应。
    """
    trie = trie_cls()
    results: list = []
    for op, arg in ops:
        if op == "insert":
            trie.insert(arg)
            results.append(None)
        elif op == "search":
            results.append(trie.search(arg))
        elif op == "startsWith":
            results.append(trie.startsWith(arg))
        else:
            raise ValueError(f"未知操作: {op}")
    return results


if __name__ == "__main__":
    # 用例 1：LC 题目示例 —— search 与 startsWith 的语义区分
    ops1 = [
        ("insert", "apple"), ("search", "apple"), ("search", "app"),
        ("startsWith", "app"), ("insert", "app"), ("search", "app"),
    ]
    expected1 = [None, True, False, True, None, True]
    got1 = _run_ops_on_trie(ops1, Trie)
    print(f"用例1 题目示例          -> {got1}")
    assert got1 == expected1, f"期望 {expected1}, 实得 {got1}"

    # 用例 2：空树 —— 未插入任何内容时一切查询均为 False
    trie2 = Trie()
    print(f"用例2 空树查询          -> search('a')={trie2.search('a')}, "
          f"startsWith('')={trie2.startsWith('')}")
    assert trie2.search("a") is False
    assert trie2.startsWith("") is True  # 空前缀对应根节点，约定为 True

    # 用例 3：前缀是另一个单词的前缀（非完整单词）—— is_end 不可省
    trie3 = Trie()
    trie3.insert("application")
    print(f"用例3 前缀非完整单词    -> search('app')={trie3.search('app')}, "
          f"startsWith('app')={trie3.startsWith('app')}")
    assert trie3.search("app") is False       # 只是前缀，不是完整单词
    assert trie3.startsWith("app") is True

    # 用例 4：单词互为前缀 + 重复插入幂等
    trie4 = Trie()
    trie4.insert("car"); trie4.insert("card"); trie4.insert("care")
    trie4.insert("car")                       # 重复插入应无副作用
    print(f"用例4 互为前缀          -> "
          f"search('car')={trie4.search('car')}, "
          f"search('ca')={trie4.search('ca')}, "
          f"startsWith('car')={trie4.startsWith('car')}, "
          f"startsWith('cardx')={trie4.startsWith('cardx')}")
    assert trie4.search("car") is True
    assert trie4.search("ca") is False
    assert trie4.startsWith("car") is True
    assert trie4.startsWith("cardx") is False  # 多走一个不存在的字符

    # 用例 5：单字符与不相关词；两种实现对拍 + 收集单词校验
    trie5d, trie5a = Trie(), TrieArray()
    words = ["a", "banana", "band", "bandana", "z"]
    for w in words:
        trie5d.insert(w)
        trie5a.insert(w)
    for w in ["a", "ban", "bandana", "zoo", "banana"]:
        d_s, a_s = trie5d.search(w), trie5a.search(w)
        d_p, a_p = trie5d.startsWith(w), trie5a.startsWith(w)
        assert d_s == a_s and d_p == a_p, f"两实现不一致: {w}"
        print(f"用例5 {w:<8} -> search={d_s}, startsWith={d_p}")
    collected: list[str] = []
    _collect_words(trie5d.root, "", collected)
    print(f"用例5 树中实际单词      -> {sorted(collected)}")
    assert sorted(collected) == sorted(set(words))

    # 用例 6：随机对拍 —— Trie 与「逐个完整单词比对」暴力基准交叉验证
    import random
    random.seed(20261130)
    pool = ["".join(random.choice("abc") for _ in range(random.randint(1, 6)))
            for _ in range(60)]
    t_rand = Trie()
    for w in pool:
        t_rand.insert(w)
    mismatch = 0
    for _ in range(2000):
        probe = "".join(random.choice("abc") for _ in range(random.randint(1, 6)))
        brute_search = probe in pool
        brute_prefix = any(p.startswith(probe) for p in pool)
        if t_rand.search(probe) != brute_search or \
                t_rand.startsWith(probe) != brute_prefix:
            mismatch += 1
    print(f"用例6 随机对拍          -> 2000 组不一致数 = {mismatch}")
    assert mismatch == 0

    # 用例 7：性能粗测 —— 10 万个短词的构建 + 2 万次查询
    import time
    big = ["".join(random.choice("ab") for _ in range(random.randint(1, 12)))
           for _ in range(100_000)]
    t_big = Trie()
    t0 = time.perf_counter()
    for w in big:
        t_big.insert(w)
    t1 = time.perf_counter()
    hits = sum(t_big.startsWith("".join(random.choice("ab") for _ in range(3)))
               for _ in range(20_000))
    t2 = time.perf_counter()
    print(f"用例7 性能              -> 插入 10 万词 {(t1 - t0) * 1000:.1f}ms, "
          f"2 万次 startsWith {(t2 - t1) * 1000:.1f}ms (命中 {hits})")

    print("\n全部用例通过 ✓")

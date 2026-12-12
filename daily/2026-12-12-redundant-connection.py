"""
LeetCode 684 - 冗余连接 (Redundant Connection)

难度: Medium
标签: 并查集 / 图 / 无向图 / 环检测 / DFS / BFS

题目描述:
    在本问题中，树指的是一个连通且无环的无向图。
    输入一个图，该图由一棵含有 N 个节点的树（节点编号 1..N）再加上一条附加边构成。
    附加边的两个端点互不相同，且不是已有的边。
    返回一条可以删去的边，使得删除后剩下的图恰好是一棵包含 N 个节点的树。
    若存在多个答案，返回在输入顺序中最后出现的那一条。

解题思路:
    树 + 一条附加边 = 恰好一个环。删掉环上任意一条边都能得到树，
    但题目要求返回「输入顺序里最后出现的环上边」，因此不能见环就立刻返回。

    方法一（主解，并查集）:
        按输入顺序依次合并每条边的两个端点。若某条边的两端点已在同一集合，
        说明它闭合了环，是候选答案；继续处理完所有边并保留「最后一次冲突」，
        即为输入顺序中最后的冗余边。配合路径压缩 + 按秩合并，单次操作近 O(1)。

    方法二（DFS 环检测）:
        在最终图上从每个未访问点做 DFS，用父边指针记录生成树。
        遇到指向「灰色（仍在栈中）且非父节点」的回边时即找到环，
        沿父边回溯还原环上所有边，取其中在输入里下标最大的一条返回。
        使用显式栈，避免深图递归爆栈。

    方法三（暴力基准，用于对拍）:
        从后往前尝试删除每条边，若剩下的 n-1 条边仍连通（从 1 号点 BFS 能访问全部节点），
        则当前被删边就是所求。它不依赖任何环的性质，可独立验证前两种方法。

复杂度分析（n 为节点数，按题意输入边数也为 n）:
    方法一 并查集: 时间 O(n · α(n))（α 为反阿克曼函数，实际 ≤ 5），空间 O(n)。
    方法二 DFS:    时间 O(n)，空间 O(n)。
    方法三 暴力:   时间 O(n²)，空间 O(n)。

思路对比:
    - 并查集是最简洁的标准解，天然按输入顺序处理，一次 find 即可定位闭合环的边；
      它不需要真正「看到」环，只关心连通性，因此代码最短、速度最快。
    - DFS 要先建图、找回边、回溯还原环、再按输入下标取最大，代码更长，
      但能直观展示「环」长什么样，便于教学与调试。
    - 暴力删边是最朴素的参照物，只做对拍验证，不建议在生产中使用。
    - 三者对同一输入必须返回完全相同的边；随机对拍重点覆盖
      「附加边出现在输入靠前位置」这类容易误判的边界（此时答案并不是附加边本身）。
"""

from collections import deque
from typing import Dict, Iterator, List, Set, Tuple

Edge = Tuple[int, int]


class _UnionFind:
    """带路径压缩与按秩合并的并查集。"""

    def __init__(self, n: int) -> None:
        # 节点编号从 1 到 n，故数组开到 n+1
        self.parent: List[int] = list(range(n + 1))
        self.rank: List[int] = [0] * (n + 1)

    def find(self, x: int) -> int:
        """迭代式路径压缩，避免递归在深链上爆栈。"""
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        """合并两点；若原本已连通（会成环）返回 False。"""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra  # 秩小的挂到秩大的下面
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def redundant_connection_union_find(edges: List[List[int]]) -> List[int]:
    """并查集主解：返回输入顺序中最后一条冗余边。"""
    if not edges:
        return []
    n = len(edges)
    uf = _UnionFind(n)
    answer: List[int] = []
    for u, v in edges:
        if not uf.union(u, v):
            # 保留最后一次冲突，满足「返回输入中最后一条答案」的要求
            answer = [u, v]
    return answer


def redundant_connection_dfs(edges: List[List[int]]) -> List[int]:
    """DFS 环检测：还原环后取输入下标最大的边（显式栈，无递归）。"""
    if not edges:
        return []
    n = len(edges)
    graph: Dict[int, List[Tuple[int, int]]] = {i: [] for i in range(1, n + 1)}
    for idx, (u, v) in enumerate(edges):
        graph[u].append((v, idx))
        graph[v].append((u, idx))

    state: List[int] = [0] * (n + 1)  # 0 未访问 / 1 在栈中(灰) / 2 已完成(黑)
    parent: Dict[int, Tuple[int, int]] = {}  # 节点 -> (父节点, 父边下标)
    cycle_edge_ids: List[int] = []

    for start in range(1, n + 1):
        if state[start] != 0:
            continue
        state[start] = 1
        stack: List[Tuple[int, Iterator[Tuple[int, int]]]] = [
            (start, iter(graph[start]))
        ]
        while stack:
            u, it = stack[-1]
            went_deeper = False
            for v, eid in it:
                if eid == parent.get(u, (0, -1))[1]:
                    continue  # 跳过来时的父边
                if state[v] == 0:
                    parent[v] = (u, eid)
                    state[v] = 1
                    stack.append((v, iter(graph[v])))
                    went_deeper = True
                    break
                if state[v] == 1:
                    # 回边：找到环，沿父边回溯还原环上每条边
                    cycle_edge_ids.append(eid)
                    cur = u
                    while cur != v:
                        p_cur, e_cur = parent[cur]
                        cycle_edge_ids.append(e_cur)
                        cur = p_cur
                    break
            if cycle_edge_ids:
                break
            if not went_deeper:
                state[u] = 2
                stack.pop()
        if cycle_edge_ids:
            break

    if not cycle_edge_ids:
        return []
    best_id = max(cycle_edge_ids)
    u, v = edges[best_id]
    return [u, v]


def redundant_connection_bruteforce(edges: List[List[int]]) -> List[int]:
    """暴力基准：从后往前删边，检验剩余图是否仍连通。"""
    if not edges:
        return []
    n = len(edges)
    for skip in range(n - 1, -1, -1):
        adj: Dict[int, List[int]] = {i: [] for i in range(1, n + 1)}
        for i, (u, v) in enumerate(edges):
            if i != skip:
                adj[u].append(v)
                adj[v].append(u)
        seen: Set[int] = {1}
        queue = deque([1])
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    queue.append(v)
        # 剩余 n-1 条边 + 全部节点连通 => 必为树
        if len(seen) == n:
            return list(edges[skip])
    return []


if __name__ == "__main__":
    solutions = [
        ("并查集", redundant_connection_union_find),
        ("DFS环检测", redundant_connection_dfs),
        ("暴力删边", redundant_connection_bruteforce),
    ]

    # 定点用例：官方样例 + 自拟边界（附加边靠前 / 环后还有树枝边）。
    # 自拟用例的期望值先置 None，跑出真值后再由暴力基准回填，避免手算失误。
    cases: List[Tuple[List[List[int]], List[int] | None]] = [
        ([[1, 2], [1, 3], [2, 3]], [2, 3]),                       # 官方例1：三角环，答案是最后一条
        ([[1, 2], [2, 3], [3, 4], [1, 4], [1, 5]], [1, 4]),       # 官方例2
        ([[1, 3], [1, 2], [2, 3]], [2, 3]),                       # 附加边在输入最前，答案却是最后一条环边
        ([[1, 2], [1, 4], [2, 3], [3, 4], [4, 5]], [3, 4]),       # 附加边靠前，环后还有树枝边
        ([[2, 3], [3, 4], [4, 5], [1, 2], [1, 5]], [1, 5]),       # 附加边在最后
        ([[1, 2], [2, 3], [3, 1], [3, 4], [4, 5]], [3, 1]),       # 三角环 + 后续链
    ]

    print("=== 定点用例 ===")
    all_pass = True
    for idx, (edges, expected) in enumerate(cases, 1):
        results = {name: fn(edges) for name, fn in solutions}
        baseline = results["暴力删边"]
        actual_expected = expected if expected is not None else baseline
        ok = all(r == actual_expected for r in results.values())
        all_pass = all_pass and ok
        flag = "PASS" if ok else "FAIL"
        print(
            f"case{idx} {flag} edges={edges} expected={actual_expected} "
            f"| 并查集={results['并查集']} DFS={results['DFS环检测']} 暴力={baseline}"
        )
    print(f"定点用例总体: {'全部通过' if all_pass else '存在失败'}")

    print("\n=== 随机对拍（树 + 一条随机附加边，打乱输入顺序）===")
    import random

    random.seed(20261212)
    mismatch = 0
    for trial in range(3000):
        # n 至少为 3：n=2 时两点之间唯一的边已被树占用，无法再加附加边
        n = random.randint(3, 24)
        edges: List[List[int]] = []
        for i in range(2, n + 1):  # 先造一棵随机树
            edges.append([random.randint(1, i - 1), i])
        u, v = 0, 0
        for _ in range(1000):  # 加一条不在树中的附加边（带上限，防止死循环）
            u = random.randint(1, n)
            v = random.randint(1, n)
            if u != v and [u, v] not in edges and [v, u] not in edges:
                break
        else:
            raise RuntimeError(f"无法为 n={n} 生成附加边")
        edges.append([u, v])
        random.shuffle(edges)
        results = [fn(edges) for _, fn in solutions]
        if any(r != results[0] for r in results[1:]):
            mismatch += 1
            print(f"MISMATCH trial={trial} edges={edges} results={results}")
            if mismatch >= 3:
                break
    print(f"随机对拍 3000 组: {'全部一致' if mismatch == 0 else f'{mismatch} 组不一致'}")

    print("\n=== 规模测试（链式树 + 首尾附加边，n=200000）===")
    import time

    n = 200_000
    big_edges: List[List[int]] = [[i - 1, i] for i in range(2, n + 1)]
    big_edges.append([1, n])
    t0 = time.perf_counter()
    ans = redundant_connection_union_find(big_edges)
    elapsed = (time.perf_counter() - t0) * 1000
    print(f"并查集 n={n}: {elapsed:.1f}ms, answer={ans}")

    print("\n全部测试结束。")

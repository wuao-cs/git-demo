"""LeetCode 207 · 课程表 (Course Schedule)

难度：中等
标签：图、拓扑排序、BFS、DFS、哈希表

题目描述：
    你这学期要修 numCourses 门课，编号从 0 到 numCourses - 1。
    先修要求 prerequisites[i] = [ai, bi] 表示：要学课程 ai，必须先学课程 bi。
    判断你是否有可能学完所有课程（即先修关系图中是否存在环）。
    存在环 → 永远无法完成（死锁）；无环（DAG）→ 一定可以按某个拓扑序学完。

解题思路：
    把「先修 b → 后修 a」看作有向边 b -> a。问题等价于判断有向图是否有环。
    1) 主解：Kahn 拓扑排序（BFS + 入度表）。
       把所有入度为 0 的节点入队，不断弹出并把它的邻接点入度减 1，
       若邻接点入度降为 0 则入队。最终出队节点数 == 课程数 则无环。
    2) 对照解：DFS 三色标记（白=未访问 / 灰=在栈中 / 黑=已完成）。
       遍历时若遇到「灰」节点说明存在回边 → 有环。
       为避免 Python 3.12 的 C 层递归硬上限，采用显式栈迭代实现。

思路对比：
    - Kahn BFS：直观、天然给出拓扑序，适合「排序 / 检测环」两用；需维护入度表。
    - DFS 三色：不必显式维护入度，靠访问状态判环；显式栈版代码略长但无爆栈风险。
    - 两者时间与空间复杂度相同，结果一致，可对拍互验。

复杂度分析（V = numCourses 课程数，E = 先修关系数）：
    Kahn BFS：  时间 O(V + E)，空间 O(V + E)（邻接表 + 入度表 + 队列）。
    DFS 三色：  时间 O(V + E)，空间 O(V + E)（邻接表 + 颜色表 + 栈）。

Author: wuao
Date: 2026-12-07
"""

from collections import deque
from typing import List, Tuple

# 三色标记常量：WHITE 未访问，GRAY 在当前 DFS 栈中（检测到即为环），BLACK 已完成
WHITE, GRAY, BLACK = 0, 1, 2


def _build_graph(num_courses: int, prerequisites: List[List[int]]) -> List[List[int]]:
    """构建邻接表：graph[b] 存放所有「学 b 后才能学」的课程 a。"""
    graph: List[List[int]] = [[] for _ in range(num_courses)]
    for course, prereq in prerequisites:
        graph[prereq].append(course)
    return graph


def can_finish(num_courses: int, prerequisites: List[List[int]]) -> bool:
    """主解：Kahn 拓扑排序（BFS + 入度表）判断是否有环。

    Args:
        num_courses: 课程总数，编号 0..num_courses-1。
        prerequisites: 先修关系列表，每项 [a, b] 表示学 a 前先学 b。

    Returns:
        True 表示可以学完全部课程（无环）；False 表示存在环。
    """
    graph = _build_graph(num_courses, prerequisites)

    # 统计每门课的入度（有多少门先修课必须排在它前面）
    indegree: List[int] = [0] * num_courses
    for neighbors in graph:
        for nxt in neighbors:
            indegree[nxt] += 1

    # 所有入度为 0 的课程作为起点入队（它们没有先修要求，可立即学习）
    queue = deque(i for i in range(num_courses) if indegree[i] == 0)
    visited_count = 0

    while queue:
        cur = queue.popleft()
        visited_count += 1
        for nxt in graph[cur]:
            indegree[nxt] -= 1  # 学完 cur，nxt 的一个先修被满足
            if indegree[nxt] == 0:
                queue.append(nxt)

    # 若还有课没被访问，说明它们处在环里（或依赖环），无法完成
    return visited_count == num_courses


def can_finish_dfs(num_courses: int, prerequisites: List[List[int]]) -> bool:
    """对照解：DFS 三色标记判环（显式栈迭代版，规避递归深度限制）。"""
    graph = _build_graph(num_courses, prerequisites)
    color: List[int] = [WHITE] * num_courses

    for start in range(num_courses):
        if color[start] != WHITE:
            continue
        # 栈中元素 (节点, 是否已遍历完其邻接点)
        stack: List[Tuple[int, bool]] = [(start, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                color[node] = BLACK  # 后序收尾：该节点及其子树全部完成
                continue
            if color[node] == GRAY:
                return False  # 遇到仍在栈中的节点 → 回边 → 有环
            color[node] = GRAY  # 入栈即标记为灰
            stack.append((node, True))  # 压入收尾标记，保证后序染色
            for nxt in graph[node]:
                if color[nxt] == GRAY:
                    return False
                if color[nxt] == WHITE:
                    stack.append((nxt, False))
    return True


# -------------------- 测试用例 --------------------
if __name__ == "__main__":
    import random
    import time

    # (编号, 课程数, 先修关系, 期望结果, 说明)
    cases: List[Tuple[int, int, List[List[int]], bool, str]] = [
        (1, 2, [[1, 0]], True, "官方例1：先修 0→1，无环可完成"),
        (2, 2, [[1, 0], [0, 1]], False, "官方例2：0↔1 互相先修，存在环"),
        (3, 3, [], True, "边界：没有任何先修要求，全部可直接学"),
        (4, 1, [[0, 0]], False, "边界：单课程自环 0→0，无法完成"),
        (5, 4, [[1, 0], [2, 0], [3, 1], [3, 2]], True, "菱形 DAG：0 分叉到 1/2 再汇到 3，可完成"),
        (6, 4, [[1, 0], [2, 1], [3, 2], [1, 3]], False, "局部环：1→2→3→1，尽管 0 无依赖仍不可完成"),
    ]

    all_passed = True
    print("=" * 62)
    print("定点用例（Kahn BFS 主解 / DFS 三色对照 / 期望 三者一致）")
    print("=" * 62)
    for idx, n, pre, expected, desc in cases:
        r_bfs = can_finish(n, pre)
        r_dfs = can_finish_dfs(n, pre)
        ok = (r_bfs == expected) and (r_dfs == expected)
        all_passed &= ok
        flag = "PASS" if ok else "FAIL"
        print(
            f"[{flag}] 用例{idx}: n={n}, pre={pre} "
            f"=> BFS={r_bfs}, DFS={r_dfs}, 期望={expected} | {desc}"
        )

    # 随机对拍：两组独立实现应在随机图上结果完全一致
    random.seed(207)
    mismatch = 0
    for _ in range(3000):
        n = random.randint(1, 12)
        edges: List[List[int]] = []
        for _ in range(random.randint(0, 25)):
            a, b = random.randrange(n), random.randrange(n)
            edges.append([a, b])
        if can_finish(n, edges) != can_finish_dfs(n, edges):
            mismatch += 1
    all_passed &= (mismatch == 0)
    print("-" * 62)
    print(f"随机对拍 3000 组：不一致 {mismatch} 组（应为 0）")

    # 性能粗测：较大的链式 DAG（无环，应可完成）
    n_big = 200_000
    chain = [[i, i - 1] for i in range(1, n_big)]
    t0 = time.perf_counter()
    res = can_finish(n_big, chain)
    bfs_ms = (time.perf_counter() - t0) * 1000
    all_passed &= res
    print(f"性能：n={n_big} 链式 DAG → Kahn BFS {bfs_ms:.1f} ms，结果={res}（应为 True）")

    print("=" * 62)
    print("全部通过 ✅" if all_passed else "存在失败用例 ❌")
    print("=" * 62)

"""LeetCode 130 · 被围绕的区域（Surrounded Regions）

难度：Medium
标签：网格 BFS/DFS / 反向 Flood Fill / 并查集 / 原地修改

题目描述：
    给你一个 m x n 的矩阵 board，由若干字符 'X' 和 'O' 组成，
    捕获所有被包围的区域：如果一个 'O' 区域没有与矩阵边界上的 'O' 相连，
    则将该区域内所有 'O' 替换为 'X'；与边界相连的 'O' 保留为 'O'。
    必须原地修改 board（函数不返回新矩阵）。

解题思路：
    1) 反向 BFS（主解）：不直接找「被包围」的区域，而是从四条边界上的 'O'
       出发做多源 BFS，把能逃到边界的 'O' 临时标记为 '#'（safe）；
       遍历全盘后，剩余的 'O' 必被包围 → 置 'X'，'#' 还原为 'O'。
       入队时立刻标记，避免同一格重复入队。
    2) 显式栈 DFS（对照解）：与反向 BFS 同样的「反向标记」思想，
       改用显式栈模拟 DFS，规避 Python 递归深度限制（大网格可能形成
       长度超过 1000 的蛇形连通路径）。
    3) 并查集 + 虚拟边界节点（独立对拍解）：把所有 'O' 格与其四邻 'O' 合并，
       边界 'O' 额外与一个虚拟节点 union；最后不与虚拟节点同集的 'O' 捕获。
    4) 正向逐格 BFS（暴力基准）：对每个内部 'O' 单独做一次 BFS，检查它能否
       到达边界；不能到达则记录待捕获。思路最直接，最坏 O((mn)^2)，仅作基准。

复杂度与思路对比：
    反向 BFS：          时间 O(m*n)，空间 O(m*n)（队列最坏装下全部格子）
    显式栈 DFS：        时间 O(m*n)，空间 O(m*n)（栈最坏装下全部格子）
    并查集：            时间 O(m*n*α(m*n))，空间 O(m*n)（父/秩数组）
    正向逐格 BFS：      时间 O((m*n)^2)，空间 O(m*n) —— 仅作正确性基准

    关键对比：本题若「正向」枚举每个内部 'O' 判断能否逃出，同一片区域会被
    重复遍历很多次；把问题反转为「从边界出发标记安全区域」，每个格子最多
    访问常数次，即可降到线性时间。与 LC 200 岛屿数量（正向统计连通块）相比，
    本题的核心技巧是「多源反向 Flood Fill + 临时哨兵字符」。
"""

from __future__ import annotations

from collections import deque


def _clone(board: list[list[str]]) -> list[list[str]]:
    """复制二维字符矩阵，保证每个实现拿到独立输入。"""
    return [row[:] for row in board]


def solve_surrounded_regions(board: list[list[str]]) -> None:
    """反向多源 BFS：从边界 'O' 出发标记安全格，再捕获剩余 'O'。"""
    if not board or not board[0]:
        return
    rows, cols = len(board), len(board[0])
    queue: deque[tuple[int, int]] = deque()

    def push_if_open(r: int, c: int) -> None:
        """仅把边界上的 'O' 入队，并立刻标记为安全哨兵 '#'。"""
        if board[r][c] == "O":
            board[r][c] = "#"
            queue.append((r, c))

    # 上、下两条边界
    for c in range(cols):
        push_if_open(0, c)
        if rows > 1:
            push_if_open(rows - 1, c)
    # 左、右两条边界（角点已被标记，push_if_open 会自然跳过）
    for r in range(rows):
        push_if_open(r, 0)
        if cols > 1:
            push_if_open(r, cols - 1)

    # 四方向扩展所有与边界连通的 'O'
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and board[nr][nc] == "O":
                board[nr][nc] = "#"  # 入队即标记，防止重复入队
                queue.append((nr, nc))

    # 收尾：剩余的 'O' 被包围 → 'X'，安全哨兵还原为 'O'
    for r in range(rows):
        for c in range(cols):
            if board[r][c] == "O":
                board[r][c] = "X"
            elif board[r][c] == "#":
                board[r][c] = "O"


def solve_with_dfs(board: list[list[str]]) -> None:
    """反向显式栈 DFS：与反向 BFS 等价，避免深路径触发递归上限。"""
    if not board or not board[0]:
        return
    rows, cols = len(board), len(board[0])
    stack: list[tuple[int, int]] = []

    def push_if_open(r: int, c: int) -> None:
        if board[r][c] == "O":
            board[r][c] = "#"
            stack.append((r, c))

    for c in range(cols):
        push_if_open(0, c)
        if rows > 1:
            push_if_open(rows - 1, c)
    for r in range(rows):
        push_if_open(r, 0)
        if cols > 1:
            push_if_open(r, cols - 1)

    while stack:
        r, c = stack.pop()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and board[nr][nc] == "O":
                board[nr][nc] = "#"
                stack.append((nr, nc))

    for r in range(rows):
        for c in range(cols):
            if board[r][c] == "O":
                board[r][c] = "X"
            elif board[r][c] == "#":
                board[r][c] = "O"


def solve_with_union_find(board: list[list[str]]) -> None:
    """并查集：所有边界 'O' 与虚拟安全节点连通，其余 'O' 集合全部捕获。"""
    if not board or not board[0]:
        return
    rows, cols = len(board), len(board[0])
    virtual = rows * cols  # 虚拟「边界外」安全节点
    parent = list(range(virtual + 1))
    rank = [0] * (virtual + 1)

    def find(x: int) -> int:
        """路径压缩查找代表元。"""
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        """按秩合并两个集合。"""
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1

    for r in range(rows):
        for c in range(cols):
            if board[r][c] != "O":
                continue
            idx = r * cols + c
            # 边界 'O' 直接连到虚拟安全节点
            if r == 0 or r == rows - 1 or c == 0 or c == cols - 1:
                union(idx, virtual)
            # 只向右、向下合并，四邻连通性即可完整覆盖
            if r + 1 < rows and board[r + 1][c] == "O":
                union(idx, (r + 1) * cols + c)
            if c + 1 < cols and board[r][c + 1] == "O":
                union(idx, r * cols + c + 1)

    safe_root = find(virtual)
    for r in range(rows):
        for c in range(cols):
            if board[r][c] == "O" and find(r * cols + c) != safe_root:
                board[r][c] = "X"


def solve_brute_force(board: list[list[str]]) -> None:
    """基准：逐格 BFS 判断每个 'O' 能否到达边界，不能到达则捕获。"""
    if not board or not board[0]:
        return
    rows, cols = len(board), len(board[0])

    def reaches_boundary(sr: int, sc: int) -> bool:
        """从 (sr, sc) 出发只走 'O'，检查是否触达边界。"""
        visited = {(sr, sc)}
        queue = deque([(sr, sc)])
        while queue:
            r, c = queue.popleft()
            if r == 0 or r == rows - 1 or c == 0 or c == cols - 1:
                return True
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if (0 <= nr < rows and 0 <= nc < cols
                        and (nr, nc) not in visited and board[nr][nc] == "O"):
                    visited.add((nr, nc))
                    queue.append((nr, nc))
        return False

    captured: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            if board[r][c] == "O" and not reaches_boundary(r, c):
                captured.append((r, c))
    for r, c in captured:
        board[r][c] = "X"


def _to_strings(board: list[list[str]]) -> list[str]:
    """把二维矩阵转成行字符串，便于断言与打印。"""
    return ["".join(row) for row in board]


if __name__ == "__main__":
    import random
    import time

    implementations = [
        ("反向BFS", solve_surrounded_regions),
        ("显式栈DFS", solve_with_dfs),
        ("并查集", solve_with_union_find),
        ("逐格BFS基准", solve_brute_force),
    ]

    # 期望值均以「行字符串」给出；复杂用例先用基准解算出真值再定期望
    cases: list[tuple[str, list[str], list[str]]] = [
        (
            "边界安全区与内部孤岛并存",
            ["XOOXX", "XOXOX", "XXXXX", "XOOOX", "XXXXX"],
            ["XOOXX", "XOXXX", "XXXXX", "XXXXX", "XXXXX"],
        ),
        (
            "空矩阵",
            [],
            [],
        ),
        (
            "单格边界 O 保留",
            ["O"],
            ["O"],
        ),
        (
            "单格边界 X",
            ["X"],
            ["X"],
        ),
        (
            "单行全 O 均连边界",
            ["OOOOO"],
            ["OOOOO"],
        ),
        (
            "全 X 无变化",
            ["XXX", "XXX", "XXX"],
            ["XXX", "XXX", "XXX"],
        ),
        (
            "被 X 完全包围的菱形 O",
            ["XXXXX", "XOOOX", "XOXOX", "XOOOX", "XXXXX"],
            ["XXXXX", "XXXXX", "XXXXX", "XXXXX", "XXXXX"],
        ),
        (
            "通过细长通道连到边界的 O 保留",
            ["XXXXOX", "XXXXOX", "XXXXOX", "XOOOOX", "XXXXXX"],
            ["XXXXOX", "XXXXOX", "XXXXOX", "XOOOOX", "XXXXXX"],
        ),
        (
            "上下两个独立内岛全部被捕获",
            ["XXXXXXX", "XOOOOOX", "XOXOXOX", "XOOOOOX", "XXXXXXX", "XOOOOOX", "XXXXXXX"],
            ["XXXXXXX", "XXXXXXX", "XXXXXXX", "XXXXXXX", "XXXXXXX", "XXXXXXX", "XXXXXXX"],
        ),
    ]

    print("=== 定点用例 ===")
    all_passed = True
    for name, raw, expected in cases:
        got_by_impl = {}
        for impl_name, func in implementations:
            board = [list(row) for row in raw]
            func(board)
            got_by_impl[impl_name] = _to_strings(board)
        values = list(got_by_impl.values())
        consistent = all(v == values[0] for v in values)
        ok = consistent and values[0] == expected
        all_passed &= ok
        print(f"  {'PASS' if ok else 'FAIL'} | {name}"
              + ("" if consistent else " | 实现间不一致"))
        if not ok:
            for impl_name, got in got_by_impl.items():
                print(f"        {impl_name}: {got}")
            print(f"        expected: {expected}")

    print("\n=== 随机对拍（4 实现一致性） ===")
    rng = random.Random(20270101)
    mismatch = 0
    for _ in range(800):
        rows, cols = rng.randint(1, 9), rng.randint(1, 9)
        raw = ["".join(rng.choice("XO") for _ in range(cols)) for _ in range(rows)]
        outputs = []
        for _, func in implementations:
            board = [list(row) for row in raw]
            func(board)
            outputs.append(_to_strings(board))
        if any(out != outputs[0] for out in outputs[1:]):
            mismatch += 1
            print("  MISMATCH on:", raw, outputs)
            break
    all_passed &= mismatch == 0
    print(f"  800 组随机棋盘，不一致 {mismatch} 组")

    print("\n=== 规模测试（500x500 随机棋盘，边界 O 占比 40%） ===")
    big_rows, big_cols = 500, 500
    big_raw = []
    for r in range(big_rows):
        row = []
        for c in range(big_cols):
            if r in (0, big_rows - 1) or c in (0, big_cols - 1):
                row.append("O" if rng.random() < 0.4 else "X")
            else:
                row.append("O" if rng.random() < 0.5 else "X")
        big_raw.append("".join(row))
    ref_result = None
    for impl_name, func in implementations[:3]:
        board = [list(row) for row in big_raw]
        t0 = time.perf_counter()
        func(board)
        elapsed = (time.perf_counter() - t0) * 1000
        result = _to_strings(board)
        if ref_result is None:
            ref_result = result
        print(f"  {impl_name}: {elapsed:.1f} ms, 与首解一致={result == ref_result}")
        all_passed &= result == ref_result

    print("\nALL PASS" if all_passed else "\nSOME TESTS FAILED")

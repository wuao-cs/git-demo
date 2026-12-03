#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""236. 二叉树的最近公共祖先（Lowest Common Ancestor of a Binary Tree）

题目编号：LeetCode 236
难度：中等
标签：树、深度优先搜索、哈希表、二叉树

题目描述：
    给定一个二叉树，找到该树中两个指定节点的最近公共祖先（LCA）。
    百度百科中最近公共祖先的定义为："对于有根树 T 的两个节点 p、q，
    最近公共祖先表示为一个节点 x，满足 x 是 p、q 的祖先且 x 的深度尽可能大
    （一个节点也可以是它自己的祖先）。"

解题思路：
    解法一（主解）· 递归 DFS 后序遍历：
        对每个节点递归左右子树：
        - 若当前节点为空、或等于 p、或等于 q，直接返回当前节点（找到目标即"上浮"）；
        - 若左右子树各找到一个目标，则当前节点就是 LCA；
        - 若只有一边找到，则把找到的结果继续上浮。
        巧妙之处：无需真的判断"祖先关系"，找到 p 或 q 就返回节点对象，
        结果自然在 p、q 的祖先链上汇聚。

    解法二（对照）· 父指针哈希表 + 显式栈：
        先用显式栈迭代 DFS 一次，记录每个节点的父节点；
        再从 p 出发沿父指针回溯，把祖先收集进集合；
        然后从 q 出发沿父指针回溯，第一个出现在集合中的节点即 LCA。
        优点：完全不依赖递归，天然规避深树爆栈。

    解法三（基准）· 求 root 到两节点的路径再比对：
        分别求出 root->p 与 root->q 的路径（显式栈 + 路径元组），
        逐位比较路径，最后一个相同的节点即 LCA。
        思路最直观，但路径拷贝带来额外开销。

思路对比：
    解法一一次遍历、代码最短，是面试标准答案；但依赖递归，链状深树可能爆栈。
    解法二两次线性扫描（建父表 + 回溯），无递归，适合树很深或需要多次查询的场景。
    解法三存储完整路径，空间最差 O(n)，一般仅作对拍基准或教学演示。

复杂度分析（n 为节点数，h 为树高）：
    解法一：时间 O(n)（每个节点访问一次），空间 O(h) 递归栈。
    解法二：时间 O(n)，空间 O(n)（父指针表 + 集合）。
    解法三：时间 O(n)，空间 O(n·h) 最坏（路径元组拷贝）。
"""

from __future__ import annotations

import random
from collections import deque
from typing import Dict, Optional, Set, Tuple


class TreeNode:
    """二叉树节点。"""

    def __init__(self, val: int = 0,
                 left: "Optional[TreeNode]" = None,
                 right: "Optional[TreeNode]" = None) -> None:
        self.val = val
        self.left = left
        self.right = right

    def __repr__(self) -> str:  # 便于测试输出阅读
        return f"TreeNode({self.val})"


# ---------------------------------------------------------------------------
# 解法一（主解）：递归 DFS，后序遍历
# ---------------------------------------------------------------------------
def lowest_common_ancestor(root: Optional[TreeNode],
                           p: TreeNode,
                           q: TreeNode) -> Optional[TreeNode]:
    """递归求最近公共祖先：找到 p 或 q 即返回，结果在祖先链上自然汇聚。"""
    # 空节点直接返回；遇到目标节点也返回（节点可以是自己的祖先）
    if root is None or root is p or root is q:
        return root
    left = lowest_common_ancestor(root.left, p, q)   # 左子树里找 p/q
    right = lowest_common_ancestor(root.right, p, q)  # 右子树里找 p/q
    if left is not None and right is not None:
        # 左右各命中一个目标 -> 当前节点就是最近公共祖先
        return root
    # 只有一边命中：把命中结果继续向上传递
    return left if left is not None else right


# ---------------------------------------------------------------------------
# 解法二（对照）：父指针哈希表 + 显式栈 DFS（无递归）
# ---------------------------------------------------------------------------
def lca_parent_map(root: Optional[TreeNode],
                   p: TreeNode,
                   q: TreeNode) -> Optional[TreeNode]:
    """先建父指针表，再沿父链回溯求 LCA，规避递归深度限制。"""
    if root is None:
        return None
    parent: Dict[TreeNode, Optional[TreeNode]] = {root: None}
    stack = [root]
    # 迭代 DFS，直到两个目标节点都进入父指针表
    while stack and (p not in parent or q not in parent):
        node = stack.pop()
        if node.left is not None:
            parent[node.left] = node  # 记录父节点
            stack.append(node.left)
        if node.right is not None:
            parent[node.right] = node
            stack.append(node.right)
    # 从 p 沿父链回溯，收集全部祖先（含 p 自身）
    ancestors: Set[TreeNode] = set()
    node: Optional[TreeNode] = p
    while node is not None:
        ancestors.add(node)
        node = parent[node]
    # 从 q 沿父链回溯，第一个落入祖先集合的节点即 LCA
    node = q
    while node is not None and node not in ancestors:
        node = parent[node]
    return node


# ---------------------------------------------------------------------------
# 解法三（基准）：分别求 root->p 与 root->q 路径，逐位比对
# ---------------------------------------------------------------------------
def lca_by_paths(root: Optional[TreeNode],
                 p: TreeNode,
                 q: TreeNode) -> Optional[TreeNode]:
    """用显式栈求出两条路径，最后一个公共节点即 LCA（O(n*h) 空间，作对拍基准）。"""
    if root is None:
        return None

    def find_path(target: TreeNode) -> Optional[Tuple[TreeNode, ...]]:
        # 显式栈 DFS：栈元素为 (当前节点, root 到它的路径元组)
        stack = [(root, (root,))]
        while stack:
            node, path = stack.pop()
            if node is target:  # 用身份比较而非值比较
                return path
            # 先压右后压左，保证左子树优先（顺序不影响正确性）
            if node.right is not None:
                stack.append((node.right, path + (node.right,)))
            if node.left is not None:
                stack.append((node.left, path + (node.left,)))
        return None

    path_p = find_path(p)
    path_q = find_path(q)
    if path_p is None or path_q is None:
        return None
    lca: Optional[TreeNode] = None
    # 逐位比较两条路径，最后一个相同节点即最近公共祖先
    for a, b in zip(path_p, path_q):
        if a is b:
            lca = a
        else:
            break
    return lca


# ---------------------------------------------------------------------------
# 测试辅助：建树工具
# ---------------------------------------------------------------------------
def build_lc236_tree() -> Tuple[TreeNode, Dict[int, TreeNode]]:
    """构造 LC 236 官方示例树，返回 (根节点, 值->节点 映射)。

        3
       / \\
      5   1
     / \\ / \\
    6  2 0  8
      / \\
     7   4
    """
    nodes = {v: TreeNode(v) for v in (3, 5, 1, 6, 2, 0, 8, 7, 4)}
    nodes[3].left = nodes[5]
    nodes[3].right = nodes[1]
    nodes[5].left = nodes[6]
    nodes[5].right = nodes[2]
    nodes[1].left = nodes[0]
    nodes[1].right = nodes[8]
    nodes[2].left = nodes[7]
    nodes[2].right = nodes[4]
    return nodes[3], nodes


def build_left_chain(depth: int) -> Tuple[TreeNode, Dict[int, TreeNode]]:
    """构造全左链树：root=0，每个节点只有一个左孩子，值递增。"""
    nodes = {i: TreeNode(i) for i in range(depth + 1)}
    for i in range(depth):
        nodes[i].left = nodes[i + 1]
    return nodes[0], nodes


def build_random_bst(n: int, seed: int) -> Tuple[TreeNode, Dict[int, TreeNode]]:
    """随机插入构造 BST（树高期望 O(log n)），返回 (根, 值->节点 映射)。"""
    rng = random.Random(seed)
    vals = list(range(n))
    rng.shuffle(vals)
    nodes = {v: TreeNode(v) for v in vals}
    root = nodes[vals[0]]
    for v in vals[1:]:
        cur = root
        while True:
            if v < cur.val:
                if cur.left is None:
                    cur.left = nodes[v]
                    break
                cur = cur.left
            else:
                if cur.right is None:
                    cur.right = nodes[v]
                    break
                cur = cur.right
    return root, nodes


def check_all(root: Optional[TreeNode], p: TreeNode, q: TreeNode) -> bool:
    """三个解法结果必须完全一致（同一节点对象）。"""
    r1 = lowest_common_ancestor(root, p, q)
    r2 = lca_parent_map(root, p, q)
    r3 = lca_by_paths(root, p, q)
    return r1 is r2 is r3


def main() -> None:
    # 用例 1：官方示例 LCA(5,1)=3，两目标分属左右子树
    root, nd = build_lc236_tree()
    ans = lowest_common_ancestor(root, nd[5], nd[1])
    assert ans is nd[3], f"用例1失败: {ans}"
    assert check_all(root, nd[5], nd[1])
    print(f"用例1  LCA(5,1) = {ans.val}  (期望 3)  ✓")

    # 用例 2：官方示例 LCA(5,4)=5，节点可以是自己的祖先
    ans = lowest_common_ancestor(root, nd[5], nd[4])
    assert ans is nd[5], f"用例2失败: {ans}"
    assert check_all(root, nd[5], nd[4])
    print(f"用例2  LCA(5,4) = {ans.val}  (期望 5)  ✓")

    # 用例 3：LCA(7,4)=2，两个目标在同一子树深处
    ans = lowest_common_ancestor(root, nd[7], nd[4])
    assert ans is nd[2], f"用例3失败: {ans}"
    assert check_all(root, nd[7], nd[4])
    print(f"用例3  LCA(7,4) = {ans.val}  (期望 2)  ✓")

    # 用例 4：LCA(0,8)=1，两个目标同属右子树
    ans = lowest_common_ancestor(root, nd[0], nd[8])
    assert ans is nd[1], f"用例4失败: {ans}"
    assert check_all(root, nd[0], nd[8])
    print(f"用例4  LCA(0,8) = {ans.val}  (期望 1)  ✓")

    # 用例 5：单节点树，LCA(root, root)=root（节点是自己的祖先）
    single = TreeNode(42)
    ans = lowest_common_ancestor(single, single, single)
    assert ans is single, f"用例5失败: {ans}"
    assert check_all(single, single, single)
    print(f"用例5  单节点 LCA(root,root) = {ans.val}  (期望 42)  ✓")

    # 用例 6：全左链深树 LCA(1,3)=1，链状结构且目标一为另一的祖先
    croot, cnd = build_left_chain(5)
    ans = lowest_common_ancestor(croot, cnd[1], cnd[3])
    assert ans is cnd[1], f"用例6失败: {ans}"
    assert check_all(croot, cnd[1], cnd[3])
    print(f"用例6  左链 LCA(1,3) = {ans.val}  (期望 1)  ✓")

    # 用例 7：随机对拍 —— 300 棵随机 BST，每棵随机取 10 对节点，三解必须一致
    rng = random.Random(2026)
    for seed in range(300):
        rroot, rnd_ = build_random_bst(60, seed)
        vals = list(rnd_.keys())
        for _ in range(10):
            a, b = rng.sample(vals, 2)
            pa, pb = rnd_[a], rnd_[b]
            r1 = lowest_common_ancestor(rroot, pa, pb)
            r2 = lca_parent_map(rroot, pa, pb)
            r3 = lca_by_paths(rroot, pa, pb)
            # 额外校验：LCA 值必须同时"大于等于一边、小于等于另一边"（BST 性质）
            assert r1 is r2 is r3, f"seed={seed} 三解不一致: {a},{b}"
            assert r1 is not None and min(a, b) <= r1.val <= max(a, b), \
                f"seed={seed} 违反 BST 区间性质: LCA({a},{b})={r1.val}"
    print("用例7  300 棵随机 BST × 10 对节点对拍（三解一致 + BST 区间校验）  ✓")

    # 用例 8：性能粗测 —— 4000 节点随机 BST，1000 次查询
    big_root, big_nd = build_random_bst(4000, 999)
    queries = [rng.sample(list(big_nd.keys()), 2) for _ in range(1000)]
    import time
    t0 = time.perf_counter()
    for a, b in queries:
        lowest_common_ancestor(big_root, big_nd[a], big_nd[b])
    t1 = time.perf_counter()
    for a, b in queries:
        lca_parent_map(big_root, big_nd[a], big_nd[b])
    t2 = time.perf_counter()
    print(f"用例8  4000 节点 × 1000 次查询: 递归 {(t1 - t0) * 1000:.1f}ms, "
          f"父指针表 {(t2 - t1) * 1000:.1f}ms  ✓")

    print("\n全部 8 条用例通过 ✓")


if __name__ == "__main__":
    main()

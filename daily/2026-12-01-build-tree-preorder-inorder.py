"""LC 105. 从前序与中序遍历序列构造二叉树 (Construct Binary Tree from
Preorder and Inorder Traversal)

难度：中等
标签：树 | 二叉树 | 递归 | 哈希表 | 分治

题目描述：
    给定两个整数数组 preorder 和 inorder，其中 preorder 是二叉树的
    先序遍历，inorder 是同一棵树的中序遍历，请构造二叉树并返回其根节点。
    （LeetCode 保证数据无重复元素）

    示例 1：preorder = [3,9,20,15,7], inorder = [9,3,15,20,7]
    构造出的二叉树：
        3
       / \\
      9  20
        /  \\
       15   7
    示例 2：preorder = [-1], inorder = [-1] -> 单节点树 [-1]

解题思路（主解：哈希定位 + 递归分治）：
    1. 先序遍历的首元素一定是当前（子）树的根；
    2. 在中序遍历中找到该根的位置 mid，mid 左侧 [il, mid-1] 是左子树的
       中序序列，右侧 [mid+1, ir] 是右子树的中序序列；
    3. 左子树节点数为 left_size = mid - il，于是先序序列中紧随根的
       left_size 个元素属于左子树，其余属于右子树；
    4. 对左右子树递归构造。为把"在中序中找根"降到 O(1)，预处理一次
       {值: 下标} 哈希表（题目保证无重复元素）。

时间与空间复杂度：
    主解：每个节点只被构造一次，整体 O(n) 时间；哈希表 O(n) 空间，
    递归栈深度等于树高，最坏（链状树）O(n)。
    对照解（迭代 + 显式栈）：O(n) / O(n)，无递归，规避 Python 3.12 的
    C 层递归硬上限（参考 2026-11-24 踩坑记录）。
    基准解（每次用 list.index 找根）：O(n^2) / O(n)，n 大时明显慢，
    用于对拍验证正确性。

思路对比：
    - 递归分治 + 哈希：实现最直观、代码最短，面试首选；缺点是递归深度
      等于树高，链状深树时可能触发 Python 3.12 独立于
      sys.setrecursionlimit 的 C 层递归上限。
    - 迭代显式栈：利用"前序连续段总是沿左链下行"的性质，节点依次入栈，
      当新节点的中序位置越过栈顶时说明左链到底，开始逐个弹出并把新节点
      挂到最后弹出节点的右孩子上。无递归风险，但逻辑不如递归直观。
    - 基准 O(n^2)：不建哈希、每次线性找根并切片，仅适合小规模或作为
      对拍基准。
"""

from __future__ import annotations

from typing import Optional


class TreeNode:
    """二叉树节点（LeetCode 标准定义）。"""

    def __init__(self, val: int = 0,
                 left: "Optional[TreeNode]" = None,
                 right: "Optional[TreeNode]" = None) -> None:
        self.val = val
        self.left = left
        self.right = right


def build_tree(preorder: list[int], inorder: list[int]) -> Optional[TreeNode]:
    """主解：哈希定位 + 递归分治，O(n) 时间 / O(n) 空间。"""
    if not preorder:
        return None
    # 预处理 {节点值: 中序下标}，把每次找根从 O(n) 降到 O(1)
    pos = {v: i for i, v in enumerate(inorder)}
    pre_idx = 0  # 用自增下标模拟"消费前序序列"，避免每次切列表的 O(n) 复制

    def dfs(il: int, ir: int) -> Optional[TreeNode]:
        """在中序区间 [il, ir] 上用前序当前根构造子树。"""
        nonlocal pre_idx
        if il > ir:  # 空区间：无节点
            return None
        root_val = preorder[pre_idx]  # 先序首元素即根
        root = TreeNode(root_val)
        pre_idx += 1  # 根已消费，下一个先序元素属于左子树
        mid = pos[root_val]  # 根在中序中的位置，O(1) 定位
        # 必须先递归左子树再右子树：与"前序先消费左子树"的顺序一致
        root.left = dfs(il, mid - 1)
        root.right = dfs(mid + 1, ir)
        return root

    return dfs(0, len(inorder) - 1)


def build_tree_iter(preorder: list[int], inorder: list[int]) -> Optional[TreeNode]:
    """对照解：迭代 + 显式栈，O(n) 时间 / O(n) 空间，无递归。

    性质：前序序列中除回溯外，相邻元素总是当前节点的左孩子（沿左链下行）；
    一旦新节点的中序位置不再位于栈顶左侧，说明左链到底，开始回溯。
    """
    if not preorder:
        return None
    pos = {v: i for i, v in enumerate(inorder)}  # 值 -> 中序下标
    root = TreeNode(preorder[0])
    stack: list[TreeNode] = [root]  # 栈里是"左链上还没确定右孩子的节点"
    pre_idx = 1  # pre_idx 消费前序序列

    while pre_idx < len(preorder):
        val = preorder[pre_idx]
        node = TreeNode(val)
        top = stack[-1]
        if pos[val] < pos[top.val]:
            # 新节点在中序里位于栈顶左侧 => 它是栈顶的左孩子（沿左链下行）
            top.left = node
            stack.append(node)
        else:
            # 左链到底：弹出中序位置仍在新节点左侧的节点，
            # 最后弹出的节点即为新节点的父节点（挂右孩子）
            while stack and pos[val] > pos[stack[-1].val]:
                popped = stack.pop()
            popped.right = node
            stack.append(node)
        pre_idx += 1
    return root


def build_tree_naive(preorder: list[int], inorder: list[int]) -> Optional[TreeNode]:
    """基准解：递归 + list.index 线性找根，O(n^2) 时间，仅用于对拍。"""
    if not preorder:
        return None
    root_val = preorder[0]
    mid = inorder.index(root_val)  # 线性找根，是 O(n^2) 的来源
    root = TreeNode(root_val)
    # 切片复制也贡献 O(n^2) 开销，但胜在逻辑直白
    root.left = build_tree_naive(preorder[1:1 + mid], inorder[:mid])
    root.right = build_tree_naive(preorder[1 + mid:], inorder[mid + 1:])
    return root


# ---------------- 辅助函数：序列化/比较/造数据，用于测试 ----------------

def _insert_bst(root: Optional[TreeNode], val: int) -> Optional[TreeNode]:
    """往 BST 插入一个值（仅测试用，用于生成合法的先序+中序输入）。"""
    if root is None:
        return TreeNode(val)
    if val < root.val:
        root.left = _insert_bst(root.left, val)
    else:
        root.right = _insert_bst(root.right, val)
    return root


def tree_to_level_list(root: Optional[TreeNode]) -> list[Optional[int]]:
    """按层序序列化（LeetCode 风格，缺失孩子记 None，尾部 None 裁掉）。"""
    out: list[Optional[int]] = []
    queue: list[Optional[TreeNode]] = [root]
    while queue:
        node = queue.pop(0)
        if node is None:
            out.append(None)  # 空位不再向下延伸，避免 None 无限繁殖
            continue
        out.append(node.val)
        queue.append(node.left)
        queue.append(node.right)
    while out and out[-1] is None:  # 裁掉尾部冗余 None
        out.pop()
    return out


def preorder_of(root: Optional[TreeNode]) -> list[int]:
    """先序遍历收集。"""
    if root is None:
        return []
    return [root.val] + preorder_of(root.left) + preorder_of(root.right)


def inorder_of(root: Optional[TreeNode]) -> list[int]:
    """中序遍历收集（显式栈版，避免深树递归风险）。"""
    res: list[int] = []
    stack: list[TreeNode] = []
    cur = root
    while cur or stack:
        while cur:  # 一路向左入栈
            stack.append(cur)
            cur = cur.left
        cur = stack.pop()  # 弹出最左节点
        res.append(cur.val)
        cur = cur.right  # 转向右子树
    return res


if __name__ == "__main__":
    import random
    import time

    sols = [("哈希递归", build_tree), ("迭代栈", build_tree_iter), ("O(n^2)基准", build_tree_naive)]

    # 定点用例：常规树 / 单节点 / 空树 / 全左链 / 全右链 / 左右交错
    cases = [
        ([3, 9, 20, 15, 7], [9, 3, 15, 20, 7]),
        ([-1], [-1]),
        ([], []),
        ([1, 2, 3], [3, 2, 1]),   # 整棵树只有左链
        ([1, 2, 3], [1, 2, 3]),   # 整棵树只有右链
        ([1, 2, 4, 5, 3, 6], [4, 2, 5, 1, 6, 3]),
    ]

    print("===== 定点用例（三实现 × 往返一致性） =====")
    all_pass = True
    for pre, ino in cases:
        roots = [fn(list(pre), list(ino)) for _, fn in sols]
        # 校验 1：三实现的层序序列化完全一致（互相对拍）
        levels = [tree_to_level_list(r) for r in roots]
        ok = levels[0] == levels[1] == levels[2]
        # 校验 2：构造出的树还原出的先序/中序与输入完全一致（往返一致性）
        for r in roots:
            ok = ok and preorder_of(r) == pre and inorder_of(r) == ino
        all_pass = all_pass and ok
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] pre={pre} ino={ino} -> level={levels[0]}")

    print("===== 随机对拍（1000 组，三实现一致性 + 往返还原） =====")
    rng = random.Random(20261201)
    mismatch = 0
    for _ in range(1000):
        n = rng.randint(1, 60)
        # 随机插入顺序建一棵 BST，再取其先序/中序作为题目输入（保证合法且无重复）
        root_src = None
        for v in rng.sample(range(-10_000, 10_000), n):
            root_src = _insert_bst(root_src, v)
        pre_in = preorder_of(root_src)
        in_in = inorder_of(root_src)
        roots = [fn(pre_in, in_in) for _, fn in sols]
        levels = [tree_to_level_list(r) for r in roots]
        ok = levels[0] == levels[1] == levels[2]
        for r in roots:
            ok = ok and preorder_of(r) == pre_in and inorder_of(r) == in_in
        if not ok:
            mismatch += 1
            print(f"MISMATCH pre={pre_in} ino={in_in} levels={levels}")
    all_pass = all_pass and mismatch == 0
    print(f"1000 组随机对拍，不一致组数: {mismatch}")

    print("===== 性能粗测（随机 BST，n=5000） =====")
    # 注意：不能用"升序插入"造深树做性能题——链状树高 5000 会让递归解爆栈，
    # 这里用随机插入序，树高期望 O(log n)，递归安全
    big_vals = rng.sample(range(-1_000_000, 1_000_000), 5000)
    big_root = None
    for v in big_vals:
        big_root = _insert_bst(big_root, v)
    big_pre, big_in = preorder_of(big_root), inorder_of(big_root)
    for name, fn in sols:
        t0 = time.perf_counter()
        r = fn(big_pre, big_in)
        dt = (time.perf_counter() - t0) * 1000  # 统一乘 1000，输出毫秒
        ok = inorder_of(r) == big_in and preorder_of(r) == big_pre
        print(f"n=5000 随机BST  {name:8s}  {dt:8.1f} ms  还原正确={ok}")

    print("===== 结果 =====")
    print("全部通过" if all_pass else "存在失败用例！")

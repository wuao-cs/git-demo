"""
LeetCode 5. 最长回文子串 (Longest Palindromic Substring)

难度：中等 (Medium)
标签：回文串、中心扩散、动态规划、Manacher、字符串

题目描述：
    给你一个字符串 s，找到 s 中最长的回文子串。回文串指正着读和反着读都相同的子串。
    若存在多个长度相同的最长回文子串，返回起始下标最小的那一个（最靠左）。

解题思路（中心扩散，主解 longest_palindrome）：
    回文串关于中心对称。长度为 n 的字符串共有 2n-1 个可能的中心：
    每个字符自身对应奇数长度回文，每两个相邻字符之间的缝隙对应偶数长度回文。
    以每个中心同时向左右扩散，只要两端字符相等就继续，否则停止，
    记录该中心能扩出的最大区间 [left, right]。仅当新回文严格更长时才更新答案，
    因此等长时自然保留最先遇到的（最靠左的）那个。

    其他实现：
    - longest_palindrome_dp：区间 DP。dp[left][right] 表示 s[left:right+1] 是否回文，
      转移：s[left] == s[right] 且 (长度 <= 2 或 dp[left+1][right-1])；按长度从小到大填表。
    - longest_palindrome_manacher：Manacher 算法。先在字符间插入分隔符 '#' 统一奇偶回文，
      利用已知回文的镜像对称性跳过重复比较，线性时间求出最长回文。
    - longest_palindrome_brute：暴力枚举所有子串并翻转比较，仅作为小规模对拍基准。

思路对比：
    - 中心扩散：时间 O(n^2)、空间 O(1)，实现最简、常数最小，面试首选。
    - 区间 DP：时间 O(n^2)、空间 O(n^2)，思路统一但耗空间，便于练习区间 DP。
    - Manacher：时间 O(n)、空间 O(n)，理论最优但写法较巧、常数偏大。
    - 暴力：时间 O(n^3)、空间 O(1)，仅用于小规模对拍验证正确性。

复杂度分析：
    - 中心扩散：时间 O(n^2)（2n-1 个中心，每个最多扩散 O(n) 次），空间 O(1)。
    - 区间 DP：时间 O(n^2)，空间 O(n^2)。
    - Manacher：时间 O(n)，空间 O(n)。
    - 暴力：时间 O(n^3)，空间 O(1)。
"""


def _expand(s: str, left: int, right: int) -> tuple[int, int]:
    """从 [left, right] 向两边扩散，返回最长回文的左右端点（闭区间）。"""
    while left >= 0 and right < len(s) and s[left] == s[right]:
        left -= 1
        right += 1
    # 循环结束时 left/right 已各越界一格，回退一步才是合法边界
    return left + 1, right - 1


def longest_palindrome(s: str) -> str:
    """主解：中心扩散，返回 s 中最长（并列时最靠左）的回文子串。"""
    n = len(s)
    if n == 0:
        return ""
    best_left, best_right = 0, 0
    for i in range(n):
        # 奇数长度回文：中心为字符 i
        left_odd, right_odd = _expand(s, i, i)
        # 偶数长度回文：中心为 i 与 i+1 之间的缝隙
        left_even, right_even = _expand(s, i, i + 1)
        if right_odd - left_odd > best_right - best_left:
            best_left, best_right = left_odd, right_odd
        if right_even - left_even > best_right - best_left:
            best_left, best_right = left_even, right_even
    return s[best_left : best_right + 1]


def longest_palindrome_dp(s: str) -> str:
    """对照解：区间 DP，dp[l][r] 表示 s[l:r+1] 是否回文。"""
    n = len(s)
    if n == 0:
        return ""
    dp: list[list[bool]] = [[False] * n for _ in range(n)]
    best_left, best_len = 0, 1
    for length in range(1, n + 1):  # 枚举区间长度，保证子区间已算好
        for left in range(n - length + 1):
            right = left + length - 1
            if s[left] == s[right] and (length <= 2 or dp[left + 1][right - 1]):
                dp[left][right] = True
                if length > best_len:  # 严格大于才更新，等长保留靠左者
                    best_len, best_left = length, left
    return s[best_left : best_left + best_len]


def longest_palindrome_manacher(s: str) -> str:
    """对照解：Manacher 算法，插入 '#' 统一奇偶，线性时间求最长回文。"""
    if not s:
        return ""
    t = "#" + "#".join(s) + "#"  # 长度 2n+1，回文中心必落在某个下标上
    size = len(t)
    radius = [0] * size  # radius[i]：以 i 为中心，t[i-r : i+r] 是回文（r = radius[i]-1）
    center = right = 0
    for i in range(size):
        if i < right:  # i 落在已知回文内，用镜像位置的半径加速
            mirror = 2 * center - i
            radius[i] = min(right - i, radius[mirror])
        # 从当前半径继续向外扩（注意越界判断）
        while i + radius[i] < size and i - radius[i] >= 0 and t[i + radius[i]] == t[i - radius[i]]:
            radius[i] += 1
        if i + radius[i] > right:  # 更新已知的最右回文边界
            center, right = i, i + radius[i]
    max_radius = max(radius)
    c = radius.index(max_radius)  # 取第一个（最靠左）的最长回文中心
    span = max_radius - 1  # 实际向外扩张的格数，即原串中的回文长度
    start = (c - span) // 2  # 分隔符串坐标换算回原串下标
    return s[start : start + span]


def longest_palindrome_brute(s: str) -> str:
    """基准：暴力枚举，从长到短找第一个回文，用于小规模对拍。"""
    n = len(s)
    best = ""
    for left in range(n):
        for right in range(n, left, -1):
            candidate = s[left:right]
            if len(candidate) <= len(best):  # 后续更短，无需再查
                break
            if candidate == candidate[::-1]:
                best = candidate  # 从长到短，第一个即为该起点的最长回文
                break
    return best


if __name__ == "__main__":
    # 定点用例：(输入, 期望的最长回文子串)。期望均为各实现约定的「并列取最靠左」。
    cases: list[tuple[str, str]] = [
        ("babad", "bab"),                 # 官方示例：bab 与 aba 等长，取靠左的 bab
        ("cbbd", "bb"),                   # 官方示例：偶数长度回文
        ("a", "a"),                       # 单字符边界
        ("ac", "a"),                      # 无长度 >=2 的回文，取首字符
        ("", ""),                         # 空串边界
        ("abb", "bb"),                    # 结尾处的偶数回文
        ("aaaa", "aaaa"),                 # 全相同字符，最长即整串
        ("forgeeksskeegfor", "geeksskeeg"),  # 经典长偶数回文
        ("abacdfgdcaba", "aba"),          # 首尾各一个 aba，取靠左
        ("aacabdkacaa", "aca"),           # 多段候选，取靠左的最长
    ]

    implementations = [
        ("中心扩散", longest_palindrome),
        ("区间DP", longest_palindrome_dp),
        ("Manacher", longest_palindrome_manacher),
        ("暴力基准", longest_palindrome_brute),
    ]

    all_passed = True
    for text, expected in cases:
        results = [fn(text) for _, fn in implementations]
        ok = all(r == expected for r in results)
        all_passed = all_passed and ok
        print(f"s={text!r:24} expected={expected!r:14} -> {results} {'OK' if ok else 'FAIL'}")

    # 随机对拍：四解结果必须完全一致（含空串与重复字符）
    import random

    random.seed(20261220)
    for _ in range(3000):
        text = "".join(random.choice("abcABC12") for _ in range(random.randint(0, 30)))
        r1 = longest_palindrome(text)
        r2 = longest_palindrome_dp(text)
        r3 = longest_palindrome_manacher(text)
        r4 = longest_palindrome_brute(text)
        if not (r1 == r2 == r3 == r4):
            all_passed = False
            print(f"随机对拍不一致: s={text!r}, {r1!r} {r2!r} {r3!r} {r4!r}")
            break
    print(f"随机对拍 3000 组: {'全部一致' if all_passed else '发现不一致'}")

    # 简要性能对比：随机串上中心扩散与 Manacher 各跑一次
    import time

    big = "".join(random.choice("abcdefgh") for _ in range(200000))
    t0 = time.perf_counter()
    longest_palindrome(big)
    t1 = time.perf_counter()
    longest_palindrome_manacher(big)
    t2 = time.perf_counter()
    print(f"n=200000 随机串: 中心扩散 {(t1 - t0) * 1000:.1f} ms, Manacher {(t2 - t1) * 1000:.1f} ms")

    print("全部用例通过" if all_passed else "存在失败用例")

r"""
LeetCode 28：找出字符串中第一个匹配项的下标（Find the Index of the First Occurrence in a String）
难度：中等（Medium）
标签：字符串、双指针、KMP、前缀函数

题目描述：
    给定两个字符串 haystack 和 needle，请在 haystack 中找出 needle 的第一个匹配位置。
    如果 needle 是 haystack 的子串，返回匹配的起始下标；否则返回 -1。
    规定空字符串 needle 匹配任意字符串的起点，即返回 0。

解题思路：
    1. 先对 needle 求前缀函数 pi。pi[i] 表示 needle[:i+1] 中「最长相等真前缀与真后缀」的长度。
    2. 匹配 haystack 时，j 表示当前已匹配的 needle 字符数。
       文本字符与 needle[j] 相等则 j 加一；j 到达 needle 长度时说明匹配成功。
    3. 失配时利用 pi[j-1] 回退 j，而不是回到文本开头重新比较，因此不会重复扫描文本。
    4. 关键注释：j 是已匹配长度，只有 j > 0 时才能访问 pi[j-1]，且回退后仍可能继续失配。

思路对比：
    朴素双指针法最坏时间复杂度 O(n*m)，空间 O(1)；KMP 用额外前缀表换取 O(n+m) 时间。
    本文件提供 KMP 主解和朴素双指针对照实现，二者都处理空模式串。

复杂度分析（n = len(haystack)，m = len(needle)）：
    时间复杂度：O(n+m)；构建前缀表 O(m)，扫描文本 O(n)。
    空间复杂度：O(m)，用于存储长度为 m 的前缀函数数组。
"""


def build_prefix_table(pattern: str) -> list[int]:
    """构建前缀函数表：pi[i] 为 pattern[:i + 1] 的最长相等真前后缀长度。"""
    pi: list[int] = [0] * len(pattern)
    matched: int = 0  # 当前最长相等真前后缀的长度，同时是下一处比较的位置

    for i in range(1, len(pattern)):
        while matched > 0 and pattern[i] != pattern[matched]:
            # 失配后复用已经算出的前后缀信息，避免从头比较。
            matched = pi[matched - 1]

        if pattern[i] == pattern[matched]:
            matched += 1

        pi[i] = matched

    return pi


def str_str_kmp(haystack: str, needle: str) -> int:
    """使用 KMP 返回 needle 在 haystack 中的首个起始下标，未找到返回 -1。"""
    if not needle:
        return 0
    if len(needle) > len(haystack):
        return -1

    pi: list[int] = build_prefix_table(needle)
    matched: int = 0

    for i, char in enumerate(haystack):
        while matched > 0 and char != needle[matched]:
            matched = pi[matched - 1]

        if char == needle[matched]:
            matched += 1

        # matched 不会超过 needle 长度：到达 m 时立即返回，下一轮不会越界。
        if matched == len(needle):
            return i - matched + 1

    return -1


def str_str_naive(haystack: str, needle: str) -> int:
    """朴素双指针对照实现：每个起点独立比较，用于验证 KMP 的正确性。"""
    for start in range(len(haystack) - len(needle) + 1):
        for offset in range(len(needle)):
            if haystack[start + offset] != needle[offset]:
                break
        else:
            return start
    return -1


if __name__ == "__main__":
    # 官方示例、空模式、无匹配、自重叠前缀，以及单字符边界。
    cases: list[tuple[str, str, int]] = [
        ("sadbutsad", "sad", 0),
        ("leetcode", "leeto", -1),
        ("hello", "ll", 2),
        ("", "", 0),
        ("abc", "", 0),
        ("abc", "abcd", -1),
        ("aaaaa", "bba", -1),
        ("a", "a", 0),
        ("a", "b", -1),
        ("abababcabababc", "ababc", 2),
        ("mississippi", "issip", 4),
    ]
    # 覆盖典型场景；自重叠用例专门检查失配时的前缀回退。
    for haystack, needle, expected in cases:
        actual: int = str_str_kmp(haystack, needle)
        baseline: int = str_str_naive(haystack, needle)
        assert actual == expected, (haystack, needle, expected, actual)
        assert baseline == actual, (haystack, needle, actual, baseline)
        print(f"PASS haystack={haystack!r}, needle={needle!r}, index={actual}")

    print(f"\n全部 {len(cases)} 个用例通过；前缀表示例 {build_prefix_table('ababc')}")

"""
LC 1143. 最长公共子序列（Longest Common Subsequence）

难度：中等
标签：动态规划、字符串、二维 DP

题目描述：
    给定两个字符串 text1 和 text2，返回它们最长公共子序列的长度。
    子序列可以由原字符串删除若干个字符得到，但剩余字符的相对顺序不能改变。
    例如 "ace" 是 "abcde" 的子序列，但 "aec" 不是。

解题思路：
    1. 定义 dp[i][j]：text1 的前 i 个字符与 text2 的前 j 个字符的最长公共子序列长度。
    2. 若 text1[i-1] == text2[j-1]，则一定可以把该字符接到两个前缀的公共子序列后：
       dp[i][j] = dp[i-1][j-1] + 1。
    3. 若两个字符不同，则分别尝试放弃 text1 或 text2 的末尾字符：
       dp[i][j] = max(dp[i-1][j], dp[i][j-1])。
    4. 只需要子序列长度时，用滚动数组把空间从 O(n*m) 降到 O(min(n, m))。
       如果需要还原具体子序列，则必须保留完整二维表，以便从右下角回溯。

时间复杂度：
    - 长度计算：O(n*m)，其中 n、m 分别为两个字符串的长度。
    - 子序列还原：O(n*m)。

空间复杂度：
    - 长度计算（滚动数组）：O(min(n, m))。
    - 子序列还原（完整二维表）：O(n*m)。

思路对比：
    - 暴力枚举所有子序列：指数级复杂度，不适合作为主解。
    - 完整二维 DP：直观，且便于还原答案，但空间开销较大。
    - 滚动数组 DP：只关心长度时更省空间，是本文件的主实现。
"""


def longest_common_subsequence(text1: str, text2: str) -> int:
    """返回两个字符串的最长公共子序列长度，空间复杂度 O(min(n, m))。"""
    if not text1 or not text2:
        return 0

    # 让 text2 始终是较短的字符串，从而让滚动数组更短。
    if len(text1) < len(text2):
        text1, text2 = text2, text1

    previous = [0] * (len(text2) + 1)

    for char1 in text1:
        current = [0] * (len(text2) + 1)
        for column, char2 in enumerate(text2, start=1):
            if char1 == char2:
                # 末尾字符匹配时，长度来自左上角状态。
                current[column] = previous[column - 1] + 1
            else:
                # 末尾字符不匹配时，取放弃任一侧末尾字符中的较优结果。
                current[column] = max(previous[column], current[column - 1])
        previous = current

    return previous[-1]


def longest_common_subsequence_text(text1: str, text2: str) -> str:
    """返回一个最长公共子序列；若有多个等长答案，返回其中任意一个。"""
    rows = len(text1)
    columns = len(text2)
    dp = [[0] * (columns + 1) for _ in range(rows + 1)]

    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            if text1[row - 1] == text2[column - 1]:
                dp[row][column] = dp[row - 1][column - 1] + 1
            else:
                dp[row][column] = max(
                    dp[row - 1][column],
                    dp[row][column - 1],
                )

    # 从右下角回溯；相等字符一定属于某个最优解。
    characters: list[str] = []
    row, column = rows, columns
    while row > 0 and column > 0:
        if text1[row - 1] == text2[column - 1]:
            characters.append(text1[row - 1])
            row -= 1
            column -= 1
        elif dp[row - 1][column] >= dp[row][column - 1]:
            row -= 1
        else:
            column -= 1

    return "".join(reversed(characters))


def _is_subsequence(candidate: str, source: str) -> bool:
    """判断 candidate 是否为 source 的子序列，用于校验回溯结果。"""
    position = 0
    for character in source:
        if position < len(candidate) and character == candidate[position]:
            position += 1
    return position == len(candidate)


def _check_case(text1: str, text2: str, expected: int) -> None:
    actual = longest_common_subsequence(text1, text2)
    assert actual == expected, (
        f"最长公共子序列长度计算错误：{text1!r}, {text2!r}，"
        f"期望 {expected}，实际 {actual}"
    )
    print(f"长度用例通过：{text1!r}, {text2!r} -> {actual}")


if __name__ == "__main__":
    # 覆盖官方示例、完全相同、完全无公共字符、空串和重复字符等边界情况。
    length_cases = [
        ("abcde", "ace", 3),
        ("abc", "abc", 3),
        ("abc", "def", 0),
        ("", "abc", 0),
        ("aggtab", "gxtxayb", 4),
        ("aaaa", "aa", 2),
    ]
    for text1, text2, expected in length_cases:
        _check_case(text1, text2, expected)

    # 额外验证完整 DP 的回溯结果确实是两个输入字符串的公共子序列。
    reconstruction_cases = [
        ("abcde", "ace"),
        ("aggtab", "gxtxayb"),
        ("abc", "def"),
        ("", "abc"),
    ]
    for text1, text2 in reconstruction_cases:
        subsequence = longest_common_subsequence_text(text1, text2)
        expected_length = longest_common_subsequence(text1, text2)
        assert len(subsequence) == expected_length
        assert _is_subsequence(subsequence, text1)
        assert _is_subsequence(subsequence, text2)
        print(f"回溯用例通过：{text1!r}, {text2!r} -> {subsequence!r}")

    print("全部测试通过。")

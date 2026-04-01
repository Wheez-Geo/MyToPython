"""
My语言 → Python 转换器
将通达信/同花顺风格的 My 语言指标公式转换为 Python (My.py) 语法
"""

import re
import sys


# My.py 中已实现的所有函数名（需要加 My. 前缀）
MY_FUNCTIONS = {
    # 数学工具
    "RD", "RET", "ABS", "LN", "POW", "SQRT", "SIN", "COS", "TAN",
    "MAX", "MIN", "IF", "AND", "OR", "NOT",
    # 序列操作
    "REF", "DIFF", "STD", "SUM", "CONST",
    "HHV", "HV", "LLV", "LV",
    # 统计/回归
    "AVEDEV", "SLOPE", "FORCAST", "LAST",
    # 均线类
    "MA", "EMA", "SMA", "WMA", "DMA",
    # 条件/逻辑
    "COUNT", "EVERY", "EXIST", "FILTER",
    # 信号
    "CROSS", "LONGCROSS", "HHVBARS", "LLVBARS", "BARSLAST",
    "BARSLASTCOUNT", "BARSSINCEN",
    "VALUEWHEN", "BETWEEN", "TOPRANGE", "LOWRANGE",
    # 技术指标
    "MACD", "KDJ", "RSI", "BOLL", "ATR", "BIAS", "CCI", "PSY", "BBI",
    "BRAR", "CR", "EMV", "OBV", "MFI", "ASI", "XSII",
    "DMI", "DPO", "DFMA", "MTM", "MASS", "ROC", "EXPMA",
    "TRIX", "VR", "WR", "SAR",
    "TAQ", "KTN", "GOLD_FINGER",
}

# 内置变量（行情数据），不加 My. 前缀
BUILTIN_VARS = {
    "OPEN", "CLOSE", "HIGH", "LOW", "VOL", "VOLUME",
    "AMOUNT", "O", "C", "H", "L", "V",
}

# 仅用于显示/绘图的指令行（整行跳过，转为注释）
_DRAW_LINE_RE = re.compile(
    r"^(DRAWTEXT|STICKLINE|DRAWARROW|DRAWICON|DRAWLINE|DRAWKLINE)\s*\(",
    re.IGNORECASE,
)

# 颜色/线型后缀：,COLORRED / ,COLOR99FF33 / ,LINETHICK3 / ,COLORSTICK 等
# 出现在赋值右侧末尾，属于绘图指令，应当剥离
_COLOR_SUFFIX_RE = re.compile(
    r",\s*(?:COLOR(?:[0-9A-Fa-f]{6}|[A-Z]+)|LINETHICK\d+|COLORSTICK|NODRAW|NOTEXT|DRAWABOVE|DRAWBELOW)\b.*$",
    re.IGNORECASE,
)


def my_to_python(formula: str) -> str:
    """
    将单行 My 语言公式转换为 Python 语法。

    支持：
    - 赋值  VAR:=EXPR  →  VAR = EXPR
    - 输出  NAME:EXPR  →  NAME = EXPR
    - 函数  FUNC(...)  →  My.FUNC(...)
    - 运算符 AND/OR/NOT → &  |  ~
    - 注释  { ... }    → # ...
    - DRAWNULL         → np.nan
    - 颜色/线型后缀     → 自动剥离
    - 末尾分号          → 自动去除

    Args:
        formula: My 语言单行公式字符串

    Returns:
        Python 语法字符串
    """
    line = formula.strip()

    # 去除末尾分号
    if line.endswith(";"):
        line = line[:-1].strip()

    # 去除花括号注释 {comment}
    line = re.sub(r"\{[^}]*\}", "", line).strip()

    # 处理赋值符号，将右侧单独取出以便剥离颜色后缀
    if ":=" in line:
        lhs, rhs = line.split(":=", 1)
        lhs = lhs.strip()
        rhs = rhs.strip()
    elif re.match(r"^[A-Za-z_\u4e00-\u9fff][A-Za-z0-9_\u4e00-\u9fff]*\s*:", line):
        # NAME:EXPR 形式（输出指标行）
        colon_idx = line.index(":")
        lhs = line[:colon_idx].strip()
        rhs = line[colon_idx + 1:].strip()
    else:
        lhs = None
        rhs = line

    # 剥离右侧末尾的颜色/线型后缀（如 ,COLORRED,LINETHICK3）
    rhs = _COLOR_SUFFIX_RE.sub("", rhs).strip()

    rhs = _convert_expr(rhs)

    if lhs is not None:
        return f"{lhs} = {rhs}"
    else:
        return rhs


def _convert_expr(expr: str) -> str:
    """转换表达式部分：函数名加前缀、运算符替换、DRAWNULL→np.nan 等"""

    # 1. DRAWNULL → np.nan
    expr = re.sub(r"\bDRAWNULL\b", "np.nan", expr)

    # 2. 将 My 函数名替换为 My.FUNC_NAME 形式
    #    匹配：大写函数名 + 可选空白 + (，整体替换（含括号）
    def replace_func(m):
        name = m.group(1)
        if name in MY_FUNCTIONS:
            return f"My.{name}("
        return m.group(0)

    expr = re.sub(r"\b([A-Z][A-Z0-9]*)\s*\(", replace_func, expr)

    # 3. 运算符：AND / OR / NOT（独立单词，非函数调用形式）
    #    My.AND(...) 已在上一步处理，这里只处理中缀写法 A AND B
    expr = re.sub(r"\bAND\b", "&", expr)
    expr = re.sub(r"\bOR\b", "|", expr)
    expr = re.sub(r"\bNOT\b", "~", expr)

    return expr


def convert_block(text: str) -> str:
    """
    批量转换多行 My 语言公式块。

    Args:
        text: 多行 My 语言字符串

    Returns:
        转换后的多行 Python 字符串
    """
    lines = text.strip().splitlines()
    result_lines = []

    for raw_line in lines:
        line = raw_line.strip()

        # 空行保留
        if not line:
            result_lines.append("")
            continue

        # 整行注释（// 或 # 开头）
        if line.startswith("//") or line.startswith("#"):
            result_lines.append("# " + line.lstrip("/#").strip())
            continue

        # 绘图指令行（DRAWTEXT / STICKLINE 等）→ 注释保留，不报错
        if _DRAW_LINE_RE.match(line):
            clean = line.rstrip(";").strip()
            result_lines.append(f"# [绘图指令，已跳过] {clean}")
            continue

        try:
            converted = my_to_python(line)
            result_lines.append(converted)
        except Exception as e:
            # 转换失败保留原行并注释说明
            result_lines.append(f"# [转换失败] {line}  # Error: {e}")

    return "\n".join(result_lines)


# 公开别名：README 中使用的是 convert
convert = convert_block


# ---------------------------------------------------------------------------
# CLI / 交互入口
# ---------------------------------------------------------------------------

def interactive():
    print("=" * 60)
    print("  My 语言 → Python 转换器")
    print("  基于 MyTT 库扩展实现（My.py）")
    print("=" * 60)
    print("输入 My 语言公式，按回车转换。")
    print("输入多行时请以空行结束；输入 'q' 退出。\n")

    while True:
        print("请输入 My 语言公式（多行以空行结束，'q' 退出）：")
        lines = []
        while True:
            try:
                line = input()
            except EOFError:
                break
            if line.strip().lower() == "q":
                print("再见！")
                return
            if line == "" and lines:
                break
            lines.append(line)

        if not lines:
            continue

        formula_block = "\n".join(lines)
        print("\n转换结果：")
        print("-" * 40)
        print(convert_block(formula_block))
        print("-" * 40 + "\n")


def convert_file(path: str) -> str:
    """读取文件并转换"""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    return convert_block(text)


if __name__ == "__main__":
    # 文件转换模式：python my_to_python.py input.txt [output.py]
    if len(sys.argv) >= 2:
        input_path = sys.argv[1]
        result = convert_file(input_path)
        if len(sys.argv) >= 3:
            output_path = sys.argv[2]
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(result)
            print(f"已写入 {output_path}")
        else:
            print(result)
        sys.exit(0)

    # 示例演示
    examples = [
        "VY:=SMA((CLOSE-LLV(LOW,18))/(HHV(HIGH,18)-LLV(LOW,18))*100,6,1);",
        "L2:SMA(0.618*REF(VY,1)+0.328*VY,4,1);",
        "L3:MA(L2,5);",
        "VAR1:=LLV(LOW,34);",
        "VAR2:=HHV(HIGH,30);",
        "VAR3:=REF(CLOSE,1);",
        "VAR4:=EMA((CLOSE-VAR1)/(VAR2-VAR1),3)*100;",
        "主力:IF(SMA(MAX(CLOSE-VAR3,0),8,1)/SMA(ABS(CLOSE-VAR3),8,1)*100>80,80,SMA(MAX(CLOSE-VAR3,0),8,1)/SMA(ABS(CLOSE-VAR3),8,1)*100),COLORRED;",
        "P1:=IF(CROSS(84,主力),82,90),COLOR99FF33;",
        "DRAWTEXT(CROSS(EMA(CLOSE,5),EMA(CLOSE,15)),LOW,'开多'),COLORWHITE;",
        "STICKLINE(AA,HIGH,MAX(CLOSE,OPEN),0,0),COLORRED;",
    ]

    print("=" * 60)
    print("  My 语言 → Python 转换示例")
    print("=" * 60)
    for ex in examples:
        result = my_to_python(ex) if not _DRAW_LINE_RE.match(ex.strip()) else f"# [绘图指令，已跳过] {ex}"
        print(f"  输入: {ex}")
        print(f"  输出: {result}")
        print()

    print("=" * 60)
    print("批量转换示例：")
    print("=" * 60)
    block = "\n".join(examples)
    print(convert_block(block))

    print("\n" + "=" * 60)
    interactive()

# MyToPython

> 将通达信「My 语言」指标公式自动转换为 Python（`My.py`）语法的转换器。

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 项目简介

本项目基于 **[MyTT](https://github.com/mpquant/MyTT)** 库进行完善与扩展。MyTT 是一个将通达信公式翻译为 Python 的开源库，本项目在其基础上修复并完善了MyTT的一些错误计算逻辑。以及新增了**自动语法转换器**，让用户只需粘贴 My 语言代码，即可自动得到对应的 Python 调用形式。

---

## 功能特性

- ✅ 支持 My 语言中的 `:=` 中间变量赋值和 `:` 输出变量赋值
- ✅ 自动为函数调用加上 `My.` 前缀（如 `SMA` → `My.SMA`）
- ✅ 保留价格序列变量原样（`CLOSE`、`HIGH`、`LOW`、`OPEN` 等）
- ✅ 自动去除颜色样式后缀（`COLORRED`、`LINETHICK3` 等绘图指令）
- ✅ 支持多行批量转换，兼容分号分隔的多语句格式
- ✅ 支持中文变量名
- ✅ 命令行交互模式 & 文件转换模式
- ✅ 可作为 Python 模块直接 `import` 使用

---

## 快速开始

### 安装依赖

```bash
pip install numpy pandas
```

### 转换示例

**My 语言输入：**

```
VY:=SMA((CLOSE-LLV(LOW,18))/(HHV(HIGH,18)-LLV(LOW,18))*100,6,1);
L2:SMA(0.618*REF(VY,1)+0.328*VY,4,1);
L3:MA(L2,5);
```

**自动转换输出：**

```python
VY = My.SMA((CLOSE - My.LLV(LOW, 18)) / (My.HHV(HIGH, 18) - My.LLV(LOW, 18)) * 100, 6, 1)
L2 = My.SMA(0.618 * My.REF(VY, 1) + 0.328 * VY, 4, 1)
L3 = My.MA(L2, 5)
```

---

## 使用方式

### 1. 作为 Python 模块使用

```python
from my_to_python import convert

source = """
VAR1:=LLV(LOW,34);
VAR2:=HHV(HIGH,30);
VAR4:=EMA((CLOSE-VAR1)/(VAR2-VAR1),3)*100;
主力:IF(SMA(MAX(CLOSE-REF(CLOSE,1),0),8,1)/SMA(ABS(CLOSE-REF(CLOSE,1)),8,1)*100>80,80,SMA(MAX(CLOSE-REF(CLOSE,1),0),8,1)/SMA(ABS(CLOSE-REF(CLOSE,1)),8,1)*100),COLORRED;
"""

result = convert(source)
print(result)
```

**输出：**

```python
VAR1 = My.LLV(LOW, 34)
VAR2 = My.HHV(HIGH, 30)
VAR4 = My.EMA((CLOSE - VAR1) / (VAR2 - VAR1), 3) * 100
主力 = My.IF(My.SMA(My.MAX(CLOSE - My.REF(CLOSE, 1), 0), 8, 1) / My.SMA(My.ABS(CLOSE - My.REF(CLOSE, 1)), 8, 1) * 100 > 80, 80, My.SMA(My.MAX(CLOSE - My.REF(CLOSE, 1), 0), 8, 1) / My.SMA(My.ABS(CLOSE - My.REF(CLOSE, 1)), 8, 1) * 100)
```

### 2. 命令行交互模式

```bash
python my_to_python.py
```

启动后按提示粘贴 My 语言代码，按 `Ctrl+D`（Unix）或 `Ctrl+Z+Enter`（Windows）触发转换，输入 `q` 退出。

### 3. 文件转换模式

```bash
python my_to_python.py my_formula.txt
```

将 `my_formula.txt` 中的 My 语言代码转换后输出到终端，可重定向到文件：

```bash
python my_to_python.py my_formula.txt > output.py
```

---

## My 语言语法对照表

| My 语言 | Python（My.py） | 说明 |
|---|---|---|
| `VAR:=EXPR` | `VAR = EXPR` | 中间变量赋值 |
| `NAME:EXPR` | `NAME = EXPR` | 输出/显示变量 |
| `SMA(S,N,M)` | `My.SMA(S, N, M)` | 平滑移动平均 |
| `EMA(S,N)` | `My.EMA(S, N)` | 指数移动平均 |
| `MA(S,N)` | `My.MA(S, N)` | 简单移动平均 |
| `HHV(S,N)` | `My.HHV(S, N)` | N 周期最高值 |
| `LLV(S,N)` | `My.LLV(S, N)` | N 周期最低值 |
| `REF(S,N)` | `My.REF(S, N)` | 引用 N 周期前的值 |
| `CROSS(A,B)` | `My.CROSS(A, B)` | 金叉判断 |
| `IF(C,A,B)` | `My.IF(C, A, B)` | 条件选择 |
| `CLOSE` / `HIGH` 等 | `CLOSE` / `HIGH` 等 | 价格变量，不加前缀 |
| `,COLORRED` 等 | *(自动忽略)* | 颜色/样式后缀 |

---

## 支持的函数列表

转换器支持以下所有 `My.py` 函数的自动识别与前缀添加：

**核心数学函数：** `ABS` · `LN` · `POW` · `SQRT` · `SIN` · `COS` · `TAN` · `MAX` · `MIN` · `RD` · `RET`

**逻辑函数：** `IF` · `AND` · `OR` · `NOT`

**序列统计函数：** `REF` · `DIFF` · `STD` · `SUM` · `CONST` · `COUNT` · `EVERY` · `EXIST`

**极值函数：** `HHV` · `HV` · `LLV` · `LV` · `HHVBARS` · `LLVBARS`

**均线函数：** `MA` · `EMA` · `SMA` · `WMA` · `DMA` · `AVEDEV`

**信号函数：** `CROSS` · `LONGCROSS` · `BARSLAST` · `BARSLASTCOUNT` · `BARSSINCEN` · `FILTER` · `LAST` · `VALUEWHEN` · `BETWEEN` · `TOPRANGE` · `LOWRANGE`

**回归函数：** `SLOPE` · `FORCAST`

**技术指标：** `MACD` · `KDJ` · `RSI` · `BOLL` · `ATR` · `BBI`

---

## 项目结构

```
MyToPython/
├── My.py              # My 函数库（基于 MyTT 完善）
├── my_to_python.py    # My 语言 → Python 语法转换器
└── README.md
```

---

## 致谢

本项目在 **[MyTT（My Trading Tool）](https://github.com/mpquant/MyTT)** 的基础上进行完善与扩展。MyTT 是由 [mpquant](https://github.com/mpquant) 开发的开源量化工具库，实现了通达信公式到 Python 的核心函数翻译，为国内量化交易者提供了极大便利。

---

## License

MIT License
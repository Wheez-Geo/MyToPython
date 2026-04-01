import numpy as np
import pandas as pd

class My:
    @staticmethod
    def _ensure_array(data):
        """确保输入数据为numpy数组"""
        if isinstance(data, (list, tuple)):
            return np.array(data)
        elif isinstance(data, pd.Series):
            return data.values
        elif isinstance(data, np.ndarray):
            return data
        else:
            return np.array([data])

    @staticmethod
    def _ensure_series(data):
        """确保输入数据为pandas Series"""
        if isinstance(data, pd.Series):
            return data
        elif isinstance(data, (list, tuple, np.ndarray)):
            return pd.Series(data)
        else:
            return pd.Series([data])

    # ------------------ 0级:核心工具函数 ------------------
    @staticmethod
    def RD(N, D=2):
        """四舍五入取D位小数"""
        N = My._ensure_array(N)
        return np.round(N, D)

    @staticmethod
    def RET(S, N=1):
        """返回序列倒数第N个值,默认返回最后一个"""
        S = My._ensure_array(S)
        return S[-N]

    @staticmethod
    def ABS(S):
        """返回N的绝对值"""
        S = My._ensure_array(S)
        return np.abs(S)

    @staticmethod
    def LN(S):
        """求底是e的自然对数"""
        S = My._ensure_array(S)
        return np.log(S)

    @staticmethod
    def POW(S, N):
        """求S的N次方"""
        S = My._ensure_array(S)
        return np.power(S, N)

    @staticmethod
    def SQRT(S):
        """求S的平方根"""
        S = My._ensure_array(S)
        return np.sqrt(S)

    @staticmethod
    def SIN(S):
        """求S的正弦值(弧度)"""
        S = My._ensure_array(S)
        return np.sin(S)

    @staticmethod
    def COS(S):
        """求S的余弦值(弧度)"""
        S = My._ensure_array(S)
        return np.cos(S)

    @staticmethod
    def TAN(S):
        """求S的正切值(弧度)"""
        S = My._ensure_array(S)
        return np.tan(S)

    @staticmethod
    def MAX(S1, S2):
        """序列max"""
        S1 = My._ensure_array(S1)
        S2 = My._ensure_array(S2)
        return np.maximum(S1, S2)

    @staticmethod
    def MIN(S1, S2):
        """序列min"""
        S1 = My._ensure_array(S1)
        S2 = My._ensure_array(S2)
        return np.minimum(S1, S2)

    @staticmethod
    def IF(S, A, B):
        """序列布尔判断 return=A if S==True else B"""
        S = My._ensure_array(S)
        A = My._ensure_array(A)
        B = My._ensure_array(B)
        return np.where(S, A, B)

    @staticmethod
    def AND(S1, S2):
        """逻辑与运算"""
        S1 = My._ensure_array(S1)
        S2 = My._ensure_array(S2)
        return np.logical_and(S1, S2)

    @staticmethod
    def OR(S1, S2):
        """逻辑或运算"""
        S1 = My._ensure_array(S1)
        S2 = My._ensure_array(S2)
        return np.logical_or(S1, S2)

    @staticmethod
    def NOT(S):
        """逻辑非运算"""
        S = My._ensure_array(S)
        return np.logical_not(S)

    @staticmethod
    def REF(S, N=1):
        """引用S在N个周期前的值
        支持N为单个数值或列表:
        - 当N为数值时:引用S在N个周期前的值
        - 当N为列表时:每个位置使用对应的N值引用对应周期前的值

        注:
        1.当N为有效值,但当前的k线数不足N根,返回空值
        2.N为0时返回当前S值
        3.N为空值时返回空值
        """
        S = My._ensure_series(S)

        # 如果N是列表,进行逐元素引用
        if isinstance(N, (list, np.ndarray)):
            N_array = np.array(N)
            result = np.full(len(S), np.nan)

            for i in range(len(S)):
                if i < len(N_array) and not pd.isna(N_array[i]):
                    shift_value = int(N_array[i])

                    # N为0时返回当前S值
                    if shift_value == 0:
                        result[i] = S.iloc[i]
                    # 当N为有效值,但当前的k线数不足N根,返回空值
                    elif i < shift_value:
                        result[i] = np.nan
                    else:
                        result[i] = S.iloc[i - shift_value]
                else:
                    # N为空值时返回空值
                    result[i] = np.nan

            return result
        else:
            # 单个数值的情况：用 pd.isna 兼容 int/float/None/np.nan
            if pd.isna(N):
                return np.full(len(S), np.nan)
            elif N == 0:
                # N为0时返回当前S值
                return S.values
            else:
                # 对序列整体下移N位
                return S.shift(int(N)).values

    @staticmethod
    def DIFF(S, N=1):
        """前一个值减后一个值,前面会产生nan"""
        S = My._ensure_series(S)
        return S.diff(N).values

    @staticmethod
    def STD(S, N, ddof=1):
        """求序列的N日标准差,返回序列"""
        S = My._ensure_series(S)
        # 确保N是整数,如果是浮点数则四舍五入
        N = int(round(N))
        return S.rolling(N).std(ddof=ddof).values

    @staticmethod
    def SUM(S, N):
        """对序列求N天累计和,返回序列 N=0对序列所有依次求和"""
        S_series = My._ensure_series(S)
        # 标量窗口: 直接使用 pandas 计算
        if not isinstance(N, (list, np.ndarray, pd.Series)):
            window = int(round(N))
            if window > 0:
                return S_series.rolling(window).sum().values
            else:
                return S_series.cumsum().values
        # 向量窗口: 对每个位置使用对应窗口长度进行求和
        N_arr = My._ensure_array(N).astype(int)
        values = S_series.values.astype(float)
        n = len(values)
        # 前缀和加速区间求和
        csum = np.concatenate(([0.0], np.cumsum(values)))
        out = np.zeros(n, dtype=float)
        for i in range(n):
            k = N_arr[i] if i < len(N_arr) else N_arr[-1]
            # N<=0 表示从第一个有效值累计到当前; N>i+1 则退化为从起点到当前
            if k <= 0 or k > i + 1:
                start_idx = 0
            else:
                start_idx = i + 1 - k
            out[i] = csum[i + 1] - csum[start_idx]
        return out

    @staticmethod
    def CONST(S):
        """返回序列S最后的值组成常量序列"""
        S = My._ensure_array(S)
        return np.full(len(S), S[-1])

    @staticmethod
    def HHV(S, N):
        """求X在N个周期内的最高值
        支持N为单个数值或列表:
        - 当N为数值时:求X在N个周期内的最高值
        - 当N为列表时:每个位置使用对应的N值求对应周期内的最高值

        注:
        1.N包含当前k线
        2.若N为0则从第一个有效值开始算起
        3.当N为有效值,但当前的k线数不足N根,按照实际的根数计算
        4.N为空值时,返回空值
        5.N可以是列表
        """
        S = My._ensure_series(S)
        series_length = len(S)

        # 单个数值的情况 - 尽可能使用pandas原生的向量化操作
        if not isinstance(N, (list, np.ndarray)):
            if pd.isna(N) or N is None:
                # N为空值时,返回空值
                return np.full(series_length, np.nan)
            elif N == 0:
                # 若N为0则从第一个有效值开始算起
                # 使用pandas的expanding窗口函数替代手动循环
                return S.expanding().max().values
            else:
                # 处理单个数值N的情况,使用pandas的rolling窗口函数
                return S.rolling(window=int(N), min_periods=1).max().values
        else:
            # 如果N是列表,进行向量化优化的逐元素计算
            N_array = np.asarray(N)
            result = np.full(series_length, np.nan)

            # 预先处理N数组,确保长度匹配
            if len(N_array) < series_length:
                # 如果N数组长度不足,用最后一个值填充
                last_N = N_array[-1] if len(N_array) > 0 else np.nan
                extended_N = np.full(series_length, last_N)
                extended_N[: len(N_array)] = N_array
                N_array = extended_N
            elif len(N_array) > series_length:
                # 如果N数组过长,截断
                N_array = N_array[:series_length]

            # 向量化处理N=0的特殊情况
            zero_mask = (N_array == 0) & ~np.isnan(N_array)
            if np.any(zero_mask):
                # 只对N=0的位置应用expanding max
                expanding_max = S.expanding().max().values
                result[zero_mask] = expanding_max[zero_mask]

            # 处理非0且非空的N值
            valid_mask = (N_array != 0) & ~np.isnan(N_array) & ~zero_mask
            if np.any(valid_mask):
                valid_indices = np.where(valid_mask)[0]

                # 预处理S为NumPy数组以加速访问
                S_values = S.values

                for i in valid_indices:
                    n_value = int(N_array[i])
                    # 当N为有效值,但当前的k线数不足N根,按照实际的根数计算
                    start_idx = max(0, i - n_value + 1)
                    # 直接使用NumPy的切片和max函数
                    window_values = S_values[start_idx : i + 1]
                    # 过滤NaN值并计算最大值
                    valid_window = window_values[~np.isnan(window_values)]
                    if len(valid_window) > 0:
                        result[i] = np.max(valid_window)

            return result

    @staticmethod
    def HV(S, N):
        """求X在N个周期内的最高值(不包括当前K线)
        支持N为单个数值或列表:
        - 当N为数值时:求X在N个周期内的最高值(不包括当前K线)
        - 当N为列表时:每个位置使用对应的N值求对应周期内的最高值(不包括当前K线)

        注:
        1.N不包含当前k线
        2.若N为0则从第一个有效值开始算起(不包括当前K线)
        3.当N为有效值,但当前的k线数不足N根,按照实际的根数计算
        4.N为空值时,返回空值
        5.N可以是列表
        """
        S = My._ensure_series(S)
        series_length = len(S)

        # 单个数值的情况
        if not isinstance(N, (list, np.ndarray)):
            if pd.isna(N):
                return np.full(series_length, np.nan)
            elif N == 0:
                # 从第一个有效值开始算起（不含当前），等价于前移一位再 expanding max
                return S.shift(1).expanding().max().values
            else:
                # 不含当前K线：对 shift(1) 后的序列做 rolling max，窗口为N
                return S.shift(1).rolling(window=int(N), min_periods=1).max().values
        else:
            # 如果N是列表,进行向量化优化的逐元素计算
            N_array = np.asarray(N)
            result = np.full(series_length, np.nan)

            # 预先处理N数组,确保长度匹配
            if len(N_array) < series_length:
                # 如果N数组长度不足,用最后一个值填充
                last_N = N_array[-1] if len(N_array) > 0 else np.nan
                extended_N = np.full(series_length, last_N)
                extended_N[: len(N_array)] = N_array
                N_array = extended_N
            elif len(N_array) > series_length:
                # 如果N数组过长,截断
                N_array = N_array[:series_length]

            # 向量化处理N=0的特殊情况(不包括当前K线)
            zero_mask = (N_array == 0) & ~np.isnan(N_array)
            if np.any(zero_mask):
                zero_indices = np.where(zero_mask)[0]
                for i in zero_indices:
                    if i > 0:  # 第一根K线无法计算(没有历史数据)
                        window_values = S.iloc[:i].values  # 不包括当前K线
                        valid_window = window_values[~np.isnan(window_values)]
                        if len(valid_window) > 0:
                            result[i] = np.max(valid_window)

            # 处理非0且非空的N值(不包括当前K线)
            valid_mask = (N_array != 0) & ~np.isnan(N_array) & ~zero_mask
            if np.any(valid_mask):
                valid_indices = np.where(valid_mask)[0]

                # 预处理S为NumPy数组以加速访问
                S_values = S.values

                for i in valid_indices:
                    n_value = int(N_array[i])
                    # 不包括当前K线,所以从i-n_value开始到i-1结束
                    start_idx = max(0, i - n_value)
                    end_idx = i  # 不包括当前K线
                    if start_idx < end_idx:
                        window_values = S_values[start_idx:end_idx]
                        # 过滤NaN值并计算最大值
                        valid_window = window_values[~np.isnan(window_values)]
                        if len(valid_window) > 0:
                            result[i] = np.max(valid_window)

            return result

    @staticmethod
    def LLV(S, N):
        """求X在N个周期内的最低值
        支持N为单个数值或列表:
        - 当N为数值时:求X在N个周期内的最低值
        - 当N为列表时:每个位置使用对应的N值求对应周期内的最低值

        注:
        1.N包含当前k线
        2.若N为0则从第一个有效值开始算起
        3.当N为有效值,但当前的k线数不足N根,按照实际的根数计算
        4.N为空值时,返回空值
        5.N可以是列表
        """
        S = My._ensure_series(S)
        len_S = len(S)

        # 处理空值情况
        if pd.isna(N) if not isinstance(N, (list, np.ndarray)) else False:
            return np.full(len_S, np.nan)

        # 单个数值N的情况
        if isinstance(N, (int, float)):
            N = int(N)

            # 若N为0则从第一个有效值开始算起
            if N == 0:
                # 使用pandas的cummin函数优化累计最小值计算
                # 先处理NaN值,将NaN替换为一个很大的值,计算后再恢复
                mask = S.isna()
                temp_S = S.fillna(np.inf)
                cum_min = temp_S.cummin()
                # 将原始NaN位置和累计计算中没有有效数据的位置设为NaN
                result = cum_min.where(~mask & (cum_min != np.inf), np.nan)
                return result.values
            else:
                # 处理单个数值N的情况,使用rolling窗口
                # 当N为有效值,但当前的k线数不足N根,pandas rolling会自动处理
                # min_periods=1确保即使窗口中有一个有效值也会计算
                return S.rolling(window=N, min_periods=1).min().values

        # N是列表或数组的情况
        N_array = np.array(N)
        result = np.full(len_S, np.nan)

        # 先找到有效N值的位置
        valid_n_mask = ~np.isnan(N_array)

        # 向量化处理有效N值
        if len(N_array) >= len_S:
            N_array = N_array[:len_S]  # 截断到与S相同长度
        else:
            # 如果N数组长度不足,用NaN填充剩余部分
            padded_N = np.full(len_S, np.nan)
            padded_N[: len(N_array)] = N_array
            N_array = padded_N

        # 转换为整数
        N_int = np.where(valid_n_mask[:len_S], N_array[:len_S].astype(int), 0)

        # 对于每个元素,使用向量化思维计算
        for i in range(len_S):
            if valid_n_mask[i % len(N_array)]:
                n_value = N_int[i]

                if n_value == 0:
                    # 从开始到当前位置的最小值
                    window_data = S.iloc[: i + 1]
                    if window_data.notna().any():
                        result[i] = window_data.min()
                else:
                    # 固定窗口大小的最小值
                    start_idx = max(0, i - n_value + 1)
                    window_data = S.iloc[start_idx : i + 1]
                    if window_data.notna().any():
                        result[i] = window_data.min()

        return result

    @staticmethod
    def LV(S, N):
        """求X在N个周期内的最低值(不包括当前K线)
        支持N为单个数值或列表:
        - 当N为数值时:求X在N个周期内的最低值(不包括当前K线)
        - 当N为列表时:每个位置使用对应的N值求对应周期内的最低值(不包括当前K线)

        注:
        1.N不包含当前k线
        2.若N为0则从第一个有效值开始算起(不包括当前K线)
        3.当N为有效值,但当前的k线数不足N根,按照实际的根数计算
        4.N为空值时,返回空值
        5.N可以是列表
        """
        S = My._ensure_series(S)
        series_length = len(S)

        # 单个数值的情况
        if not isinstance(N, (list, np.ndarray)):
            if pd.isna(N):
                return np.full(series_length, np.nan)
            elif N == 0:
                # 不含当前K线
                return S.shift(1).expanding().min().values
            else:
                return S.shift(1).rolling(window=int(N), min_periods=1).min().values
        else:
            # 如果N是列表,进行向量化优化的逐元素计算
            N_array = np.asarray(N)
            result = np.full(series_length, np.nan)

            # 预先处理N数组,确保长度匹配
            if len(N_array) < series_length:
                # 如果N数组长度不足,用最后一个值填充
                last_N = N_array[-1] if len(N_array) > 0 else np.nan
                extended_N = np.full(series_length, last_N)
                extended_N[: len(N_array)] = N_array
                N_array = extended_N
            elif len(N_array) > series_length:
                # 如果N数组过长,截断
                N_array = N_array[:series_length]

            # 向量化处理N=0的特殊情况(不包括当前K线)
            zero_mask = (N_array == 0) & ~np.isnan(N_array)
            if np.any(zero_mask):
                zero_indices = np.where(zero_mask)[0]
                for i in zero_indices:
                    if i > 0:  # 第一根K线无法计算(没有历史数据)
                        window_values = S.iloc[:i].values  # 不包括当前K线
                        valid_window = window_values[~np.isnan(window_values)]
                        if len(valid_window) > 0:
                            result[i] = np.min(valid_window)

            # 处理非0且非空的N值(不包括当前K线)
            valid_mask = (N_array != 0) & ~np.isnan(N_array) & ~zero_mask
            if np.any(valid_mask):
                valid_indices = np.where(valid_mask)[0]

                # 预处理S为NumPy数组以加速访问
                S_values = S.values

                for i in valid_indices:
                    n_value = int(N_array[i])
                    # 不包括当前K线,所以从i-n_value开始到i-1结束
                    start_idx = max(0, i - n_value)
                    end_idx = i  # 不包括当前K线
                    if start_idx < end_idx:
                        window_values = S_values[start_idx:end_idx]
                        # 过滤NaN值并计算最小值
                        valid_window = window_values[~np.isnan(window_values)]
                        if len(valid_window) > 0:
                            result[i] = np.min(valid_window)

            return result

    @staticmethod
    def HHVBARS(S, N):
        """求N周期内S最高值到当前周期数, 返回序列"""
        S = My._ensure_series(S)
        return S.rolling(N).apply(lambda x: np.argmax(x[::-1]) if len(x) > 0 else 0, raw=True).values

    @staticmethod
    def LLVBARS(S, N):
        """求N周期内S最低值到当前周期数, 返回序列"""
        S = My._ensure_series(S)
        return S.rolling(N).apply(lambda x: np.argmin(x[::-1]) if len(x) > 0 else 0, raw=True).values

    @staticmethod
    def MA(S, N):
        """求序列的N日简单移动平均值,返回序列"""
        S = My._ensure_series(S)
        N = int(round(N))
        return S.rolling(N).mean().values

    @staticmethod
    def EMA(S, N):
        """指数移动平均,为了精度 S>4*N EMA至少需要120周期 alpha=2/(span+1)"""
        S = My._ensure_series(S)
        return S.ewm(span=N, adjust=False).mean().values

    @staticmethod
    def SMA(S, N, M=1):
        """中国式的SMA,至少需要120周期才精确 (雪球180周期) alpha=1/(1+com)"""
        S = My._ensure_series(S)
        return S.ewm(alpha=M / N, adjust=False).mean().values

    @staticmethod
    def WMA(S, N):
        """通达信S序列的N日加权移动平均 Yn = (1*X1+2*X2+3*X3+...+n*Xn)/(1+2+3+...+Xn)"""
        S = My._ensure_series(S)
        return (
            S.rolling(N)
            .apply(lambda x: x[::-1].cumsum().sum() * 2 / N / (N + 1) if len(x) > 0 else np.nan, raw=True)
            .values
        )

    @staticmethod
    def DMA(S, alpha_param):
        """求S的动态移动平均,A作平滑因子,必须 0<A<1 (此为核心函数,非指标)"""
        S = My._ensure_series(S)
        if isinstance(alpha_param, (int, float)):
            return S.ewm(alpha=alpha_param, adjust=False).mean().values
        alpha_array = np.array(alpha_param)
        alpha_array[np.isnan(alpha_array)] = 1.0
        Y = np.zeros(len(S))
        Y[0] = S.iloc[0]
        for i in range(1, len(S)):
            Y[i] = alpha_array[i] * S.iloc[i] + (1 - alpha_array[i]) * Y[i - 1]
        return Y

    @staticmethod
    def AVEDEV(S, N):
        """平均绝对偏差 (序列与其平均值的绝对差的平均值)"""
        S = My._ensure_series(S)
        return S.rolling(N).apply(lambda x: (np.abs(x - x.mean())).mean() if len(x) > 0 else np.nan).values

    @staticmethod
    def SLOPE(S, N):
        """返S序列N周期回线性回归斜率"""
        S = My._ensure_series(S)
        return (
            S.rolling(N).apply(lambda x: np.polyfit(range(N), x, deg=1)[0] if len(x) == N else np.nan, raw=True).values
        )

    @staticmethod
    def FORCAST(S, N):
        """返回S序列N周期回线性回归后的预测值"""
        S = My._ensure_series(S)
        return (
            S.rolling(N)
            .apply(lambda x: np.polyval(np.polyfit(range(N), x, deg=1), N - 1) if len(x) == N else np.nan, raw=True)
            .values
        )

    @staticmethod
    def LAST(S, A, B):
        """从前A日到前B日一直满足S_BOOL条件, 要求A>B & A>0 & B>=0"""
        S = My._ensure_series(S)
        return np.array(
            S.rolling(A + 1).apply(lambda x: np.all(x[::-1][B:]) if len(x) >= A + 1 else False, raw=True), dtype=bool
        )

    # ------------------ 1级:应用层函数(通过0级核心函数实现)------------------
    @staticmethod
    def COUNT(S, N):
        """统计N周期中满足COND条件的周期数
        支持N为单个数值或序列:
        - 当N为数值时:统计N周期中满足条件的周期数
        - 当N为序列时:每个位置使用对应的N值统计对应周期中满足条件的周期数

        注:
        1.N包含当前k线
        2.若N为0则从第一个有效值算起
        3.当N为有效值,但当前的k线数不足N根,从第一根统计到当前周期
        4.N为空值时返回值为空值
        5.N可以为序列
        """
        S = My._ensure_series(S)
        # 转为浮点布尔序列（True→1.0, False→0.0, NaN→0.0）
        S_bool = S.astype(float).fillna(0)

        if isinstance(N, (list, np.ndarray)):
            N_array = np.array(N)
            result = np.full(len(S), np.nan)

            for i in range(len(S)):
                if i < len(N_array) and not pd.isna(N_array[i]):
                    n_value = int(N_array[i])
                    if n_value == 0:
                        result[i] = S_bool.iloc[: i + 1].sum()
                    else:
                        start_idx = max(0, i - n_value + 1)
                        result[i] = S_bool.iloc[start_idx : i + 1].sum()
                else:
                    result[i] = np.nan

            return result
        else:
            if pd.isna(N):
                return np.full(len(S), np.nan)
            elif N == 0:
                return S_bool.cumsum().values
            else:
                # 向量化 rolling sum，远快于双重循环
                return S_bool.rolling(int(N), min_periods=1).sum().values

    @staticmethod
    def EVERY(S, N):
        """EVERY(CLOSE>O, 5) 最近N天是否都是True"""
        return My.IF(My.SUM(S, N) == N, True, False)

    @staticmethod
    def EXIST(S, N):
        """EXIST(CLOSE>3010, N=5) n日内是否存在一天大于3000点"""
        return My.IF(My.SUM(S, N) > 0, True, False)

    @staticmethod
    def FILTER(S, N):
        """FILTER函数,S满足条件后,将其后N周期内的数据置为0, FILTER(C==H,5)"""
        S = My._ensure_array(S).copy()
        for i in range(len(S)):
            if i + 1 + N <= len(S):
                if S[i]:
                    S[i + 1 : i + 1 + N] = 0
        return S

    @staticmethod
    def BARSLAST(S):
        """上一次条件成立到当前的周期, BARSLAST(C/REF(C,1)>=1.1) 上一次涨停到今天的天数"""
        S = My._ensure_array(S)
        M = np.concatenate(([0], np.where(S, 1, 0)))
        for i in range(1, len(M)):
            M[i] = 0 if M[i] else M[i - 1] + 1
        return M[1:]

    @staticmethod
    def BARSLASTCOUNT(S):
        """统计连续满足S条件的周期数"""
        S = My._ensure_array(S)
        rt = np.zeros(len(S) + 1)
        for i in range(len(S)):
            rt[i + 1] = rt[i] + 1 if S[i] else 0
        return rt[1:]

    @staticmethod
    def BARSSINCEN(S, N):
        """N周期内第一次S条件成立到现在的周期数,N为常量"""
        S = My._ensure_series(S)
        return (
            S.rolling(N)
            .apply(lambda x: N - 1 - np.argmax(x) if np.any(x) else 0, raw=True)
            .fillna(0)
            .values.astype(int)
        )

    @staticmethod
    def CROSS(S1, S2):
        """判断向上金叉穿越 CROSS(MA(C,5),MA(C,10)) 判断向下死叉穿越 CROSS(MA(C,10),MA(C,5))

        CROSS(A,B) 表示A从下方向上穿过B,成立返回1(True),(False)

        注:
        1.满足穿越的条件必须上根k线满足A<=B,当根k线满足A>B才被认定为穿越
        2.支持单个值自动扩展为列表
        """
        S1 = My._ensure_array(S1)
        S2 = My._ensure_array(S2)

        # 如果S1是单个值,扩展为与S2相同长度的列表
        if len(S1) == 1:
            S1 = np.full(len(S2), S1[0])

        # 如果S2是单个值,扩展为与S1相同长度的列表
        if len(S2) == 1:
            S2 = np.full(len(S1), S2[0])

        # 确保两个序列长度相同
        min_len = min(len(S1), len(S2))
        S1 = S1[:min_len]
        S2 = S2[:min_len]

        # 上一根K线满足A<=B,当前K线满足A>B
        return np.concatenate(([False], (S1 <= S2)[:-1] & (S1 > S2)[1:]))

    @staticmethod
    def LONGCROSS(S1, S2, N):
        """两条线维持一定周期后交叉,S1在N周期内都小于S2,本周期从S1下方向上穿过S2时返回1,否则返回0"""
        return np.array(np.logical_and(My.LAST(S1 < S2, N, 1), (S1 > S2)), dtype=bool)

    @staticmethod
    def VALUEWHEN(S, X):
        """当S条件成立时,取X的当前值,否则取VALUEWHEN的上个成立时的X值"""
        S = My._ensure_array(S)
        X = My._ensure_array(X)
        return pd.Series(np.where(S, X, np.nan)).ffill().values

    @staticmethod
    def BETWEEN(S, A, B):
        """S处于A和B之间时为真 包括 A<S<B 或 A>S>B"""
        S = My._ensure_array(S)
        return ((A < S) & (S < B)) | ((A > S) & (S > B))

    @staticmethod
    def TOPRANGE(S):
        """TOPRANGE(HIGH)表示当前最高价是近多少周期内最高价的最大值"""
        S = My._ensure_array(S)
        rt = np.zeros(len(S))
        for i in range(1, len(S)):
            comparison = S[:i] < S[i]
            if np.any(comparison):
                rt[i] = np.argmin(np.flipud(comparison))
            else:
                rt[i] = i
        return rt.astype("int")

    @staticmethod
    def LOWRANGE(S):
        """LOWRANGE(LOW)表示当前最低价是近多少周期内最低价的最小值"""
        S = My._ensure_array(S)
        rt = np.zeros(len(S))
        for i in range(1, len(S)):
            comparison = S[:i] > S[i]
            if np.any(comparison):
                rt[i] = np.argmin(np.flipud(comparison))
            else:
                rt[i] = i
        return rt.astype("int")

    # ------------------ 2级:技术指标函数(全部通过0级,1级函数实现) ------------------
    @staticmethod
    def MACD(CLOSE, SHORT=12, LONG=26, M=9):
        """MACD指标,EMA的关系,S取120日,和雪球小数点2位相同"""
        DIF = My.EMA(CLOSE, SHORT) - My.EMA(CLOSE, LONG)
        DEA = My.EMA(DIF, M)
        MACD = (DIF - DEA) * 2
        return DIF, DEA, MACD

    @staticmethod
    def KDJ(CLOSE, HIGH, LOW, N=9, M1=3, M2=3):
        """KDJ指标"""
        RSV = (CLOSE - My.LLV(LOW, N)) / (My.HHV(HIGH, N) - My.LLV(LOW, N)) * 100
        K = My.EMA(RSV, (M1 * 2 - 1))
        D = My.EMA(K, (M2 * 2 - 1))
        J = K * 3 - D * 2
        return K, D, J

    @staticmethod
    def RSI(CLOSE, N=14):
        """RSI指标,使用指数移动平均(EMA)计算,和通达信小数点2位相同"""
        # 计算价格变动
        DIF = CLOSE - My.REF(CLOSE, 1)

        # 分离上涨和下跌
        UP = My.MAX(DIF, 0)  # 上涨幅度(负数变为0)
        DOWN = My.MAX(-DIF, 0)  # 下跌幅度(正数变为0)

        # 计算EMA(平滑指数alpha=1/N)
        alpha = 1 / N
        EMA_UP = My.DMA(UP, alpha)  # 使用DMA函数实现EMA
        EMA_DOWN = My.DMA(DOWN, alpha)  # 使用DMA函数实现EMA

        # 计算相对强度RS
        RS = EMA_UP / EMA_DOWN

        # 计算RSI
        RSI = 100 - (100 / (1 + RS))

        # 处理特殊情况:分母为0时设为50
        RSI = My.IF(EMA_DOWN == 0, 50, RSI)

        return RSI

    @staticmethod
    def SAR(CLOSE, HIGH, LOW, N=10, S=2, M=20):
        """
        求抛物转向。 例如SAR(10,2,20)表示计算10日抛物转向,步长为2%,步长极限为20%

        :param CLOSE: close序列
        :param HIGH: high序列
        :param LOW: low序列
        :param N: 计算周期
        :param S: 步长
        :param M: 步长极限
        :return: 抛物转向和颜色
        """
        CLOSE = My._ensure_array(CLOSE)
        HIGH = My._ensure_array(HIGH)
        LOW = My._ensure_array(LOW)
        f_step = S / 100
        f_max = M / 100
        length = len(HIGH)

        if length <= N:
            return [None] * length

        high = HIGH[0]
        low = LOW[0]
        # 记录第一根和第N根的收盘价
        first_close = CLOSE[0] if CLOSE is not None and len(CLOSE) > 0 else (HIGH[0] + LOW[0]) / 2
        nth_close = CLOSE[N - 1] if CLOSE is not None and len(CLOSE) > N - 1 else (HIGH[N - 1] + LOW[N - 1]) / 2

        for i in range(N):
            if HIGH[i] > high:
                high = HIGH[i]
            if LOW[i] < low:
                low = LOW[i]

        SAR_LONG = 0  # 上涨趋势
        SAR_SHORT = 1  # 下跌趋势

        # 根据第N根收盘价与第一根收盘价的比较判断初始趋势
        if nth_close > first_close:
            position = SAR_LONG  # 上涨趋势
            sip = high  # 上涨趋势跟踪最高价
            # 初始SAR值为前N根K线的最低价
            initial_sar = low  # 正值，表示上涨
            initial_color = "red"
        else:
            position = SAR_SHORT  # 下跌趋势（默认）
            sip = low  # 下跌趋势跟踪最低价
            # 初始SAR值为前N根K线的最高价的负值
            initial_sar = -high  # 负值，表示下跌
            initial_color = "green"
        sar_x = [None] * length
        color = ["未知"] * length
        af = f_step
        next_sar = initial_sar

        # 第一个 SAR 值设置在第 N 个位置（索引 N）
        if N < length:
            sar_x[N] = next_sar
            color[N] = initial_color

        for i in range(N + 1, length):
            ysip = sip
            item_high = HIGH[i]
            item_low = LOW[i]
            yitem_high = HIGH[i - 1]
            yitem_low = LOW[i - 1]

            if position == SAR_LONG:
                ep = HIGH[i - 1]
                # 先判断价格是否突破前一个SAR值
                if item_low < sar_x[i - 1]:
                    # 价格跌破前一个SAR值，直接转向
                    position = SAR_SHORT
                    sip = item_low
                    af = f_step
                    # 下跌行情的第一个值的绝对值为当前最高价与前一段行情最高价的较大值
                    next_sar = max(ysip, item_high)
                    # 下跌为负
                    next_sar = -next_sar
                else:
                    # 价格未突破，计算当前SAR值
                    temp_sar = min(item_low, yitem_low)
                    temp_sar = min(temp_sar, sar_x[i - 1] + af * (ep - sar_x[i - 1]))
                    temp_sar = abs(temp_sar)
                    # 判断计算出的SAR值是否大于当前最低值
                    if temp_sar >= item_low:
                        # 计算出的SAR值大于当前最低值，转向
                        position = SAR_SHORT
                        sip = item_low
                        af = f_step
                        # 下跌行情的第一个值的绝对值为当前最高价与前一段行情最高价的较大值
                        next_sar = max(ysip, item_high)
                        # 下跌为负
                        next_sar = -next_sar
                    else:
                        # 保持上涨
                        position = SAR_LONG
                        if item_high > ysip:
                            sip = item_high
                        af = min(af + f_step, f_max)
                        # 上涨为正
                        next_sar = abs(temp_sar)

            elif position == SAR_SHORT:
                ep = LOW[i - 1]
                # 先判断价格是否突破前一个SAR值的绝对值
                if item_high > abs(sar_x[i - 1]):
                    # 价格突破前一个SAR值的绝对值，直接转向
                    position = SAR_LONG
                    sip = item_high
                    af = f_step
                    # 上涨行情的第一个值的绝对值为当前最低价与前一段行情最低价的较小值
                    next_sar = min(abs(ysip), item_low)
                    # 上涨为正
                    next_sar = abs(next_sar)
                else:
                    # 价格未突破，计算当前SAR值
                    temp_sar = max(item_high, yitem_high)
                    temp_sar = max(temp_sar, abs(sar_x[i - 1]) + af * (ep - abs(sar_x[i - 1])))
                    temp_sar = -temp_sar

                    # 判断计算出的SAR值的绝对值是否小于当前最高值
                    if abs(temp_sar) <= item_high:
                        # 计算出的SAR值的绝对值小于当前最高值，转向
                        position = SAR_LONG
                        sip = item_high
                        af = f_step
                        # 上涨行情的第一个值的绝对值为当前最低价与前一段行情最低价的较小值
                        next_sar = min(abs(ysip), item_low)
                        # 上涨为正
                        next_sar = abs(next_sar)
                    else:
                        # 保持下跌
                        position = SAR_SHORT
                        if item_low < ysip:
                            sip = item_low
                        af = min(af + f_step, f_max)
                        # 下跌为负
                        next_sar = -abs(temp_sar)

            sar_x[i] = next_sar
            color[i] = "green" if sar_x[i] < 0 else "red"

        return sar_x, color

    @staticmethod
    def WR(CLOSE, HIGH, LOW, N=10, N1=6):
        """W&R 威廉指标"""
        WR = (My.HHV(HIGH, N) - CLOSE) / (My.HHV(HIGH, N) - My.LLV(LOW, N)) * 100
        WR1 = (My.HHV(HIGH, N1) - CLOSE) / (My.HHV(HIGH, N1) - My.LLV(LOW, N1)) * 100
        return WR, WR1

    @staticmethod
    def BIAS(CLOSE, L1=6, L2=12, L3=24):
        """BIAS乖离率"""
        BIAS1 = (CLOSE - My.MA(CLOSE, L1)) / My.MA(CLOSE, L1) * 100
        BIAS2 = (CLOSE - My.MA(CLOSE, L2)) / My.MA(CLOSE, L2) * 100
        BIAS3 = (CLOSE - My.MA(CLOSE, L3)) / My.MA(CLOSE, L3) * 100
        return BIAS1, BIAS2, BIAS3

    @staticmethod
    def BOLL(CLOSE, N=20, P=2):
        """BOLL指标,布林带"""
        MID = My.MA(CLOSE, N)
        UPPER = MID + My.STD(CLOSE, N, ddof=1) * P
        LOWER = MID - My.STD(CLOSE, N, ddof=1) * P
        return UPPER, MID, LOWER

    @staticmethod
    def PSY(CLOSE, N=12, M=6):
        """PSY心理线指标"""
        PSY = My.COUNT(CLOSE > My.REF(CLOSE, 1), N) / N * 100
        PSYMA = My.MA(PSY, M)
        return PSY, PSYMA

    @staticmethod
    def CCI(CLOSE, HIGH, LOW, N=14):
        """CCI顺势指标"""
        CLOSE = My._ensure_array(CLOSE)
        HIGH = My._ensure_array(HIGH)
        LOW = My._ensure_array(LOW)
        TP = (HIGH + LOW + CLOSE) / 3
        return (TP - My.MA(TP, N)) / (0.015 * My.AVEDEV(TP, N))

    @staticmethod
    def ATR(CLOSE, HIGH, LOW, N=20):
        """真实波动N日平均值"""
        HIGH = My._ensure_array(HIGH)
        LOW = My._ensure_array(LOW)
        TR = My.MAX(My.MAX((HIGH - LOW), My.ABS(My.REF(CLOSE, 1) - HIGH)), My.ABS(My.REF(CLOSE, 1) - LOW))
        return My.MA(TR, N)

    @staticmethod
    def BBI(CLOSE, M1=3, M2=6, M3=12, M4=20):
        """BBI多空指标"""
        return (My.MA(CLOSE, M1) + My.MA(CLOSE, M2) + My.MA(CLOSE, M3) + My.MA(CLOSE, M4)) / 4

    @staticmethod
    def DMI(CLOSE, HIGH, LOW, M1=14, M2=6):
        """动向指标:结果和同花顺,通达信完全一致"""
        HIGH = My._ensure_array(HIGH)
        LOW = My._ensure_array(LOW)
        TR = My.SUM(My.MAX(My.MAX(HIGH - LOW, My.ABS(HIGH - My.REF(CLOSE, 1))), My.ABS(LOW - My.REF(CLOSE, 1))), M1)
        HD = HIGH - My.REF(HIGH, 1)
        LD = My.REF(LOW, 1) - LOW
        DMP = My.SUM(My.IF((HD > 0) & (HD > LD), HD, 0), M1)
        DMM = My.SUM(My.IF((LD > 0) & (LD > HD), LD, 0), M1)
        PDI = DMP * 100 / TR
        MDI = DMM * 100 / TR
        ADX = My.MA(My.ABS(MDI - PDI) / (PDI + MDI) * 100, M2)
        ADXR = (ADX + My.REF(ADX, M2)) / 2
        return PDI, MDI, ADX, ADXR

    @staticmethod
    def TAQ(HIGH, LOW, N):
        """唐安奇通道(海龟)交易指标,大道至简,能穿越牛熊"""
        UP = My.HHV(HIGH, N)
        DOWN = My.LLV(LOW, N)
        MID = (UP + DOWN) / 2
        return UP, MID, DOWN

    @staticmethod
    def KTN(CLOSE, HIGH, LOW, N=20, M=10):
        """肯特纳交易通道, N选20日,ATR选10日"""
        HIGH = My._ensure_array(HIGH)
        LOW = My._ensure_array(LOW)
        CLOSE = My._ensure_array(CLOSE)
        MID = My.EMA((HIGH + LOW + CLOSE) / 3, N)
        ATRN = My.ATR(CLOSE, HIGH, LOW, M)
        UPPER = MID + 2 * ATRN
        LOWER = MID - 2 * ATRN
        return UPPER, MID, LOWER

    @staticmethod
    def TRIX(CLOSE, M1=12, M2=20):
        """三重指数平滑平均线"""
        TR = My.EMA(My.EMA(My.EMA(CLOSE, M1), M1), M1)
        TRIX = (TR - My.REF(TR, 1)) / My.REF(TR, 1) * 100
        TRMA = My.MA(TRIX, M2)
        return TRIX, TRMA

    @staticmethod
    def VR(CLOSE, VOL, M1=26):
        """VR容量比率"""
        LC = My.REF(CLOSE, 1)
        return My.SUM(My.IF(CLOSE > LC, VOL, 0), M1) / My.SUM(My.IF(CLOSE <= LC, VOL, 0), M1) * 100

    @staticmethod
    def CR(CLOSE, HIGH, LOW, N=20):
        """CR价格动量指标"""
        HIGH = My._ensure_array(HIGH)
        LOW = My._ensure_array(LOW)
        CLOSE = My._ensure_array(CLOSE)
        MID = My.REF(HIGH + LOW + CLOSE, 1) / 3
        return My.SUM(My.MAX(0, HIGH - MID), N) / My.SUM(My.MAX(0, MID - LOW), N) * 100

    @staticmethod
    def EMV(HIGH, LOW, VOL, N=14, M=9):
        """简易波动指标"""
        HIGH = My._ensure_array(HIGH)
        LOW = My._ensure_array(LOW)
        VOL = My._ensure_array(VOL)
        VOLUME = My.MA(VOL, N) / VOL
        MID = 100 * (HIGH + LOW - My.REF(HIGH + LOW, 1)) / (HIGH + LOW)
        EMV = My.MA(MID * VOLUME * (HIGH - LOW) / My.MA(HIGH - LOW, N), N)
        MAEMV = My.MA(EMV, M)
        return EMV, MAEMV

    @staticmethod
    def DPO(CLOSE, M1=20, M2=10, M3=6):
        """区间震荡线"""
        CLOSE = My._ensure_array(CLOSE)
        DPO = CLOSE - My.REF(My.MA(CLOSE, M1), M2)
        MADPO = My.MA(DPO, M3)
        return DPO, MADPO

    @staticmethod
    def BRAR(OPEN, CLOSE, HIGH, LOW, M1=26):
        """BRAR-ARBR 情绪指标"""
        HIGH = My._ensure_array(HIGH)
        LOW = My._ensure_array(LOW)
        OPEN = My._ensure_array(OPEN)
        AR = My.SUM(HIGH - OPEN, M1) / My.SUM(OPEN - LOW, M1) * 100
        BR = My.SUM(My.MAX(0, HIGH - My.REF(CLOSE, 1)), M1) / My.SUM(My.MAX(0, My.REF(CLOSE, 1) - LOW), M1) * 100
        return AR, BR

    @staticmethod
    def DFMA(CLOSE, N1=10, N2=50, M=10):
        """平行线差指标"""
        DIF = My.MA(CLOSE, N1) - My.MA(CLOSE, N2)
        DIFMA = My.MA(DIF, M)  # 通达信指标叫DMA 同花顺叫新DMA
        return DIF, DIFMA

    @staticmethod
    def MTM(CLOSE, N=12, M=6):
        """动量指标"""
        CLOSE = My._ensure_array(CLOSE)
        MTM = CLOSE - My.REF(CLOSE, N)
        MTMMA = My.MA(MTM, M)
        return MTM, MTMMA

    @staticmethod
    def MASS(HIGH, LOW, N1=9, N2=25, M=6):
        """梅斯线"""
        HIGH = My._ensure_array(HIGH)
        LOW = My._ensure_array(LOW)
        MASS = My.SUM(My.MA(HIGH - LOW, N1) / My.MA(My.MA(HIGH - LOW, N1), N1), N2)
        MA_MASS = My.MA(MASS, M)
        return MASS, MA_MASS

    @staticmethod
    def ROC(CLOSE, N=12, M=6):
        """变动率指标"""
        CLOSE = My._ensure_array(CLOSE)
        ROC = 100 * (CLOSE - My.REF(CLOSE, N)) / My.REF(CLOSE, N)
        MAROC = My.MA(ROC, M)
        return ROC, MAROC

    @staticmethod
    def EXPMA(CLOSE, N1=12, N2=50):
        """EMA指数平均数指标"""
        return My.EMA(CLOSE, N1), My.EMA(CLOSE, N2)

    @staticmethod
    def OBV(CLOSE, VOL):
        """能量潮指标"""
        CLOSE = My._ensure_array(CLOSE)
        VOL = My._ensure_array(VOL)
        return My.SUM(My.IF(CLOSE > My.REF(CLOSE, 1), VOL, My.IF(CLOSE < My.REF(CLOSE, 1), -VOL, 0)), 0) / 10000

    @staticmethod
    def MFI(CLOSE, HIGH, LOW, VOL, N=14):
        """MFI指标是成交量的RSI指标"""
        HIGH = My._ensure_array(HIGH)
        LOW = My._ensure_array(LOW)
        CLOSE = My._ensure_array(CLOSE)
        VOL = My._ensure_array(VOL)
        TYP = (HIGH + LOW + CLOSE) / 3
        V1 = My.SUM(My.IF(TYP > My.REF(TYP, 1), TYP * VOL, 0), N) / My.SUM(My.IF(TYP < My.REF(TYP, 1), TYP * VOL, 0), N)
        return 100 - (100 / (1 + V1))

    @staticmethod
    def ASI(OPEN, CLOSE, HIGH, LOW, M1=26, M2=10):
        """振动升降指标"""
        HIGH = My._ensure_array(HIGH)
        LOW = My._ensure_array(LOW)
        OPEN = My._ensure_array(OPEN)
        CLOSE = My._ensure_array(CLOSE)
        LC = My.REF(CLOSE, 1)
        AA = My.ABS(HIGH - LC)
        BB = My.ABS(LOW - LC)
        CC = My.ABS(HIGH - My.REF(LOW, 1))
        DD = My.ABS(LC - My.REF(OPEN, 1))
        R = My.IF(
            (AA > BB) & (AA > CC), AA + BB / 2 + DD / 4, My.IF((BB > CC) & (BB > AA), BB + AA / 2 + DD / 4, CC + DD / 4)
        )
        X = CLOSE - LC + (CLOSE - OPEN) / 2 + LC - My.REF(OPEN, 1)
        SI = 16 * X / R * My.MAX(AA, BB)
        ASI = My.SUM(SI, M1)
        ASIT = My.MA(ASI, M2)
        return ASI, ASIT

    @staticmethod
    def XSII(CLOSE, HIGH, LOW, N=102, M=7):
        """薛斯通道II"""
        HIGH = My._ensure_array(HIGH)
        LOW = My._ensure_array(LOW)
        CLOSE = My._ensure_array(CLOSE)
        AA = My.MA((2 * CLOSE + HIGH + LOW) / 4, 5)
        TD1 = AA * N / 100
        TD2 = AA * (200 - N) / 100
        CC = My.ABS((2 * CLOSE + HIGH + LOW) / 4 - My.MA(CLOSE, 20)) / My.MA(CLOSE, 20)
        DD = My.DMA(CLOSE, CC)
        TD3 = (1 + M / 100) * DD
        TD4 = (1 - M / 100) * DD
        return TD1, TD2, TD3, TD4

    @staticmethod
    def GOLD_FINGER(close, high, low, open):
        """
        计算金手指主副图指标,返回颜色列表
        """
        """
        主图:
        C1:=REF(C,1);
        RC:=CLOSE/REF(CLOSE,50);
        ARC:=SMA(REF(RC,1),50,1);
        ARC1:=REF(ARC,20);
        主趋势线:=EMA(EMA(C,15),15),COLORRED,LINETHICK3;
        B:=主趋势线>REF(主趋势线,1);
        IF(B,主趋势线, DRAWNULL),COLORRED,LINETHICK3;
        IF(B-1,主趋势线, DRAWNULL),COLORGREEN,LINETHICK3;
        AA:=EMA(C,5) > EMA(C,20);
        BB:=EMA(C,5) < EMA(C,20);
        CC:= EMA(C,5) > EMA(C,10);
        CC1:=EMA(C,5) < EMA(C,10);
        DD:=CLOSE<OPEN;
        红色K线:=AA;
        黄的能量柱:=EMA(C,15)>REF(EMA(C,15),1);
        蓝的能量柱:=EMA(C,15)<REF(EMA(C,15),1);
        上穿:=CROSS(C,EMA(EMA(C,10),10));
        下穿:=CROSS(EMA(EMA(C,10),10),C);
        DRAWTEXT(CROSS(EMA(C,5),EMA(C,15))&&黄的能量柱,L,'开多'),COLORWHITE;
        DRAWTEXT(CROSS(EMA(C,15),EMA(C,5))&&蓝的能量柱,H,'开空'),COLORYELLOW;
        STICKLINE(AA,H,MAX(C,O),0,0),COLORRED;
        STICKLINE(AA,L,MIN(C,O),0,0),COLORRED;
        STICKLINE(AA,O,C,3,1),COLORRED;
        STICKLINE(AA AND DD,O,C,3,0),COLORRED;
        STICKLINE(BB,H,MAX(C,O),0,0),COLORGREEN;
        STICKLINE(BB,L,MIN(C,O),0,0),COLORGREEN;
        STICKLINE(BB,O,C,3,1),COLORGREEN;
        STICKLINE(BB AND DD,O,C,3,0),COLORGREEN;
        STICKLINE(BB AND CC,H,MAX(C,O),0,1),COLORWHITE;
        STICKLINE(BB AND CC,L,MIN(C,O),0,1),COLORWHITE;
        STICKLINE(BB AND CC,O,C,3,1),COLORWHITE;
        STICKLINE(BB AND CC AND DD,O,C,3,0),COLORWHITE;
        STICKLINE(AA AND CC1,H,MAX(C,O),0,0),COLORWHITE;
        STICKLINE(AA AND CC1,L,MIN(C,O),0,0),COLORWHITE;
        STICKLINE(AA AND CC1,O,C,3,1),COLORWHITE;
        STICKLINE(AA AND CC1 AND DD,O,C,3,0),COLORWHITE;
        STICKLINE(EMA(C,15)>REF(EMA(C,15),1),EMA(C,15),EMA(C,15)-(H-L)*0.2,3,0),COLORYELLOW;
        STICKLINE(EMA(C,15)<REF(EMA(C,15),1),EMA(C,15),EMA(C,15)+(H-L)*0.2,3,0),COLORBLUE;

        副图:
        VAR1:=LLV(LOW,34);
        VAR2:=HHV(HIGH,30);
        VAR3:=REF(CLOSE,1);
        VAR4:=EMA((CLOSE-VAR1)/(VAR2-VAR1),3)*100;
        主力:IF(SMA(MAX(CLOSE-VAR3,0),8,1)/SMA(ABS(CLOSE-VAR3),8,1)*100>80,80,SMA(MAX(CLOSE-VAR3,0),8,1)/SMA(ABS(CLOSE-VAR3),8,1)*100),COLORRED;
        CC:=主力,COLORWHITE;
        散户:=VAR4;
        VAR5:=(VAR4-LLV(VAR4,21))/(HHV(VAR4,21)-LLV(VAR4,21))*100;
        Q1:=IF(CROSS(VAR5,90) AND 散户<40,18,10);
        Q2:=IF(CROSS(主力,12) AND REF(散户,5)<20 AND REF(散户,3)<20,18,10);
        P1:=IF(CROSS(84,主力),82,90),COLOR99FF33;
        P2:=IF(CROSS(84,散户),82,90),COLORCYAN;

        VY:=SMA((CLOSE-LLV(LOW,18))/(HHV(HIGH,18)-LLV(LOW,18))*100,6,1);
        L2:SMA(0.618*REF(VY,1)+0.328*VY,4,1);
        L3:MA(L2,5);

        STICKLINE(L2>L3,L3+2,L3-2,2,0),COLORRED;
        STICKLINE(L2<=L3,L3+2,L3-2,2,0),COLORGREEN;
        危机线:90,COLORRED,LINETHICK3;
        中间线:50,COLORYELLOW,LINETHICK3;
        安全线:10,COLORGREEN,LINETHICK3;
        """
        CLOSE = My._ensure_array(close)
        HIGH = My._ensure_array(high)
        LOW = My._ensure_array(low)
        OPEN = My._ensure_array(open)
        # 主图
        MAIN_TREND = My.EMA(My.EMA(CLOSE, 15), 15)
        B = MAIN_TREND > My.REF(MAIN_TREND, 1)
        AA = My.EMA(CLOSE, 5) > My.EMA(CLOSE, 20)
        BB = My.EMA(CLOSE, 5) < My.EMA(CLOSE, 20)
        CC = My.EMA(CLOSE, 5) > My.EMA(CLOSE, 10)
        CC1 = My.EMA(CLOSE, 5) < My.EMA(CLOSE, 10)
        DD = CLOSE < OPEN
        YELLOW_ENERGY_BAR = My.EMA(CLOSE, 15) > My.REF(My.EMA(CLOSE, 15), 1)
        BLUE_ENERGY_BAR = My.EMA(CLOSE, 15) < My.REF(My.EMA(CLOSE, 15), 1)
        # 副图
        VY = My.SMA((CLOSE - My.LLV(LOW, 18)) / (My.HHV(HIGH, 18) - My.LLV(LOW, 18)) * 100, 6, 1)
        L2 = My.SMA(0.618 * My.REF(VY, 1) + 0.328 * VY, 4, 1)
        L3 = My.MA(L2, 5)
        SUB_RED = L2 > L3
        SUB_GREEN = L2 <= L3
        # 红色: B 绿色: B-1
        MAIN_TREND_COLOR = []
        # 红色: AA|AA and DD 绿色: BB|BB and DD 白色: BB and CC|BB and CC and DD|AA and CC1|AA and CC1 and DD
        KLINE_COLOR = []
        # 黄色: EMA(C,15)>REF(EMA(C,15),1) 蓝色: EMA(C,15)<REF(EMA(C,15),1)
        ENERGY_BAR_COLOR = []
        # 副图: 红色: SUB_RED 绿色: SUB_GREEN
        SUB_COLOR = []
        for i in range(len(CLOSE)):
            MAIN_TREND_COLOR.append("red" if B[i] else "green")
            if YELLOW_ENERGY_BAR[i]:
                ENERGY_BAR_COLOR.append("yellow")
            elif BLUE_ENERGY_BAR[i]:
                ENERGY_BAR_COLOR.append("blue")
            else:
                ENERGY_BAR_COLOR.append("none")
            SUB_COLOR.append("red" if SUB_RED[i] else ("green" if SUB_GREEN[i] else "none"))
            if (BB[i] and CC[i]) or (BB[i] and CC[i] and DD[i]) or (AA[i] and CC1[i]) or (AA[i] and CC1[i] and DD[i]):
                KLINE_COLOR.append("white")
            elif BB[i] or (BB[i] and DD[i]):
                KLINE_COLOR.append("green")
            elif AA[i] or (AA[i] and DD[i]):
                KLINE_COLOR.append("red")
            else:
                KLINE_COLOR.append("none")

        return MAIN_TREND_COLOR, KLINE_COLOR, ENERGY_BAR_COLOR, SUB_COLOR
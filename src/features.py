import numpy as np
import pandas as pd


def build_features(
    df: pd.DataFrame,
    vol_window: int = 20,
    atr_window: int = 14,
    horizon: int = 3,
    min_move_pct: float = 1.5,
) -> pd.DataFrame:
    data = df.copy()
    eps = 1e-9

    full_range = (data["high"] - data["low"]).clip(lower=eps)
    body = (data["close"] - data["open"]).abs()
    upper_wick = data["high"] - np.maximum(data["open"], data["close"])
    lower_wick = np.minimum(data["open"], data["close"]) - data["low"]

    # 1–3. Геометрия свечи
    data["body_ratio"] = body / full_range
    data["upper_wick_ratio"] = upper_wick / full_range
    data["lower_wick_ratio"] = lower_wick / full_range

    # 4. Всплеск объёма
    vol_ma = data["volume"].rolling(vol_window).mean().clip(lower=eps)
    data["volume_spike"] = data["volume"] / vol_ma

    # 5. Всплеск волатильности относительно среднего диапазона
    range_ma = full_range.rolling(atr_window).mean().clip(lower=eps)
    data["range_ratio"] = full_range / range_ma

    # 6. Лог-доходность текущей свечи
    data["return_1"] = np.log(data["close"] / data["close"].shift(1).clip(lower=eps))

    # Таргет: максимальный рост/движение в следующих `horizon` свечах
    future_max_high = (
        data["high"].shift(-1).rolling(horizon, min_periods=horizon).max()
    )
    future_move_pct = (future_max_high - data["close"]) / data["close"].clip(lower=eps) * 100
    data["target"] = (future_move_pct >= min_move_pct).astype(int)

    # Убираем строки с NaN (из-за rolling и shift)
    data = data.dropna().reset_index(drop=True)
    return data
from pandas import DataFrame

import talib.abstract as ta
from freqtrade.strategy import IStrategy


class SarStrategy(IStrategy):
    """
    Simple Parabolic SAR strategy for futures.
    - Long when price crosses above SAR
    - Short when price crosses below SAR
    - Exit on opposite crossover
    """

    INTERFACE_VERSION = 3
    can_short = True

    timeframe = "5m"
    process_only_new_candles = True
    startup_candle_count: int = 50

    minimal_roi = {
        "0": 0.01,
    }
    stoploss = -0.08
    trailing_stop = False

    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }
    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["sar"] = ta.SAR(dataframe, acceleration=0.02, maximum=0.2)
        dataframe["ema_200"] = ta.EMA(dataframe, timeperiod=200)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        long_signal = (
            (dataframe["close"] > dataframe["sar"])
            & (dataframe["close"].shift(1) <= dataframe["sar"].shift(1))
            & (dataframe["close"] > dataframe["ema_200"])
            & (dataframe["volume"] > 0)
        )

        short_signal = (
            (dataframe["close"] < dataframe["sar"])
            & (dataframe["close"].shift(1) >= dataframe["sar"].shift(1))
            & (dataframe["close"] < dataframe["ema_200"])
            & (dataframe["volume"] > 0)
        )

        dataframe.loc[long_signal, "enter_long"] = 1
        dataframe.loc[short_signal, "enter_short"] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        exit_long_signal = (
            (dataframe["close"] < dataframe["sar"])
            & (dataframe["close"].shift(1) >= dataframe["sar"].shift(1))
            & (dataframe["volume"] > 0)
        )
        exit_short_signal = (
            (dataframe["close"] > dataframe["sar"])
            & (dataframe["close"].shift(1) <= dataframe["sar"].shift(1))
            & (dataframe["volume"] > 0)
        )

        dataframe.loc[exit_long_signal, "exit_long"] = 1
        dataframe.loc[exit_short_signal, "exit_short"] = 1
        return dataframe

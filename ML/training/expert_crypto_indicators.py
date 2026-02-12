"""
ProTrendEA - Indicateurs Crypto de Niveau Expert
Techniques utilisees par les meilleurs traders professionnels de crypto-monnaies
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List


class ExpertCryptoIndicators:
    """
    Collection d'indicateurs avances utilises par les traders crypto professionnels.
    Inclut: Ichimoku, VWAP, Order Flow, Market Structure, Patterns, etc.
    """

    # =========================================================================
    # INDICATEURS DE TENDANCE AVANCES
    # =========================================================================

    @staticmethod
    def ichimoku_cloud(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                       tenkan_period: int = 9, kijun_period: int = 26,
                       senkou_b_period: int = 52) -> Dict[str, np.ndarray]:
        """
        Ichimoku Kinko Hyo - Systeme de trading japonais complet
        Utilise par les traders institutionnels pour identifier tendances et supports/resistances
        """
        n = len(close)

        # Tenkan-sen (Conversion Line) - signal rapide
        tenkan_sen = np.zeros(n)
        for i in range(tenkan_period - 1, n):
            tenkan_sen[i] = (np.max(high[i-tenkan_period+1:i+1]) +
                           np.min(low[i-tenkan_period+1:i+1])) / 2

        # Kijun-sen (Base Line) - signal lent
        kijun_sen = np.zeros(n)
        for i in range(kijun_period - 1, n):
            kijun_sen[i] = (np.max(high[i-kijun_period+1:i+1]) +
                          np.min(low[i-kijun_period+1:i+1])) / 2

        # Senkou Span A (Leading Span A)
        senkou_span_a = (tenkan_sen + kijun_sen) / 2

        # Senkou Span B (Leading Span B)
        senkou_span_b = np.zeros(n)
        for i in range(senkou_b_period - 1, n):
            senkou_span_b[i] = (np.max(high[i-senkou_b_period+1:i+1]) +
                               np.min(low[i-senkou_b_period+1:i+1])) / 2

        # Chikou Span (Lagging Span) - close projete en arriere
        chikou_span = close.copy()

        # Signaux derives
        # Cloud thickness (epaisseur du nuage = force de la tendance)
        cloud_thickness = senkou_span_a - senkou_span_b

        # Prix au-dessus/en-dessous du nuage
        cloud_top = np.maximum(senkou_span_a, senkou_span_b)
        cloud_bottom = np.minimum(senkou_span_a, senkou_span_b)
        price_vs_cloud = np.where(close > cloud_top, 1,
                                 np.where(close < cloud_bottom, -1, 0))

        # TK Cross (Tenkan croise Kijun)
        tk_cross = np.where(tenkan_sen > kijun_sen, 1, -1)

        return {
            'ichimoku_tenkan': tenkan_sen,
            'ichimoku_kijun': kijun_sen,
            'ichimoku_senkou_a': senkou_span_a,
            'ichimoku_senkou_b': senkou_span_b,
            'ichimoku_cloud_thickness': cloud_thickness,
            'ichimoku_price_vs_cloud': price_vs_cloud.astype(float),
            'ichimoku_tk_cross': tk_cross.astype(float)
        }

    @staticmethod
    def supertrend(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                   period: int = 10, multiplier: float = 3.0) -> Dict[str, np.ndarray]:
        """
        SuperTrend - Indicateur de tendance populaire en crypto
        Combine ATR avec prix median pour signaux clairs
        """
        n = len(close)

        # ATR
        tr = np.zeros(n)
        tr[0] = high[0] - low[0]
        for i in range(1, n):
            tr[i] = max(high[i] - low[i],
                       abs(high[i] - close[i-1]),
                       abs(low[i] - close[i-1]))

        atr = np.zeros(n)
        atr[period-1] = np.mean(tr[:period])
        for i in range(period, n):
            atr[i] = (atr[i-1] * (period - 1) + tr[i]) / period

        # Basic bands
        hl2 = (high + low) / 2
        upper_band = hl2 + multiplier * atr
        lower_band = hl2 - multiplier * atr

        # SuperTrend calculation
        supertrend = np.zeros(n)
        direction = np.zeros(n)

        supertrend[0] = upper_band[0]
        direction[0] = 1

        for i in range(1, n):
            if close[i] > supertrend[i-1]:
                supertrend[i] = max(lower_band[i], supertrend[i-1]) if direction[i-1] == 1 else lower_band[i]
                direction[i] = 1
            else:
                supertrend[i] = min(upper_band[i], supertrend[i-1]) if direction[i-1] == -1 else upper_band[i]
                direction[i] = -1

        return {
            'supertrend_value': supertrend,
            'supertrend_direction': direction
        }

    # =========================================================================
    # INDICATEURS DE VOLUME AVANCES
    # =========================================================================

    @staticmethod
    def vwap(high: np.ndarray, low: np.ndarray, close: np.ndarray,
             volume: np.ndarray) -> Dict[str, np.ndarray]:
        """
        VWAP (Volume Weighted Average Price)
        Reference cle pour les traders institutionnels
        """
        typical_price = (high + low + close) / 3
        cumulative_tp_vol = np.cumsum(typical_price * volume)
        cumulative_vol = np.cumsum(volume)

        vwap = cumulative_tp_vol / np.where(cumulative_vol != 0, cumulative_vol, 1)

        # Distance au VWAP (normalise)
        vwap_distance = (close - vwap) / vwap * 100

        # VWAP bands (2 ecarts-types)
        squared_diff = (typical_price - vwap) ** 2
        cumulative_sq_diff = np.cumsum(squared_diff * volume)
        vwap_std = np.sqrt(cumulative_sq_diff / np.where(cumulative_vol != 0, cumulative_vol, 1))

        vwap_upper = vwap + 2 * vwap_std
        vwap_lower = vwap - 2 * vwap_std

        return {
            'vwap': vwap,
            'vwap_distance': vwap_distance,
            'vwap_upper': vwap_upper,
            'vwap_lower': vwap_lower
        }

    @staticmethod
    def obv(close: np.ndarray, volume: np.ndarray) -> Dict[str, np.ndarray]:
        """
        On-Balance Volume - Mesure la pression achat/vente
        Divergences OBV/Prix = signaux puissants
        """
        n = len(close)
        obv = np.zeros(n)

        for i in range(1, n):
            if close[i] > close[i-1]:
                obv[i] = obv[i-1] + volume[i]
            elif close[i] < close[i-1]:
                obv[i] = obv[i-1] - volume[i]
            else:
                obv[i] = obv[i-1]

        # OBV EMA pour smooth
        obv_ema = ExpertCryptoIndicators._ema(obv, 21)

        # OBV momentum
        obv_momentum = np.zeros(n)
        obv_momentum[14:] = obv[14:] - obv[:-14]

        return {
            'obv': obv,
            'obv_ema': obv_ema,
            'obv_momentum': obv_momentum
        }

    @staticmethod
    def mfi(high: np.ndarray, low: np.ndarray, close: np.ndarray,
            volume: np.ndarray, period: int = 14) -> np.ndarray:
        """
        Money Flow Index - RSI pondere par le volume
        Detecte surachat/survente avec confirmation du volume
        """
        n = len(close)
        typical_price = (high + low + close) / 3
        raw_money_flow = typical_price * volume

        positive_flow = np.zeros(n)
        negative_flow = np.zeros(n)

        for i in range(1, n):
            if typical_price[i] > typical_price[i-1]:
                positive_flow[i] = raw_money_flow[i]
            else:
                negative_flow[i] = raw_money_flow[i]

        # Rolling sums
        mfi = np.zeros(n)
        for i in range(period, n):
            pos_sum = np.sum(positive_flow[i-period+1:i+1])
            neg_sum = np.sum(negative_flow[i-period+1:i+1])

            if neg_sum != 0:
                money_ratio = pos_sum / neg_sum
                mfi[i] = 100 - (100 / (1 + money_ratio))
            else:
                mfi[i] = 100

        return mfi

    @staticmethod
    def volume_profile(close: np.ndarray, volume: np.ndarray,
                       lookback: int = 50, n_bins: int = 10) -> Dict[str, np.ndarray]:
        """
        Volume Profile simplifie
        Identifie les niveaux de prix avec le plus de volume (support/resistance)
        """
        n = len(close)

        # Point of Control (POC) - prix avec le plus de volume
        poc = np.zeros(n)
        value_area_high = np.zeros(n)
        value_area_low = np.zeros(n)

        for i in range(lookback, n):
            window_close = close[i-lookback:i]
            window_vol = volume[i-lookback:i]

            # Cree bins
            price_min, price_max = window_close.min(), window_close.max()
            if price_max == price_min:
                poc[i] = price_min
                value_area_high[i] = price_max
                value_area_low[i] = price_min
                continue

            bins = np.linspace(price_min, price_max, n_bins + 1)
            bin_volumes = np.zeros(n_bins)

            for j, (c, v) in enumerate(zip(window_close, window_vol)):
                bin_idx = min(int((c - price_min) / (price_max - price_min) * n_bins), n_bins - 1)
                bin_volumes[bin_idx] += v

            # POC = bin avec le plus de volume
            poc_idx = np.argmax(bin_volumes)
            poc[i] = (bins[poc_idx] + bins[poc_idx + 1]) / 2

            # Value Area (70% du volume)
            total_vol = bin_volumes.sum()
            if total_vol > 0:
                sorted_indices = np.argsort(bin_volumes)[::-1]
                cumsum = 0
                va_indices = []
                for idx in sorted_indices:
                    cumsum += bin_volumes[idx]
                    va_indices.append(idx)
                    if cumsum >= 0.7 * total_vol:
                        break

                value_area_high[i] = bins[max(va_indices) + 1]
                value_area_low[i] = bins[min(va_indices)]

        # Distance au POC normalise
        poc_distance = (close - poc) / np.where(poc != 0, poc, 1) * 100

        return {
            'volume_poc': poc,
            'volume_va_high': value_area_high,
            'volume_va_low': value_area_low,
            'volume_poc_distance': poc_distance
        }

    # =========================================================================
    # INDICATEURS DE MOMENTUM AVANCES
    # =========================================================================

    @staticmethod
    def stochastic_rsi(close: np.ndarray, rsi_period: int = 14,
                       stoch_period: int = 14, k_period: int = 3,
                       d_period: int = 3) -> Dict[str, np.ndarray]:
        """
        Stochastic RSI - RSI applique a lui-meme
        Plus sensible que le RSI standard, ideal pour crypto volatile
        """
        n = len(close)

        # Calcul RSI
        rsi = ExpertCryptoIndicators._rsi(close, rsi_period)

        # Stochastic du RSI
        stoch_rsi = np.zeros(n)
        for i in range(rsi_period + stoch_period - 1, n):
            rsi_window = rsi[i-stoch_period+1:i+1]
            min_rsi = np.min(rsi_window)
            max_rsi = np.max(rsi_window)

            if max_rsi != min_rsi:
                stoch_rsi[i] = (rsi[i] - min_rsi) / (max_rsi - min_rsi) * 100
            else:
                stoch_rsi[i] = 50

        # K et D lines
        k_line = ExpertCryptoIndicators._sma(stoch_rsi, k_period)
        d_line = ExpertCryptoIndicators._sma(k_line, d_period)

        return {
            'stoch_rsi_k': k_line,
            'stoch_rsi_d': d_line,
            'stoch_rsi_cross': np.where(k_line > d_line, 1, -1).astype(float)
        }

    @staticmethod
    def williams_r(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                   period: int = 14) -> np.ndarray:
        """
        Williams %R - Momentum oscillator
        Similaire au Stochastic mais inverse
        """
        n = len(close)
        williams = np.zeros(n)

        for i in range(period - 1, n):
            highest = np.max(high[i-period+1:i+1])
            lowest = np.min(low[i-period+1:i+1])

            if highest != lowest:
                williams[i] = -100 * (highest - close[i]) / (highest - lowest)
            else:
                williams[i] = -50

        return williams

    @staticmethod
    def cci(high: np.ndarray, low: np.ndarray, close: np.ndarray,
            period: int = 20) -> np.ndarray:
        """
        Commodity Channel Index
        Mesure la deviation du prix par rapport a sa moyenne
        """
        n = len(close)
        typical_price = (high + low + close) / 3

        cci = np.zeros(n)
        for i in range(period - 1, n):
            tp_window = typical_price[i-period+1:i+1]
            sma = np.mean(tp_window)
            mad = np.mean(np.abs(tp_window - sma))

            if mad != 0:
                cci[i] = (typical_price[i] - sma) / (0.015 * mad)

        return cci

    @staticmethod
    def roc(close: np.ndarray, period: int = 12) -> np.ndarray:
        """
        Rate of Change - Momentum simple mais efficace
        """
        n = len(close)
        roc = np.zeros(n)

        for i in range(period, n):
            if close[i-period] != 0:
                roc[i] = ((close[i] - close[i-period]) / close[i-period]) * 100

        return roc

    # =========================================================================
    # INDICATEURS DE VOLATILITE
    # =========================================================================

    @staticmethod
    def keltner_channels(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                         ema_period: int = 20, atr_period: int = 10,
                         multiplier: float = 2.0) -> Dict[str, np.ndarray]:
        """
        Keltner Channels - Alternative aux Bollinger Bands
        Utilise ATR au lieu de l'ecart-type
        """
        ema = ExpertCryptoIndicators._ema(close, ema_period)
        atr = ExpertCryptoIndicators._atr(high, low, close, atr_period)

        upper = ema + multiplier * atr
        lower = ema - multiplier * atr

        # Position dans le channel
        channel_position = (close - lower) / np.where(upper - lower != 0, upper - lower, 1)

        return {
            'keltner_upper': upper,
            'keltner_middle': ema,
            'keltner_lower': lower,
            'keltner_position': channel_position
        }

    @staticmethod
    def donchian_channels(high: np.ndarray, low: np.ndarray,
                          period: int = 20) -> Dict[str, np.ndarray]:
        """
        Donchian Channels - Breakout trading
        Utilise par les Turtle Traders
        """
        n = len(high)
        upper = np.zeros(n)
        lower = np.zeros(n)

        for i in range(period - 1, n):
            upper[i] = np.max(high[i-period+1:i+1])
            lower[i] = np.min(low[i-period+1:i+1])

        middle = (upper + lower) / 2

        # Breakout signals
        breakout_up = (high >= upper).astype(float)
        breakout_down = (low <= lower).astype(float)

        return {
            'donchian_upper': upper,
            'donchian_middle': middle,
            'donchian_lower': lower,
            'donchian_breakout_up': breakout_up,
            'donchian_breakout_down': breakout_down
        }

    @staticmethod
    def historical_volatility(close: np.ndarray, period: int = 20) -> np.ndarray:
        """
        Volatilite historique annualisee
        Mesure le risque et l'incertitude du marche
        """
        n = len(close)
        returns = np.zeros(n)
        returns[1:] = np.log(close[1:] / close[:-1])

        hv = np.zeros(n)
        for i in range(period, n):
            hv[i] = np.std(returns[i-period:i]) * np.sqrt(365 * 24)  # Annualized for crypto (24/7)

        return hv

    # =========================================================================
    # STRUCTURE DE MARCHE
    # =========================================================================

    @staticmethod
    def market_structure(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                         lookback: int = 5) -> Dict[str, np.ndarray]:
        """
        Analyse de la structure de marche - Higher Highs/Lower Lows
        Base du Price Action trading
        """
        n = len(close)

        # Detect swing highs and lows
        swing_high = np.zeros(n)
        swing_low = np.zeros(n)

        for i in range(lookback, n - lookback):
            # Swing high: higher than all neighbors
            if high[i] == np.max(high[i-lookback:i+lookback+1]):
                swing_high[i] = high[i]
            # Swing low: lower than all neighbors
            if low[i] == np.min(low[i-lookback:i+lookback+1]):
                swing_low[i] = low[i]

        # Trend structure
        # 1 = uptrend (HH + HL), -1 = downtrend (LH + LL), 0 = range
        trend_structure = np.zeros(n)
        last_sh = 0
        last_sl = 0
        prev_sh = 0
        prev_sl = 0

        for i in range(n):
            if swing_high[i] > 0:
                prev_sh = last_sh
                last_sh = swing_high[i]
            if swing_low[i] > 0:
                prev_sl = last_sl
                last_sl = swing_low[i]

            if prev_sh > 0 and prev_sl > 0:
                hh = last_sh > prev_sh  # Higher high
                hl = last_sl > prev_sl  # Higher low
                lh = last_sh < prev_sh  # Lower high
                ll = last_sl < prev_sl  # Lower low

                if hh and hl:
                    trend_structure[i] = 1  # Uptrend
                elif lh and ll:
                    trend_structure[i] = -1  # Downtrend

        # Distance to last swing high/low
        distance_to_resistance = np.zeros(n)
        distance_to_support = np.zeros(n)
        current_resistance = high[0]
        current_support = low[0]

        for i in range(n):
            if swing_high[i] > 0:
                current_resistance = swing_high[i]
            if swing_low[i] > 0:
                current_support = swing_low[i]

            if current_resistance != 0:
                distance_to_resistance[i] = (current_resistance - close[i]) / close[i] * 100
            if current_support != 0:
                distance_to_support[i] = (close[i] - current_support) / close[i] * 100

        return {
            'swing_high': swing_high,
            'swing_low': swing_low,
            'trend_structure': trend_structure,
            'distance_to_resistance': distance_to_resistance,
            'distance_to_support': distance_to_support
        }

    @staticmethod
    def fibonacci_levels(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                         lookback: int = 50) -> Dict[str, np.ndarray]:
        """
        Niveaux de Fibonacci dynamiques
        Identifie les zones de retracement potentielles
        """
        n = len(close)

        # Ratios de Fibonacci
        fib_ratios = [0.236, 0.382, 0.5, 0.618, 0.786]

        fib_levels = {f'fib_{int(r*1000)}': np.zeros(n) for r in fib_ratios}
        fib_trend = np.zeros(n)
        closest_fib = np.zeros(n)

        for i in range(lookback, n):
            window_high = np.max(high[i-lookback:i+1])
            window_low = np.min(low[i-lookback:i+1])
            range_size = window_high - window_low

            if range_size == 0:
                continue

            # Determine trend direction for Fib
            if close[i] > close[i-lookback]:
                # Uptrend - retracements from high
                fib_trend[i] = 1
                for r in fib_ratios:
                    fib_levels[f'fib_{int(r*1000)}'][i] = window_high - range_size * r
            else:
                # Downtrend - retracements from low
                fib_trend[i] = -1
                for r in fib_ratios:
                    fib_levels[f'fib_{int(r*1000)}'][i] = window_low + range_size * r

            # Find closest Fibonacci level
            min_dist = float('inf')
            for r in fib_ratios:
                level = fib_levels[f'fib_{int(r*1000)}'][i]
                dist = abs(close[i] - level) / close[i] * 100
                if dist < min_dist:
                    min_dist = dist
                    closest_fib[i] = r * 100

        result = {'fib_trend': fib_trend, 'closest_fib_level': closest_fib}
        result.update(fib_levels)
        return result

    # =========================================================================
    # PATTERNS DE CHANDELIERS
    # =========================================================================

    @staticmethod
    def candlestick_patterns(open_: np.ndarray, high: np.ndarray,
                             low: np.ndarray, close: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Detection automatique des patterns de chandeliers japonais
        """
        n = len(close)

        body = close - open_
        body_size = np.abs(body)
        upper_shadow = high - np.maximum(open_, close)
        lower_shadow = np.minimum(open_, close) - low
        total_range = high - low

        # Ratios
        body_ratio = body_size / np.where(total_range != 0, total_range, 1)
        upper_shadow_ratio = upper_shadow / np.where(total_range != 0, total_range, 1)
        lower_shadow_ratio = lower_shadow / np.where(total_range != 0, total_range, 1)

        # Pattern detection
        patterns = {
            'doji': np.zeros(n),
            'hammer': np.zeros(n),
            'shooting_star': np.zeros(n),
            'engulfing_bullish': np.zeros(n),
            'engulfing_bearish': np.zeros(n),
            'morning_star': np.zeros(n),
            'evening_star': np.zeros(n)
        }

        for i in range(2, n):
            # Doji - corps tres petit
            if body_ratio[i] < 0.1:
                patterns['doji'][i] = 1

            # Hammer - corps petit en haut, longue meche basse
            if (body_ratio[i] < 0.3 and lower_shadow_ratio[i] > 0.6 and
                upper_shadow_ratio[i] < 0.1 and body[i] > 0):
                patterns['hammer'][i] = 1

            # Shooting Star - corps petit en bas, longue meche haute
            if (body_ratio[i] < 0.3 and upper_shadow_ratio[i] > 0.6 and
                lower_shadow_ratio[i] < 0.1 and body[i] < 0):
                patterns['shooting_star'][i] = 1

            # Bullish Engulfing
            if (body[i-1] < 0 and body[i] > 0 and
                open_[i] < close[i-1] and close[i] > open_[i-1]):
                patterns['engulfing_bullish'][i] = 1

            # Bearish Engulfing
            if (body[i-1] > 0 and body[i] < 0 and
                open_[i] > close[i-1] and close[i] < open_[i-1]):
                patterns['engulfing_bearish'][i] = 1

            # Morning Star (3 candles)
            if i >= 2:
                if (body[i-2] < 0 and body_ratio[i-1] < 0.2 and body[i] > 0 and
                    close[i] > (open_[i-2] + close[i-2]) / 2):
                    patterns['morning_star'][i] = 1

            # Evening Star (3 candles)
            if i >= 2:
                if (body[i-2] > 0 and body_ratio[i-1] < 0.2 and body[i] < 0 and
                    close[i] < (open_[i-2] + close[i-2]) / 2):
                    patterns['evening_star'][i] = 1

        # Combined pattern score
        patterns['bullish_pattern_score'] = (
            patterns['hammer'] + patterns['engulfing_bullish'] +
            patterns['morning_star']
        )
        patterns['bearish_pattern_score'] = (
            patterns['shooting_star'] + patterns['engulfing_bearish'] +
            patterns['evening_star']
        )

        return patterns

    # =========================================================================
    # INDICATEURS DE SENTIMENT/FORCE
    # =========================================================================

    @staticmethod
    def fear_greed_proxy(close: np.ndarray, volume: np.ndarray,
                         high: np.ndarray, low: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Proxy du Fear & Greed Index
        Combine plusieurs metriques pour estimer le sentiment
        """
        n = len(close)

        # 1. Volatility (fear increases with volatility)
        returns = np.zeros(n)
        returns[1:] = (close[1:] - close[:-1]) / close[:-1]
        volatility = np.zeros(n)
        for i in range(20, n):
            volatility[i] = np.std(returns[i-20:i]) * 100

        volatility_score = 100 - np.clip(volatility / 0.05 * 100, 0, 100)

        # 2. Momentum (greed increases with positive momentum)
        momentum = np.zeros(n)
        for i in range(14, n):
            momentum[i] = (close[i] - close[i-14]) / close[i-14] * 100

        momentum_score = np.clip(50 + momentum * 5, 0, 100)

        # 3. Volume trend (high volume on up days = greed)
        volume_score = np.zeros(n)
        for i in range(20, n):
            up_vol = np.sum(volume[i-20:i][returns[i-20:i] > 0])
            down_vol = np.sum(volume[i-20:i][returns[i-20:i] < 0])
            total = up_vol + down_vol
            if total > 0:
                volume_score[i] = up_vol / total * 100

        # 4. Price vs range (high = greed, low = fear)
        range_score = np.zeros(n)
        for i in range(50, n):
            high_50 = np.max(high[i-50:i+1])
            low_50 = np.min(low[i-50:i+1])
            if high_50 != low_50:
                range_score[i] = (close[i] - low_50) / (high_50 - low_50) * 100

        # Combined Fear & Greed (0-100, 0=extreme fear, 100=extreme greed)
        fear_greed = (volatility_score * 0.25 + momentum_score * 0.25 +
                     volume_score * 0.25 + range_score * 0.25)

        return {
            'fear_greed_index': fear_greed,
            'volatility_score': volatility_score,
            'momentum_score': momentum_score,
            'volume_sentiment_score': volume_score
        }

    @staticmethod
    def trend_strength(close: np.ndarray, period: int = 14) -> Dict[str, np.ndarray]:
        """
        Mesure de la force de la tendance
        Combine ADX, prix vs EMA, et momentum
        """
        n = len(close)

        # EMA trend
        ema_20 = ExpertCryptoIndicators._ema(close, 20)
        ema_50 = ExpertCryptoIndicators._ema(close, 50)

        # Trend alignment score
        trend_alignment = np.zeros(n)
        for i in range(n):
            if close[i] > ema_20[i] > ema_50[i]:
                trend_alignment[i] = 1  # Strong uptrend
            elif close[i] < ema_20[i] < ema_50[i]:
                trend_alignment[i] = -1  # Strong downtrend
            elif close[i] > ema_20[i]:
                trend_alignment[i] = 0.5  # Mild uptrend
            elif close[i] < ema_20[i]:
                trend_alignment[i] = -0.5  # Mild downtrend

        # Consecutive candles in same direction
        consecutive_dir = np.zeros(n)
        count = 0
        for i in range(1, n):
            if close[i] > close[i-1]:
                if count >= 0:
                    count += 1
                else:
                    count = 1
            elif close[i] < close[i-1]:
                if count <= 0:
                    count -= 1
                else:
                    count = -1
            consecutive_dir[i] = count

        # Normalize
        consecutive_normalized = np.clip(consecutive_dir / 5, -1, 1)

        return {
            'trend_alignment': trend_alignment,
            'consecutive_direction': consecutive_dir,
            'trend_strength_score': (trend_alignment + consecutive_normalized) / 2
        }

    # =========================================================================
    # HELPERS
    # =========================================================================

    @staticmethod
    def _ema(data: np.ndarray, period: int) -> np.ndarray:
        """Calcule EMA"""
        alpha = 2 / (period + 1)
        result = np.zeros_like(data, dtype=float)
        result[0] = data[0]
        for i in range(1, len(data)):
            result[i] = alpha * data[i] + (1 - alpha) * result[i-1]
        return result

    @staticmethod
    def _sma(data: np.ndarray, period: int) -> np.ndarray:
        """Calcule SMA"""
        n = len(data)
        result = np.zeros(n)
        for i in range(period - 1, n):
            result[i] = np.mean(data[i-period+1:i+1])
        return result

    @staticmethod
    def _rsi(data: np.ndarray, period: int = 14) -> np.ndarray:
        """Calcule RSI"""
        n = len(data)
        deltas = np.diff(data)
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)

        avg_gain = np.zeros(n)
        avg_loss = np.zeros(n)

        if len(gains) >= period:
            avg_gain[period] = np.mean(gains[:period])
            avg_loss[period] = np.mean(losses[:period])

            for i in range(period + 1, n):
                avg_gain[i] = (avg_gain[i-1] * (period-1) + gains[i-1]) / period
                avg_loss[i] = (avg_loss[i-1] * (period-1) + losses[i-1]) / period

        rs = np.where(avg_loss != 0, avg_gain / avg_loss, 100)
        rsi = 100 - (100 / (1 + rs))
        return rsi

    @staticmethod
    def _atr(high: np.ndarray, low: np.ndarray, close: np.ndarray,
             period: int = 14) -> np.ndarray:
        """Calcule ATR"""
        n = len(close)
        tr = np.zeros(n)
        tr[0] = high[0] - low[0]
        for i in range(1, n):
            tr[i] = max(high[i] - low[i],
                       abs(high[i] - close[i-1]),
                       abs(low[i] - close[i-1]))
        return ExpertCryptoIndicators._ema(tr, period)

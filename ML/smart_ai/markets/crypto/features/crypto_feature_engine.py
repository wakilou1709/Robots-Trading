"""
Crypto Feature Engine
======================
Specialized feature engineering for cryptocurrency trading.

Combines:
1. Technical Analysis (same as Forex)
2. On-Chain Metrics (crypto-specific)
3. Whale Activity (crypto-specific)
4. Crypto Sentiment (Fear & Greed, etc.)
5. Crypto News (different sources than Forex)
6. SMC/Order Flow (adapted for crypto)

Does NOT include:
- COT data (Forex only)
- FRED fundamentals (limited relevance)
- Traditional Forex correlations
"""

import os
import sys
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import logging

# Add parent paths
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from smart_ai.markets.crypto.collectors.onchain_collector import OnChainCollector
from smart_ai.markets.crypto.collectors.whale_tracker import WhaleTracker
from smart_ai.markets.crypto.collectors.crypto_sentiment import CryptoSentimentCollector
from smart_ai.markets.crypto.collectors.crypto_news import CryptoNewsCollector

# Social Media Sentiment (NEW)
try:
    from smart_ai.collectors.social.social_aggregator import SocialSentimentAggregator
    HAS_SOCIAL = True
except ImportError:
    HAS_SOCIAL = False

# Import shared technical experts
try:
    from smart_ai.experts.smart_money_concepts import SmartMoneyConcepts
    from smart_ai.experts.order_flow import OrderFlowAnalyzer
    from smart_ai.experts.seasonality import SeasonalityAnalyzer
    HAS_EXPERTS = True
except ImportError:
    HAS_EXPERTS = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CryptoFeatureEngine:
    """
    Generates crypto-specific features for ML models.

    Feature categories:
    - Technical (30+ features): RSI, MACD, Bollinger, ATR, etc.
    - SMC (20+ features): Order blocks, liquidity zones, FVG
    - Order Flow (15+ features): Delta, CVD, absorption
    - On-Chain (12+ features): NVT, MVRV, hash rate, etc.
    - Whale (12+ features): Accumulation, distribution, flow
    - Sentiment (15+ features): Fear & Greed, funding, LS ratio
    - News (10+ features): Sentiment, impact, regulatory risk

    Total: ~140 crypto-specific features (including social)
    """

    def __init__(self, enable_social: bool = True):
        # Technical collectors (shared)
        if HAS_EXPERTS:
            self.smc = SmartMoneyConcepts()
            self.order_flow = OrderFlowAnalyzer()
            self.seasonality = SeasonalityAnalyzer()
        else:
            self.smc = None
            self.order_flow = None
            self.seasonality = None

        # Crypto-specific collectors
        self.onchain = OnChainCollector()
        self.whale_tracker = None  # Disabled: WhaleTracker uses 100% np.random data
        self.sentiment = CryptoSentimentCollector()
        self.news = CryptoNewsCollector()

        # Social Media Sentiment (NEW)
        self.social = None
        if enable_social and HAS_SOCIAL:
            try:
                self.social = SocialSentimentAggregator()
                logger.info("Social sentiment collector enabled")
            except Exception as e:
                logger.warning(f"Could not initialize social collector: {e}")

        logger.info("CryptoFeatureEngine initialized")

    def generate_technical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate standard technical analysis features."""
        features = pd.DataFrame(index=df.index)

        # Price features
        features['returns'] = df['close'].pct_change()
        features['log_returns'] = np.log(df['close'] / df['close'].shift(1))

        # Moving averages
        for period in [5, 10, 20, 50, 100]:
            features[f'sma_{period}'] = df['close'].rolling(period).mean()
            features[f'ema_{period}'] = df['close'].ewm(span=period).mean()
            features[f'price_vs_sma_{period}'] = (df['close'] - features[f'sma_{period}']) / features[f'sma_{period}']

        # Trend
        features['trend_5_20'] = (features['sma_5'] - features['sma_20']) / features['sma_20']
        features['trend_20_50'] = (features['sma_20'] - features['sma_50']) / features['sma_50']

        # RSI
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.inf)
        features['rsi_14'] = 100 - (100 / (1 + rs))
        features['rsi_oversold'] = (features['rsi_14'] < 30).astype(int)
        features['rsi_overbought'] = (features['rsi_14'] > 70).astype(int)

        # MACD
        ema12 = df['close'].ewm(span=12).mean()
        ema26 = df['close'].ewm(span=26).mean()
        features['macd'] = ema12 - ema26
        features['macd_signal'] = features['macd'].ewm(span=9).mean()
        features['macd_hist'] = features['macd'] - features['macd_signal']
        features['macd_bullish'] = (features['macd_hist'] > 0).astype(int)

        # Bollinger Bands
        sma20 = df['close'].rolling(20).mean()
        std20 = df['close'].rolling(20).std()
        features['bb_upper'] = sma20 + 2 * std20
        features['bb_lower'] = sma20 - 2 * std20
        features['bb_width'] = (features['bb_upper'] - features['bb_lower']) / sma20
        features['bb_position'] = (df['close'] - features['bb_lower']) / (features['bb_upper'] - features['bb_lower'])

        # Volatility
        features['atr_14'] = self._calculate_atr(df, 14)
        features['atr_pct'] = features['atr_14'] / df['close']
        features['volatility_20'] = features['returns'].rolling(20).std()

        # Volume features (crypto-specific: 24/7 volume patterns)
        if 'volume' in df.columns and df['volume'].sum() > 0:
            features['volume_sma_20'] = df['volume'].rolling(20).mean()
            features['volume_ratio'] = df['volume'] / features['volume_sma_20']
            features['volume_spike'] = (features['volume_ratio'] > 2).astype(int)

            # OBV
            obv = (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()
            features['obv'] = obv
            features['obv_slope'] = obv.diff(5) / 5

        # Momentum
        features['momentum_10'] = df['close'] / df['close'].shift(10) - 1
        features['momentum_20'] = df['close'] / df['close'].shift(20) - 1

        # ADX for trend strength
        features['adx'] = self._calculate_adx(df, 14)
        features['strong_trend'] = (features['adx'] > 25).astype(int)

        return features

    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Average True Range."""
        high_low = df['high'] - df['low']
        high_close = abs(df['high'] - df['close'].shift(1))
        low_close = abs(df['low'] - df['close'].shift(1))
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return true_range.rolling(period).mean()

    def _calculate_adx(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate ADX."""
        plus_dm = df['high'].diff()
        minus_dm = -df['low'].diff()

        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

        atr = self._calculate_atr(df, period)

        plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(period).mean() / atr)

        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = dx.rolling(period).mean()

        return adx

    def generate_smc_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate Smart Money Concepts features."""
        features = pd.DataFrame(index=df.index)

        if self.smc:
            try:
                smc_features = self.smc.generate_features(df)
                for col in smc_features.columns:
                    features[f'smc_{col}'] = smc_features[col]
            except Exception as e:
                logger.warning(f"SMC feature error: {e}")

        # Basic SMC if expert not available
        if features.empty:
            # Simple order block detection
            features['swing_high'] = df['high'].rolling(5).max() == df['high']
            features['swing_low'] = df['low'].rolling(5).min() == df['low']

            # Break of structure
            features['higher_high'] = df['high'] > df['high'].shift(1)
            features['lower_low'] = df['low'] < df['low'].shift(1)

            # Fair value gaps (simplified)
            features['fvg_up'] = (df['low'] > df['high'].shift(2)).astype(int)
            features['fvg_down'] = (df['high'] < df['low'].shift(2)).astype(int)

        return features

    def generate_orderflow_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate Order Flow features (adapted for crypto)."""
        features = pd.DataFrame(index=df.index)

        if self.order_flow:
            try:
                of_features = self.order_flow.generate_features(df)
                for col in of_features.columns:
                    features[f'of_{col}'] = of_features[col]
            except Exception as e:
                logger.warning(f"Order flow feature error: {e}")

        # Basic order flow approximation from OHLCV
        if features.empty or len(features.columns) < 5:
            # Delta estimation from candle shape
            body = df['close'] - df['open']
            range_size = df['high'] - df['low']

            features['of_delta_est'] = body / range_size.replace(0, 1)
            features['of_buying_pressure'] = (df['close'] - df['low']) / range_size.replace(0, 1)
            features['of_selling_pressure'] = (df['high'] - df['close']) / range_size.replace(0, 1)

            # CVD approximation
            if 'volume' in df.columns:
                features['of_cvd'] = (features['of_delta_est'] * df['volume']).cumsum()
                features['of_cvd_slope'] = features['of_cvd'].diff(5)

        return features

    def generate_onchain_features(self, symbol: str) -> Dict[str, float]:
        """Generate on-chain features for crypto."""
        try:
            metrics = self.onchain.collect(symbol)
            return self.onchain.calculate_features(metrics)
        except Exception as e:
            logger.warning(f"On-chain feature error for {symbol}: {e}")
            return {}

    def generate_whale_features(self, symbol: str) -> Dict[str, float]:
        """Generate whale tracking features.

        Disabled: WhaleTracker has no real API source - it generates
        100% np.random data which degrades model quality.
        Re-enable when a real whale tracking API is connected.
        """
        logger.info("WhaleTracker disabled - no real API source available")
        return {}

    def generate_sentiment_features(self) -> Dict[str, float]:
        """Generate crypto sentiment features."""
        try:
            sentiment = self.sentiment.collect()
            return self.sentiment.calculate_features(sentiment)
        except Exception as e:
            logger.warning(f"Sentiment feature error: {e}")
            return {}

    def generate_news_features(self, symbol: str) -> Dict[str, float]:
        """Generate crypto news features."""
        try:
            news = self.news.collect_all(hours_back=24)
            return self.news.calculate_features(news, symbol)
        except Exception as e:
            logger.warning(f"News feature error: {e}")
            return {}

    def generate_social_features(self, symbol: str) -> Dict[str, float]:
        """
        Generate social media sentiment features (Twitter + Reddit).

        NEW: Real-time sentiment from social networks.
        Adds ~25 features including:
        - Aggregated sentiment score
        - Platform-specific scores (Twitter/Reddit)
        - Momentum and acceleration
        - Extreme detection
        - Contrarian signals
        """
        if not self.social:
            return {}

        try:
            # Map crypto symbol to common name
            symbol_map = {
                'BTCUSD': 'BTC', 'BTCUSDT': 'BTC', 'BTC': 'BTC',
                'ETHUSD': 'ETH', 'ETHUSDT': 'ETH', 'ETH': 'ETH',
                'LTCUSD': 'LTC', 'LTCUSDT': 'LTC', 'LTC': 'LTC',
                'XRPUSD': 'XRP', 'XRPUSDT': 'XRP', 'XRP': 'XRP',
                'SOLUSD': 'SOL', 'SOLUSDT': 'SOL', 'SOL': 'SOL',
                'BNBUSD': 'BNB', 'BNBUSDT': 'BNB', 'BNB': 'BNB',
                'ADAUSD': 'ADA', 'ADAUSDT': 'ADA', 'ADA': 'ADA',
                'DOGEUSD': 'DOGE', 'DOGEUSDT': 'DOGE', 'DOGE': 'DOGE'
            }

            # Get base symbol
            base_symbol = symbol.upper()
            for key, value in symbol_map.items():
                if key in base_symbol or base_symbol.startswith(key[:3]):
                    base_symbol = value
                    break

            # Generate all social features
            return self.social.generate_features(base_symbol, market='crypto')

        except Exception as e:
            logger.warning(f"Social feature error for {symbol}: {e}")
            return {}

    def generate_all_features(self, df: pd.DataFrame, symbol: str) -> Tuple[pd.DataFrame, List[str]]:
        """
        Generate all crypto features.

        Returns:
            Tuple of (features_df, feature_names)
        """
        logger.info(f"Generating crypto features for {symbol} ({len(df)} bars)...")

        # Technical features (time-series)
        tech_features = self.generate_technical_features(df)
        smc_features = self.generate_smc_features(df)
        of_features = self.generate_orderflow_features(df)

        # Combine time-series features
        all_features = pd.concat([tech_features, smc_features, of_features], axis=1)

        # Crypto-specific features (point-in-time, broadcast to all rows)
        onchain_dict = self.generate_onchain_features(symbol)
        whale_dict = self.generate_whale_features(symbol)
        sentiment_dict = self.generate_sentiment_features()
        news_dict = self.generate_news_features(symbol)
        social_dict = self.generate_social_features(symbol)  # NEW: Social sentiment

        # Add point-in-time features
        for feat_dict in [onchain_dict, whale_dict, sentiment_dict, news_dict, social_dict]:
            for key, value in feat_dict.items():
                all_features[key] = value

        # Clean up
        all_features = all_features.replace([np.inf, -np.inf], np.nan)
        nan_pct = all_features.isna().mean().mean()
        if nan_pct > 0.10:
            logger.warning(f"High NaN rate ({nan_pct:.1%}) in crypto features before fill.")
        all_features = all_features.ffill(limit=5).bfill(limit=5).fillna(0)

        # Drop warmup period
        warmup = 100
        all_features = all_features.iloc[warmup:]

        feature_names = list(all_features.columns)
        logger.info(f"Generated {len(feature_names)} crypto features")

        return all_features, feature_names

    def get_feature_groups(self) -> Dict[str, List[str]]:
        """Return feature names grouped by category."""
        return {
            'technical': [
                'returns', 'log_returns', 'rsi_14', 'macd', 'macd_hist',
                'bb_width', 'bb_position', 'atr_pct', 'adx', 'momentum_10'
            ],
            'smc': [
                'smc_order_block', 'smc_liquidity_zone', 'smc_fvg',
                'smc_bos', 'smc_choch', 'swing_high', 'swing_low'
            ],
            'order_flow': [
                'of_delta_est', 'of_buying_pressure', 'of_selling_pressure',
                'of_cvd', 'of_cvd_slope'
            ],
            'onchain': [
                'onchain_nvt', 'onchain_mvrv', 'onchain_hashrate_log',
                'onchain_active_addr_log', 'onchain_flow_signal'
            ],
            'whale': [
                'whale_sentiment', 'whale_accumulation', 'whale_bullish_signal',
                'whale_bearish_signal', 'whale_volume_log'
            ],
            'sentiment': [
                'crypto_fear_greed', 'crypto_extreme_fear', 'crypto_extreme_greed',
                'crypto_funding_rate', 'crypto_ls_ratio', 'crypto_contrarian_signal'
            ],
            'news': [
                'crypto_news_sentiment', 'crypto_news_high_impact',
                'crypto_news_regulatory', 'crypto_regulatory_risk'
            ],
            'social': [
                'social_sentiment_score', 'social_confidence', 'social_volume_norm',
                'twitter_sentiment', 'reddit_sentiment',
                'social_momentum', 'social_acceleration',
                'social_extreme_bullish', 'social_extreme_bearish',
                'social_contrarian_buy', 'social_contrarian_sell',
                'social_signals_agree', 'social_divergence'
            ]
        }


if __name__ == '__main__':
    # Test crypto feature engine
    print("Testing Crypto Feature Engine...")
    print("=" * 60)

    engine = CryptoFeatureEngine()

    # Create sample data
    dates = pd.date_range('2024-01-01', periods=200, freq='D')
    np.random.seed(42)
    prices = 50000 * np.exp(np.cumsum(np.random.randn(200) * 0.02))

    df = pd.DataFrame({
        'open': prices * (1 + np.random.randn(200) * 0.005),
        'high': prices * (1 + abs(np.random.randn(200) * 0.01)),
        'low': prices * (1 - abs(np.random.randn(200) * 0.01)),
        'close': prices,
        'volume': np.random.uniform(1e9, 5e9, 200)
    }, index=dates)

    # Generate features
    features_df, feature_names = engine.generate_all_features(df, 'BTC')

    print(f"\nGenerated {len(feature_names)} features")
    print(f"Data shape: {features_df.shape}")

    # Show feature groups
    groups = engine.get_feature_groups()
    print("\nFeature groups:")
    for group, feats in groups.items():
        print(f"  {group}: {len(feats)} features")

    # Show sample values
    print("\nSample feature values (last row):")
    for col in feature_names[:20]:
        print(f"  {col}: {features_df[col].iloc[-1]:.4f}")

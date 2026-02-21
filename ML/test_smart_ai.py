"""
test_smart_ai.py - Test du système Smart AI complet
====================================================
Teste l'intégration des:
- News sentiment (RSS feeds)
- Calendar économique (ForexFactory)
- Données fondamentales (FRED API - optionnel)

Usage:
    python test_smart_ai.py
    python test_smart_ai.py --with-api-keys
"""

import os
import sys
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)


def test_news_collector():
    """Test du collecteur de news."""
    print("\n" + "="*60)
    print("TEST: News Collector (RSS Feeds)")
    print("="*60)

    try:
        from smart_ai.collectors.news_collector import NewsCollector

        collector = NewsCollector()

        # Collecter les news
        print("\nCollecting news from RSS feeds...")
        result = collector.collect(max_age_hours=24)
        print(f"  Result: {result}")

        # Get actual news headlines
        headlines = collector.get_recent_headlines(limit=10)
        print(f"  Collected: {len(headlines)} articles")

        if headlines:
            print("\n  Recent headlines:")
            for item in headlines[:5]:
                sentiment = item.get('sentiment', {}).get('polarity', 0)
                title = item.get('title', '')[:60]
                source = item.get('source', 'unknown')
                currencies = item.get('currencies', [])
                print(f"    [{source}] {title}...")
                print(f"      Sentiment: {sentiment:.2f}, Currencies: {currencies}")

        # Get features pour EURUSD
        features = collector.get_features('EURUSD')
        print(f"\n  Features for EURUSD:")
        for k, v in features.items():
            print(f"    {k}: {v}")

        return True

    except Exception as e:
        logger.error(f"News collector test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_calendar_collector():
    """Test du collecteur de calendrier économique."""
    print("\n" + "="*60)
    print("TEST: Calendar Collector (ForexFactory)")
    print("="*60)

    try:
        from smart_ai.collectors.calendar_collector import CalendarCollector, EventImpact

        collector = CalendarCollector()

        # Collecter les événements
        print("\nFetching economic calendar...")
        result = collector.collect()
        print(f"  Result: {result}")

        # Événements à venir
        upcoming = collector.get_upcoming_events(hours=48)
        print(f"\n  Upcoming events (48h): {len(upcoming)}")

        for event in upcoming[:5]:
            hours = event.hours_until()
            impact = "HIGH" if event.impact == EventImpact.HIGH else "MEDIUM"
            print(f"    [{event.currency}] {event.event_name} - {impact} - in {hours:.1f}h")

        # Features pour EURUSD
        features = collector.get_features('EURUSD')
        print(f"\n  Features for EURUSD:")
        for k, v in features.items():
            print(f"    {k}: {v}")

        # Should avoid trading?
        should_avoid, reason = collector.should_avoid_trading('EURUSD')
        print(f"\n  Should avoid trading EURUSD? {should_avoid}")
        if reason:
            print(f"    Reason: {reason}")

        return True

    except Exception as e:
        logger.error(f"Calendar collector test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_fundamental_collector():
    """Test du collecteur de données fondamentales (FRED)."""
    print("\n" + "="*60)
    print("TEST: Fundamental Collector (FRED API)")
    print("="*60)

    try:
        from smart_ai.collectors.fundamental_collector import FundamentalCollector

        # Check for API key
        api_key = os.environ.get('FRED_API_KEY')
        if not api_key:
            api_keys_path = os.path.join(SCRIPT_DIR, 'smart_ai', 'config', 'api_keys.yaml')
            if os.path.exists(api_keys_path):
                import yaml
                with open(api_keys_path, 'r') as f:
                    keys = yaml.safe_load(f)
                    api_key = keys.get('fred_api_key')

        if not api_key:
            print("\n  FRED API key not configured")
            print("  Get free key at: https://fred.stlouisfed.org/docs/api/api_key.html")
            print("  Set env: FRED_API_KEY=your_key")
            print("  Or add to: ML/smart_ai/config/api_keys.yaml")
            return True  # Not a failure, just not configured

        collector = FundamentalCollector(api_key=api_key)

        print("\nFetching fundamental data from FRED...")
        result = collector.collect()
        print(f"  Result: {result}")

        # Features pour EURUSD
        features = collector.get_features('EURUSD')
        print(f"\n  Features for EURUSD:")
        for k, v in features.items():
            print(f"    {k}: {v:.4f}" if isinstance(v, float) else f"    {k}: {v}")

        return True

    except Exception as e:
        logger.error(f"Fundamental collector test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_smart_features():
    """Test du moteur de features Smart AI."""
    print("\n" + "="*60)
    print("TEST: Smart Feature Engine")
    print("="*60)

    try:
        import pandas as pd
        import numpy as np

        # Generate sample data
        n = 100
        dates = pd.date_range('2024-01-01', periods=n, freq='1h')
        price = 1.10 + np.cumsum(np.random.normal(0, 0.001, n))

        df = pd.DataFrame({
            'open': price + np.random.normal(0, 0.0005, n),
            'high': price + np.abs(np.random.normal(0, 0.001, n)),
            'low': price - np.abs(np.random.normal(0, 0.001, n)),
            'close': price,
            'volume': np.random.uniform(1000, 5000, n)
        }, index=dates)

        from smart_ai.features.smart_feature_engine import SmartFeatureEngine

        engine = SmartFeatureEngine()

        print("\nCalculating smart features...")

        # SmartFeatureEngine works with raw indicator data, not DataFrames
        # Get the last row as raw data
        last_row = df.iloc[-1]
        raw_data = {
            'ema_fast': last_row['close'],  # Simplified for test
            'ema_medium': last_row['close'] * 0.999,
            'ema_slow': last_row['close'] * 0.998,
            'ema_fast_prev': last_row['close'] * 0.9995,
            'ema_medium_prev': last_row['close'] * 0.9985,
            'adx_value': 25.0,
            'adx_plus_di': 22.0,
            'adx_minus_di': 18.0,
            'rsi_value': 55.0,
            'rsi_prev': 53.0,
            'macd_main': 0.0001,
            'macd_signal': 0.00008,
            'macd_histogram': 0.00002,
            'macd_hist_prev': 0.00001,
            'bb_upper': last_row['high'],
            'bb_middle': last_row['close'],
            'bb_lower': last_row['low'],
            'atr_value': (last_row['high'] - last_row['low']),
            'price_close': last_row['close'],
            'price_high': last_row['high'],
            'price_low': last_row['low'],
            'price_open': last_row['open']
        }

        features = engine.create_features(raw_data, symbol='EURUSD')

        print(f"  Total features: {len(features)}")
        print(f"  Sample feature names: {engine.get_feature_names()[:10]}")

        # Check for collector features
        all_feature_names = engine.get_feature_names()
        collector_features = [c for c in all_feature_names if 'news' in c or 'calendar' in c or 'event' in c]
        print(f"\n  Collector features: {collector_features}")

        return True

    except Exception as e:
        logger.error(f"Smart feature engine test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_integration():
    """Test d'intégration complet."""
    print("\n" + "="*60)
    print("TEST: Full Integration (Robot + IA + Smart AI)")
    print("="*60)

    try:
        import pandas as pd
        import numpy as np

        # Load real data
        data_path = os.path.join(SCRIPT_DIR, 'data', 'EURUSD_data.csv')
        if not os.path.exists(data_path):
            print("  No test data available")
            return True

        df = pd.read_csv(data_path)
        df.columns = [c.lower() for c in df.columns]
        if 'datetime' in df.columns:
            df['datetime'] = pd.to_datetime(df['datetime'])
            df = df.set_index('datetime')

        # Use last 500 bars
        df = df.iloc[-500:]

        print(f"\n  Loaded {len(df)} bars for testing")

        # Initialize collectors
        from smart_ai.collectors import NewsCollector, CalendarCollector

        news_collector = NewsCollector()
        calendar_collector = CalendarCollector()

        print("\n  Collecting live market intelligence...")

        # Collect news
        try:
            news = news_collector.collect(max_age_hours=24)
            news_features = news_collector.get_features('EURUSD')
            print(f"    News: {len(news)} articles, sentiment={news_features.get('news_sentiment_combined', 0):.2f}")
        except Exception as e:
            print(f"    News: Error - {e}")
            news_features = {}

        # Collect calendar
        try:
            calendar_collector.collect()
            calendar_features = calendar_collector.get_features('EURUSD')
            print(f"    Calendar: risk={calendar_features.get('event_risk_score', 0):.2f}, "
                  f"hours_to_event={calendar_features.get('hours_to_high_impact_base', 168):.1f}h")
        except Exception as e:
            print(f"    Calendar: Error - {e}")
            calendar_features = {}

        # Check if should trade
        should_avoid, reason = calendar_collector.should_avoid_trading('EURUSD')

        print(f"\n  Trading Decision:")
        print(f"    Should avoid: {should_avoid}")
        if reason:
            print(f"    Reason: {reason}")
        else:
            print(f"    Clear to trade based on calendar")

        # Sentiment analysis
        if news_features.get('news_sentiment_combined', 0) > 0.3:
            print(f"    News sentiment: BULLISH for EUR")
        elif news_features.get('news_sentiment_combined', 0) < -0.3:
            print(f"    News sentiment: BEARISH for EUR")
        else:
            print(f"    News sentiment: NEUTRAL")

        return True

    except Exception as e:
        logger.error(f"Integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("="*60)
    print("  SMART AI SYSTEM TEST")
    print("  Testing Expert-Level Trading Intelligence")
    print("="*60)

    results = {}

    # Test each component
    results['News Collector'] = test_news_collector()
    results['Calendar Collector'] = test_calendar_collector()
    results['Fundamental Collector'] = test_fundamental_collector()
    results['Smart Features'] = test_smart_features()
    results['Full Integration'] = test_integration()

    # Summary
    print("\n" + "="*60)
    print("  TEST SUMMARY")
    print("="*60)

    for test, passed in results.items():
        status = "[PASS]" if passed else "[FAIL]"
        print(f"  {test}: {status}")

    all_passed = all(results.values())
    print("\n" + "="*60)
    if all_passed:
        print("  ALL TESTS PASSED!")
    else:
        print("  SOME TESTS FAILED - Check logs above")
    print("="*60)


if __name__ == "__main__":
    main()

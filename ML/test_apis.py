"""
Test API Keys - Verify NewsAPI and FRED API are working
"""

import os
import sys

# Add paths
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_newsapi():
    """Test NewsAPI connection."""
    print("\n" + "="*50)
    print("Testing NewsAPI...")
    print("="*50)

    try:
        import requests

        api_key = os.environ.get("NEWSAPI_KEY", "")  # ancienne cle retiree : elle etait publique
        url = f"https://newsapi.org/v2/everything?q=forex&pageSize=5&apiKey={api_key}"

        response = requests.get(url, timeout=10)
        data = response.json()

        if response.status_code == 200 and data.get('status') == 'ok':
            articles = data.get('articles', [])
            print(f"[OK] NewsAPI fonctionne! {len(articles)} articles recuperes")

            if articles:
                print("\nDernieres news forex:")
                for i, article in enumerate(articles[:3], 1):
                    title = article.get('title', 'N/A')[:60]
                    print(f"  {i}. {title}...")
            return True
        else:
            print(f"[ERREUR] NewsAPI: {data.get('message', 'Erreur inconnue')}")
            return False

    except ImportError:
        print("[ERREUR] Module 'requests' non installe")
        return False
    except Exception as e:
        print(f"[ERREUR] NewsAPI: {e}")
        return False


def test_fred():
    """Test FRED API connection."""
    print("\n" + "="*50)
    print("Testing FRED API...")
    print("="*50)

    try:
        from fredapi import Fred

        api_key = os.environ.get("FRED_API_KEY", "")  # ancienne cle retiree : elle etait publique
        fred = Fred(api_key=api_key)

        # Test: Get Fed Funds Rate
        data = fred.get_series('FEDFUNDS', limit=5)

        if data is not None and len(data) > 0:
            latest_rate = data.iloc[-1]
            latest_date = data.index[-1]
            print(f"[OK] FRED API fonctionne!")
            print(f"\nDonnees economiques recentes:")
            print(f"  - Fed Funds Rate: {latest_rate:.2f}% ({latest_date.strftime('%Y-%m')})")

            # Test more series
            try:
                vix = fred.get_series('VIXCLS', limit=1)
                if vix is not None and len(vix) > 0:
                    print(f"  - VIX Index: {vix.iloc[-1]:.2f}")
            except:
                pass

            try:
                unemp = fred.get_series('UNRATE', limit=1)
                if unemp is not None and len(unemp) > 0:
                    print(f"  - US Unemployment: {unemp.iloc[-1]:.1f}%")
            except:
                pass

            return True
        else:
            print("[ERREUR] FRED: Pas de donnees recues")
            return False

    except ImportError:
        print("[ERREUR] Module 'fredapi' non installe")
        print("  Installez avec: pip install fredapi")
        return False
    except Exception as e:
        print(f"[ERREUR] FRED API: {e}")
        return False


def test_rss_feeds():
    """Test RSS feed parsing."""
    print("\n" + "="*50)
    print("Testing RSS Feeds (gratuit, illimite)...")
    print("="*50)

    try:
        import feedparser

        feeds = {
            'FXStreet': 'https://www.fxstreet.com/rss/news',
            'ForexLive': 'https://www.forexlive.com/feed',
        }

        success = 0
        for name, url in feeds.items():
            try:
                feed = feedparser.parse(url)
                if feed.entries:
                    print(f"[OK] {name}: {len(feed.entries)} articles")
                    success += 1
                else:
                    print(f"[WARN] {name}: Aucun article")
            except Exception as e:
                print(f"[ERREUR] {name}: {e}")

        return success > 0

    except ImportError:
        print("[ERREUR] Module 'feedparser' non installe")
        print("  Installez avec: pip install feedparser")
        return False


def test_sentiment():
    """Test sentiment analysis."""
    print("\n" + "="*50)
    print("Testing Sentiment Analysis...")
    print("="*50)

    try:
        from textblob import TextBlob

        test_texts = [
            ("EUR surges on hawkish ECB comments", "Bullish"),
            ("Dollar falls amid recession fears", "Bearish"),
            ("Markets remain stable today", "Neutral")
        ]

        print("[OK] TextBlob fonctionne!")
        print("\nTest de sentiment:")

        for text, expected in test_texts:
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            sentiment = "Bullish" if polarity > 0.1 else "Bearish" if polarity < -0.1 else "Neutral"
            status = "[OK]" if sentiment == expected else "[~]"
            print(f"  {status} '{text[:40]}...' -> {sentiment} ({polarity:.2f})")

        return True

    except ImportError:
        print("[ERREUR] Module 'textblob' non installe")
        print("  Installez avec: pip install textblob")
        return False
    except Exception as e:
        print(f"[ERREUR] TextBlob: {e}")
        return False


def main():
    print("\n" + "#"*60)
    print("#  TEST DES APIs - Smart AI Trading System")
    print("#"*60)

    results = {
        'NewsAPI': test_newsapi(),
        'FRED API': test_fred(),
        'RSS Feeds': test_rss_feeds(),
        'Sentiment': test_sentiment()
    }

    print("\n" + "="*50)
    print("RESUME")
    print("="*50)

    all_ok = True
    for name, status in results.items():
        icon = "[OK]" if status else "[FAIL]"
        print(f"  {icon} {name}")
        if not status:
            all_ok = False

    if all_ok:
        print("\n[SUCCESS] Toutes les APIs fonctionnent!")
        print("Vous pouvez lancer le serveur Smart AI:")
        print("  python run_smart_server.py")
    else:
        print("\n[WARNING] Certaines APIs ne fonctionnent pas.")
        print("Verifiez les dependances avec:")
        print("  pip install feedparser beautifulsoup4 textblob fredapi requests")

    return all_ok


if __name__ == '__main__':
    main()

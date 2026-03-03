"""
Calendar Collector - Collects economic calendar events from ForexFactory
Parses HIGH impact events and calculates time until next event per currency
"""

import logging
import re
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum

try:
    import requests
    from bs4 import BeautifulSoup
    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

try:
    import feedparser
    HAS_FEEDPARSER = True
except ImportError:
    HAS_FEEDPARSER = False

from .base_collector import BaseCollector

logger = logging.getLogger(__name__)


class EventImpact(Enum):
    """Economic event impact levels."""
    LOW = 1
    MEDIUM = 2
    HIGH = 3


@dataclass
class EconomicEvent:
    """Economic calendar event."""
    currency: str
    event_name: str
    datetime: datetime
    impact: EventImpact
    actual: Optional[str] = None
    forecast: Optional[str] = None
    previous: Optional[str] = None

    def hours_until(self) -> float:
        """Hours until event."""
        delta = self.datetime - datetime.now()
        return delta.total_seconds() / 3600

    def is_upcoming(self, hours: float = 24) -> bool:
        """Check if event is within specified hours."""
        return 0 <= self.hours_until() <= hours


# Currency to ForexFactory symbol mapping
FF_CURRENCIES = {
    'USD': 'USD', 'EUR': 'EUR', 'GBP': 'GBP', 'JPY': 'JPY',
    'AUD': 'AUD', 'CAD': 'CAD', 'CHF': 'CHF', 'NZD': 'NZD'
}

# High impact events keywords
HIGH_IMPACT_KEYWORDS = [
    'interest rate', 'rate decision', 'nfp', 'non-farm', 'payrolls',
    'gdp', 'cpi', 'inflation', 'employment', 'fomc', 'ecb', 'boe',
    'monetary policy', 'central bank', 'retail sales', 'pmi'
]


class CalendarCollector(BaseCollector):
    """
    Collects economic calendar events from ForexFactory.
    Focuses on HIGH impact events that affect trading.
    """

    def __init__(self, update_interval: int = 1800):  # 30 min default
        """
        Initialize calendar collector.

        Args:
            update_interval: Update interval in seconds
        """
        super().__init__('CalendarCollector', update_interval)

        # ForexFactory URL
        self.ff_url = 'https://www.forexfactory.com/calendar'

        # Event storage
        self._events: List[EconomicEvent] = []
        self._events_by_currency: Dict[str, List[EconomicEvent]] = {}

        # Check dependencies
        if not HAS_DEPS:
            logger.warning("requests/beautifulsoup4 not installed - calendar disabled")

    def _fetch_data(self, **kwargs) -> Dict[str, Any]:
        """Fetch calendar data from JSON API, ForexFactory, or fallback sources."""
        if not HAS_DEPS:
            return {'error': 'dependencies not installed'}

        events = []
        source = 'none'

        # Try JSON API first (most reliable, no 403 issues)
        try:
            events = self._fetch_json_calendar()
            if events:
                source = 'json_api'
        except Exception as e:
            logger.warning(f"JSON calendar API fetch failed: {e}")

        # Fallback to ForexFactory scraping
        if not events:
            try:
                events = self._scrape_forexfactory()
                if events:
                    source = 'forexfactory'
            except Exception as e:
                logger.warning(f"ForexFactory fetch failed: {e}")

        # Fallback to DailyFX RSS
        if not events and HAS_FEEDPARSER:
            try:
                events = self._fetch_dailyfx_calendar()
                if events:
                    source = 'dailyfx'
            except Exception as e:
                logger.warning(f"DailyFX fetch failed: {e}")

        # Fallback to FXStreet RSS
        if not events and HAS_FEEDPARSER:
            try:
                events = self._fetch_fxstreet_calendar()
                if events:
                    source = 'fxstreet'
            except Exception as e:
                logger.warning(f"FXStreet fetch failed: {e}")

        # Use fallback events if all sources failed
        if not events:
            events = self._use_fallback_events()
            source = 'fallback'

        # Store events
        self._events = events
        self._organize_by_currency(events)

        return {
            'total_events': len(events),
            'high_impact': len([e for e in events if e.impact == EventImpact.HIGH]),
            'currencies': list(self._events_by_currency.keys()),
            'source': source,
            'timestamp': datetime.now().isoformat()
        }

    def _fetch_json_calendar(self) -> List[EconomicEvent]:
        """Fetch calendar from free JSON API (mirrors ForexFactory data, no 403)."""
        events = []

        urls = [
            'https://nfs.faireconomy.media/ff_calendar_thisweek.json',
            'https://nfs.faireconomy.media/ff_calendar_nextweek.json',
        ]

        for url in urls:
            try:
                response = requests.get(url, timeout=10, headers={
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0'
                })
                if response.status_code != 200:
                    continue

                data = response.json()
                for item in data:
                    currency = item.get('country', '').upper()
                    if currency not in FF_CURRENCIES:
                        continue

                    title = item.get('title', '')
                    impact_str = item.get('impact', '').lower()

                    if impact_str == 'high':
                        impact = EventImpact.HIGH
                    elif impact_str == 'medium':
                        impact = EventImpact.MEDIUM
                    else:
                        continue  # Skip LOW impact

                    # Parse date: format "2026-02-22T13:30:00-05:00" or similar
                    date_str = item.get('date', '')
                    event_dt = None
                    for fmt in ['%Y-%m-%dT%H:%M:%S%z', '%Y-%m-%dT%H:%M:%S']:
                        try:
                            event_dt = datetime.strptime(date_str.strip()[:19], '%Y-%m-%dT%H:%M:%S')
                            break
                        except ValueError:
                            continue

                    if not event_dt:
                        continue

                    events.append(EconomicEvent(
                        currency=currency,
                        event_name=title[:100],
                        datetime=event_dt,
                        impact=impact,
                        forecast=item.get('forecast'),
                        previous=item.get('previous'),
                        actual=item.get('actual') if item.get('actual') != '' else None,
                    ))

            except Exception as e:
                logger.debug(f"JSON calendar fetch error for {url}: {e}")
                continue

        if events:
            logger.info(f"Loaded {len(events)} events from JSON calendar API")

        return events

    def _scrape_forexfactory(self) -> List[EconomicEvent]:
        """Scrape ForexFactory calendar using session with cookies."""
        events = []

        # Full browser headers to avoid 403
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.9',
            'Accept-Encoding': 'gzip, deflate, br',
            'DNT': '1',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'Sec-Fetch-Dest': 'document',
            'Sec-Fetch-Mode': 'navigate',
            'Sec-Fetch-Site': 'none',
            'Sec-Fetch-User': '?1',
            'Cache-Control': 'max-age=0',
            'Referer': 'https://www.forexfactory.com/',
        }

        # Use session to establish cookies before scraping
        session = requests.Session()
        session.headers.update(headers)

        # Retry with exponential backoff (3 attempts: 2s, 4s, 8s)
        import time as _time
        max_retries = 3
        for attempt in range(max_retries):
            try:
                # First request to homepage to establish cookies
                if attempt == 0:
                    try:
                        session.get('https://www.forexfactory.com/', timeout=10)
                    except Exception:
                        pass  # Cookie establishment is best-effort

                response = session.get(
                    f'{self.ff_url}?week=this',
                    timeout=15,
                    allow_redirects=True
                )

                if response.status_code == 200:
                    break
                elif response.status_code == 403 and attempt < max_retries - 1:
                    wait = 2 ** (attempt + 1)
                    logger.info(f"ForexFactory 403, retrying in {wait}s (attempt {attempt + 1}/{max_retries})")
                    _time.sleep(wait)
                    continue
                else:
                    logger.warning(f"ForexFactory returned {response.status_code}")
                    return events
            except Exception as e:
                if attempt < max_retries - 1:
                    wait = 2 ** (attempt + 1)
                    logger.info(f"ForexFactory request failed: {e}, retrying in {wait}s")
                    _time.sleep(wait)
                    continue
                logger.warning(f"ForexFactory all retries failed: {e}")
                return events

        try:

            soup = BeautifulSoup(response.text, 'html.parser')

            # Find calendar table
            calendar_table = soup.find('table', class_='calendar__table')
            if not calendar_table:
                logger.warning("Could not find calendar table")
                return self._use_fallback_events()

            # Parse rows
            current_date = datetime.now().date()

            rows = calendar_table.find_all('tr', class_='calendar__row')
            for row in rows:
                try:
                    event = self._parse_event_row(row, current_date)
                    if event:
                        events.append(event)
                        # Update current date if found in row
                        date_cell = row.find('td', class_='calendar__date')
                        if date_cell:
                            parsed_date = self._parse_ff_date(date_cell.get_text(strip=True))
                            if parsed_date:
                                current_date = parsed_date
                except Exception as e:
                    continue

        except Exception as e:
            logger.error(f"ForexFactory scrape error: {e}")
            return self._use_fallback_events()

        # If no events found, use fallback
        if not events:
            events = self._use_fallback_events()

        return events

    def _parse_event_row(self, row, current_date) -> Optional[EconomicEvent]:
        """Parse a calendar row into an EconomicEvent."""
        try:
            # Get currency
            currency_cell = row.find('td', class_='calendar__currency')
            if not currency_cell:
                return None
            currency = currency_cell.get_text(strip=True).upper()

            if currency not in FF_CURRENCIES:
                return None

            # Get event name
            event_cell = row.find('td', class_='calendar__event')
            if not event_cell:
                return None
            event_name = event_cell.get_text(strip=True)

            # Get impact
            impact_cell = row.find('td', class_='calendar__impact')
            impact = self._parse_impact(impact_cell)

            # Only keep MEDIUM and HIGH impact for efficiency
            if impact == EventImpact.LOW:
                return None

            # Get time
            time_cell = row.find('td', class_='calendar__time')
            event_time = self._parse_time(time_cell, current_date)

            # Get actual/forecast/previous
            actual = self._get_cell_value(row, 'calendar__actual')
            forecast = self._get_cell_value(row, 'calendar__forecast')
            previous = self._get_cell_value(row, 'calendar__previous')

            return EconomicEvent(
                currency=currency,
                event_name=event_name,
                datetime=event_time,
                impact=impact,
                actual=actual,
                forecast=forecast,
                previous=previous
            )

        except Exception as e:
            return None

    def _parse_impact(self, cell) -> EventImpact:
        """Parse impact level from cell."""
        if not cell:
            return EventImpact.LOW

        # Check for impact icon classes
        impact_span = cell.find('span')
        if impact_span:
            classes = impact_span.get('class', [])
            if any('high' in c.lower() for c in classes):
                return EventImpact.HIGH
            elif any('medium' in c.lower() or 'orange' in c.lower() for c in classes):
                return EventImpact.MEDIUM

        # Check title attribute
        title = cell.get('title', '').lower()
        if 'high' in title:
            return EventImpact.HIGH
        elif 'medium' in title:
            return EventImpact.MEDIUM

        return EventImpact.LOW

    def _parse_time(self, cell, current_date) -> datetime:
        """Parse time from cell."""
        if not cell:
            return datetime.combine(current_date, datetime.min.time())

        time_text = cell.get_text(strip=True)

        # Handle various formats
        if not time_text or time_text.lower() in ['all day', 'tentative', '']:
            return datetime.combine(current_date, datetime.min.time())

        try:
            # Try parsing time
            for fmt in ['%I:%M%p', '%H:%M', '%I:%Mam', '%I:%Mpm']:
                try:
                    parsed = datetime.strptime(time_text.replace(' ', '').lower(), fmt.lower())
                    return datetime.combine(current_date, parsed.time())
                except:
                    continue
        except:
            pass

        return datetime.combine(current_date, datetime.min.time())

    def _parse_ff_date(self, date_text: str) -> Optional[datetime]:
        """Parse ForexFactory date format."""
        if not date_text:
            return None

        try:
            # Format: "Mon Jan 15"
            current_year = datetime.now().year
            parsed = datetime.strptime(f"{date_text} {current_year}", "%a %b %d %Y")
            return parsed.date()
        except:
            return None

    def _get_cell_value(self, row, class_name: str) -> Optional[str]:
        """Get value from a specific cell."""
        cell = row.find('td', class_=class_name)
        if cell:
            value = cell.get_text(strip=True)
            return value if value else None
        return None

    def _fetch_dailyfx_calendar(self) -> List[EconomicEvent]:
        """Fetch economic events from DailyFX RSS feed."""
        events = []

        if not HAS_FEEDPARSER:
            return events

        rss_urls = [
            'https://www.dailyfx.com/feeds/market-news',
            'https://www.dailyfx.com/feeds/forex-rates',
        ]

        for url in rss_urls:
            try:
                feed = feedparser.parse(url)

                for entry in feed.entries[:30]:
                    try:
                        title = entry.get('title', '')
                        summary = entry.get('summary', entry.get('description', ''))

                        currency = self._detect_currency_from_text(title + ' ' + summary)
                        if not currency:
                            continue

                        impact = self._detect_impact_from_text(title + ' ' + summary)

                        published = entry.get('published', '')
                        event_dt = self._parse_rss_date(published)

                        if event_dt:
                            events.append(EconomicEvent(
                                currency=currency,
                                event_name=title[:100],
                                datetime=event_dt,
                                impact=impact
                            ))
                    except Exception:
                        continue

            except Exception as e:
                logger.warning(f"DailyFX RSS fetch error: {e}")
                continue

        return events

    def _fetch_fxstreet_calendar(self) -> List[EconomicEvent]:
        """Fetch economic events from FXStreet RSS feed."""
        events = []

        if not HAS_FEEDPARSER:
            return events

        # FXStreet economic calendar RSS feeds
        rss_urls = [
            'https://www.fxstreet.com/rss/economic-calendar',
            'https://www.fxstreet.com/rss/central-banks'
        ]

        for url in rss_urls:
            try:
                feed = feedparser.parse(url)

                for entry in feed.entries[:30]:
                    try:
                        title = entry.get('title', '')
                        summary = entry.get('summary', entry.get('description', ''))

                        # Detect currency from title
                        currency = self._detect_currency_from_text(title + ' ' + summary)
                        if not currency:
                            continue

                        # Detect impact from keywords
                        impact = self._detect_impact_from_text(title + ' ' + summary)

                        # Parse date
                        published = entry.get('published', '')
                        event_dt = self._parse_rss_date(published)

                        if event_dt:
                            events.append(EconomicEvent(
                                currency=currency,
                                event_name=title[:100],
                                datetime=event_dt,
                                impact=impact
                            ))
                    except Exception:
                        continue

            except Exception as e:
                logger.warning(f"FXStreet RSS fetch error: {e}")
                continue

        return events

    def _detect_currency_from_text(self, text: str) -> Optional[str]:
        """Detect currency mentioned in text."""
        text_lower = text.lower()

        currency_keywords = {
            'USD': ['us ', 'usa', 'united states', 'fed ', 'fomc', 'powell', 'dollar', 'american'],
            'EUR': ['euro', 'ecb', 'eurozone', 'lagarde', 'germany', 'german', 'france', 'french'],
            'GBP': ['uk ', 'britain', 'british', 'boe', 'england', 'sterling', 'pound'],
            'JPY': ['japan', 'japanese', 'boj', 'yen'],
            'AUD': ['australia', 'australian', 'rba', 'aussie'],
            'CAD': ['canada', 'canadian', 'boc', 'loonie'],
            'CHF': ['swiss', 'switzerland', 'snb', 'franc'],
            'NZD': ['new zealand', 'rbnz', 'kiwi']
        }

        for currency, keywords in currency_keywords.items():
            for kw in keywords:
                if kw in text_lower:
                    return currency

        return None

    def _detect_impact_from_text(self, text: str) -> EventImpact:
        """Detect event impact level from text."""
        text_lower = text.lower()

        high_keywords = [
            'interest rate', 'rate decision', 'nfp', 'non-farm', 'payrolls',
            'gdp', 'cpi', 'inflation', 'employment change', 'unemployment',
            'fomc', 'ecb meeting', 'boe meeting', 'monetary policy'
        ]

        medium_keywords = [
            'pmi', 'retail sales', 'trade balance', 'manufacturing',
            'consumer confidence', 'housing', 'industrial production'
        ]

        for kw in high_keywords:
            if kw in text_lower:
                return EventImpact.HIGH

        for kw in medium_keywords:
            if kw in text_lower:
                return EventImpact.MEDIUM

        return EventImpact.LOW

    def _parse_rss_date(self, date_str: str) -> Optional[datetime]:
        """Parse date from RSS feed."""
        if not date_str:
            return datetime.now() + timedelta(hours=24)  # Default to tomorrow

        formats = [
            '%a, %d %b %Y %H:%M:%S %z',
            '%a, %d %b %Y %H:%M:%S GMT',
            '%Y-%m-%dT%H:%M:%SZ',
            '%Y-%m-%dT%H:%M:%S%z'
        ]

        for fmt in formats:
            try:
                return datetime.strptime(date_str.strip(), fmt).replace(tzinfo=None)
            except ValueError:
                continue

        return None

    def _use_fallback_events(self) -> List[EconomicEvent]:
        """Generate fallback events when scraping fails."""
        events = []
        now = datetime.now()

        # Common recurring events (approximate weekly schedule)
        fallback_schedule = [
            ('USD', 'Initial Jobless Claims', 4, 13, 30, EventImpact.MEDIUM),
            ('USD', 'Consumer Confidence', 2, 15, 0, EventImpact.MEDIUM),
            ('EUR', 'ECB President Speech', 3, 14, 0, EventImpact.HIGH),
            ('GBP', 'BOE Rate Decision', 4, 12, 0, EventImpact.HIGH),
            ('USD', 'Fed Chair Speech', 3, 18, 0, EventImpact.HIGH),
            ('USD', 'Non-Farm Payrolls', 4, 13, 30, EventImpact.HIGH),
            ('JPY', 'BOJ Rate Decision', 1, 3, 0, EventImpact.HIGH),
        ]

        for currency, name, weekday, hour, minute, impact in fallback_schedule:
            # Calculate next occurrence
            days_ahead = weekday - now.weekday()
            if days_ahead <= 0:
                days_ahead += 7

            event_dt = datetime.combine(
                now.date() + timedelta(days=days_ahead),
                datetime.min.time().replace(hour=hour, minute=minute)
            )

            events.append(EconomicEvent(
                currency=currency,
                event_name=name,
                datetime=event_dt,
                impact=impact
            ))

        return events

    def _organize_by_currency(self, events: List[EconomicEvent]):
        """Organize events by currency."""
        self._events_by_currency = {}

        for event in events:
            if event.currency not in self._events_by_currency:
                self._events_by_currency[event.currency] = []
            self._events_by_currency[event.currency].append(event)

        # Sort by datetime
        for currency in self._events_by_currency:
            self._events_by_currency[currency].sort(key=lambda e: e.datetime)

    def get_features(self, symbol: str) -> Dict[str, float]:
        """
        Get calendar features for a trading symbol.

        Args:
            symbol: Trading pair (e.g., 'EURUSD')

        Returns:
            Dict with calendar features
        """
        features = {
            'hours_to_high_impact_base': 168.0,  # Default: 1 week
            'hours_to_high_impact_quote': 168.0,
            'hours_to_any_event_base': 168.0,
            'hours_to_any_event_quote': 168.0,
            'high_impact_count_24h': 0,
            'event_risk_score': 0.0,
            'is_pre_event': 0.0,
            'is_post_event': 0.0
        }

        if len(symbol) < 6:
            return features

        base = symbol[:3].upper()
        quote = symbol[3:6].upper()

        # Get events for base currency
        base_events = self._events_by_currency.get(base, [])
        if base_events:
            upcoming = [e for e in base_events if e.hours_until() > 0]
            if upcoming:
                features['hours_to_any_event_base'] = upcoming[0].hours_until()

                high_impact = [e for e in upcoming if e.impact == EventImpact.HIGH]
                if high_impact:
                    features['hours_to_high_impact_base'] = high_impact[0].hours_until()

        # Get events for quote currency
        quote_events = self._events_by_currency.get(quote, [])
        if quote_events:
            upcoming = [e for e in quote_events if e.hours_until() > 0]
            if upcoming:
                features['hours_to_any_event_quote'] = upcoming[0].hours_until()

                high_impact = [e for e in upcoming if e.impact == EventImpact.HIGH]
                if high_impact:
                    features['hours_to_high_impact_quote'] = high_impact[0].hours_until()

        # Count high impact events in next 24h
        all_events = base_events + quote_events
        high_impact_24h = [
            e for e in all_events
            if e.impact == EventImpact.HIGH and 0 < e.hours_until() <= 24
        ]
        features['high_impact_count_24h'] = len(high_impact_24h)

        # Calculate event risk score (0-1)
        min_hours = min(
            features['hours_to_high_impact_base'],
            features['hours_to_high_impact_quote']
        )

        if min_hours < 1:
            features['event_risk_score'] = 1.0
            features['is_pre_event'] = 1.0
        elif min_hours < 4:
            features['event_risk_score'] = 0.8
            features['is_pre_event'] = 1.0
        elif min_hours < 12:
            features['event_risk_score'] = 0.5
        elif min_hours < 24:
            features['event_risk_score'] = 0.3
        else:
            features['event_risk_score'] = 0.1

        # Check for recent events (post-event volatility)
        recent_events = [
            e for e in all_events
            if e.impact == EventImpact.HIGH and -2 <= e.hours_until() <= 0
        ]
        if recent_events:
            features['is_post_event'] = 1.0
            features['event_risk_score'] = max(features['event_risk_score'], 0.6)

        return features

    def get_upcoming_events(self, currency: Optional[str] = None,
                           hours: float = 24,
                           impact_filter: Optional[EventImpact] = None) -> List[EconomicEvent]:
        """
        Get upcoming events.

        Args:
            currency: Filter by currency (optional)
            hours: Hours ahead to look
            impact_filter: Filter by minimum impact
        """
        events = self._events if not currency else self._events_by_currency.get(currency, [])

        upcoming = [
            e for e in events
            if e.is_upcoming(hours)
        ]

        if impact_filter:
            upcoming = [e for e in upcoming if e.impact.value >= impact_filter.value]

        return sorted(upcoming, key=lambda e: e.datetime)

    def get_next_high_impact(self, symbol: str) -> Optional[Tuple[EconomicEvent, float]]:
        """
        Get the next high-impact event for a symbol.

        Returns:
            Tuple of (event, hours_until) or None
        """
        if len(symbol) < 6:
            return None

        base = symbol[:3].upper()
        quote = symbol[3:6].upper()

        all_events = (
            self._events_by_currency.get(base, []) +
            self._events_by_currency.get(quote, [])
        )

        high_impact = [
            e for e in all_events
            if e.impact == EventImpact.HIGH and e.hours_until() > 0
        ]

        if not high_impact:
            return None

        next_event = min(high_impact, key=lambda e: e.hours_until())
        return (next_event, next_event.hours_until())

    def should_avoid_trading(self, symbol: str, hours_before: float = 1.0) -> Tuple[bool, str]:
        """
        Check if trading should be avoided due to upcoming events.

        Args:
            symbol: Trading pair
            hours_before: Hours before event to avoid

        Returns:
            Tuple of (should_avoid, reason)
        """
        next_event = self.get_next_high_impact(symbol)

        if next_event:
            event, hours = next_event
            if hours <= hours_before:
                return (
                    True,
                    f"High-impact event in {hours:.1f}h: {event.currency} {event.event_name}"
                )

        return (False, "")

    def get_calendar_summary(self) -> Dict[str, Any]:
        """Get calendar summary."""
        return {
            'total_events': len(self._events),
            'by_currency': {
                curr: len(events)
                for curr, events in self._events_by_currency.items()
            },
            'high_impact_24h': len([
                e for e in self._events
                if e.impact == EventImpact.HIGH and e.is_upcoming(24)
            ]),
            'last_update': self._stats.get('last_update')
        }

from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

JST = ZoneInfo("Asia/Tokyo")


def _nth_weekday(year: int, month: int, weekday: int, nth: int) -> date:
    """Return the nth occurrence of weekday (0=Mon..6=Sun) in given year/month."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + (nth - 1) * 7)


def _vernal_equinox_day(year: int) -> int:
    # Valid approximation for 1980-2099
    return int(20.8431 + 0.242194 * (year - 1980) - int((year - 1980) / 4))


def _autumnal_equinox_day(year: int) -> int:
    # Valid approximation for 1980-2099
    return int(23.2488 + 0.242194 * (year - 1980) - int((year - 1980) / 4))


def get_jp_public_holidays(year: int) -> set[date]:
    """Compute Japanese national holidays + substitute holidays + citizens' holidays."""
    base: set[date] = {
        date(year, 1, 1),                               # 元日
        _nth_weekday(year, 1, 0, 2),                    # 成人の日 (1月第2月曜)
        date(year, 2, 11),                              # 建国記念の日
        date(year, 2, 23),                              # 天皇誕生日
        date(year, 3, _vernal_equinox_day(year)),       # 春分の日
        date(year, 4, 29),                              # 昭和の日
        date(year, 5, 3),                               # 憲法記念日
        date(year, 5, 4),                               # みどりの日
        date(year, 5, 5),                               # こどもの日
        _nth_weekday(year, 7, 0, 3),                    # 海の日 (7月第3月曜)
        date(year, 8, 11),                              # 山の日
        _nth_weekday(year, 9, 0, 3),                    # 敬老の日 (9月第3月曜)
        date(year, 9, _autumnal_equinox_day(year)),     # 秋分の日
        _nth_weekday(year, 10, 0, 2),                   # スポーツの日 (10月第2月曜)
        date(year, 11, 3),                              # 文化の日
        date(year, 11, 23),                             # 勤労感謝の日
    }

    holidays = set(base)

    # Substitute holidays (振替休日): if a national holiday falls on Sunday,
    # the next non-holiday weekday becomes a holiday.
    for h in sorted(base):
        if h.weekday() == 6:  # Sunday
            sub = h + timedelta(days=1)
            while sub in holidays:
                sub += timedelta(days=1)
            holidays.add(sub)

    # Citizens' holiday (国民の休日): a weekday sandwiched between two national holidays
    for h in sorted(base):
        mid = h + timedelta(days=1)
        nxt = h + timedelta(days=2)
        if nxt in base and mid not in holidays and mid.weekday() < 5:
            holidays.add(mid)

    return holidays


def is_tse_trading_day(target: date | datetime | str | None = None) -> tuple[bool, str]:
    """Return `(is_trading_day, reason)` for Tokyo Stock Exchange in JST.

    Blocks weekends (Sat/Sun), year-end/new-year closures (Dec 31 - Jan 3),
    and all Japanese national/substitute/citizens' holidays.
    """
    if target is None:
        d = datetime.now(JST).date()
    elif isinstance(target, str):
        d = date.fromisoformat(target[:10])
    elif isinstance(target, datetime):
        d = target.astimezone(JST).date() if target.tzinfo else target.date()
    else:
        d = target

    if d.weekday() >= 5:
        return False, "weekend"
    if (d.month == 12 and d.day == 31) or (d.month == 1 and d.day in (1, 2, 3)):
        return False, "tse_new_year_closure"
    if d in get_jp_public_holidays(d.year):
        return False, "jp_public_holiday"
    return True, "trading_day"

"""Indian Standard Time helpers. Streamlit Cloud servers run in UTC, so never use naive now()."""
import datetime as dt

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def now():
    return dt.datetime.now(IST)


def today():
    return now().date()


def market_open(t=None):
    t = t or now()
    return t.weekday() < 5 and dt.time(9, 15) <= t.time() <= dt.time(15, 30)

"""Generate fictional music-streaming data; no credentials or external data."""
import numpy as np
import pandas as pd
from scipy.special import expit


def make_demo(seed=42):
    rng = np.random.default_rng(seed)
    n = 3200
    premium = rng.random(n) < .29
    test = rng.random(n) < .5
    engagement = rng.normal(size=n)
    sessions = rng.poisson(np.exp(1.9 + .22 * premium + .15 * test + .32 * engagement))
    skip = np.clip(.40 - .06 * engagement + rng.normal(0, .10, n), .01, .99)
    playlists = rng.poisson(np.exp(1.2 + .23 * engagement))
    minutes = np.rint(np.clip(390 + 23 * sessions + 80 * premium + 44 * test
                     + 25 * engagement + rng.normal(0, 95, n), 50, 1300)).astype(int)
    converted = rng.random(n) < expit(-2.3 + .31 * test + .57 * engagement + .04 * sessions)
    downloads = rng.poisson(1.5 + 11 * premium + .2 * sessions).astype(float)
    downloads[rng.choice(n, 45, replace=False)] = np.nan
    users = pd.DataFrame({
        "user_id": [f"demo-{i:04d}" for i in range(n)],
        "starting_subscription": np.where(premium, "Premium", "Free"),
        "premium_converted": (premium | converted).astype(int),
        "ab_test_variant": np.where(test, "Test", "Control"),
        "city_tier": rng.choice(["Metro", "Tier 2", "Tier 3"], n),
        "device_type": rng.choice(["Mobile", "Desktop", "Tablet"], n),
        "gender": rng.choice(["Female", "Male", "Not specified"], n),
        "age": rng.integers(18, 66, n),
        "podcast_listener": rng.binomial(1, .36, n),
        "monthly_minutes": minutes,
        "weekly_sessions": sessions,
        "skip_rate": skip,
        "playlists_followed": playlists,
        "playlists_created": rng.poisson(1.6 + .08 * sessions),
        "offline_downloads": downloads,
        "ad_interactions_per_week": np.where(premium, 0, rng.poisson(7, n)),
    })
    dates = pd.date_range("2026-01-01", periods=120, freq="D")
    k = np.arange(len(dates))
    post = dates >= "2026-03-02"
    weekend = dates.dayofweek >= 5
    active = np.round(78000 + 80*k + 5400*weekend + 4000*post + rng.normal(0, 1900, len(k))).astype(int)
    per_user = 29 + .012*k + 1.3*weekend + 2.2*post + rng.normal(0, .6, len(k))
    total = np.round(active * per_user).astype(int)
    daily = pd.DataFrame({"date": dates, "total_minutes_streamed": total,
                          "active_users": active, "avg_minutes_per_active_user": total / active})
    return users, daily

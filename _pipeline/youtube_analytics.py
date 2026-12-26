"""
youtube_analytics.py -- pull per-video performance stats from the YouTube
Analytics API for the WHOLE channel (not just videos this project's own
index.json happens to have a recorded id for -- some early uploads have
no local join key at all, since not every index.json entry records a
youtube_video_id), cache
the result locally, and correlate performance against this pipeline's own
per-video style data.

Style correlation is sourced entirely from index.json's own "workflow"
field -- NOT from spec_NNN.json (those don't persist after a
video is rendered/uploaded, so reading them here
would silently produce empty correlation). index.json also never records
"tags", so there is no tag-based correlation, only workflow.

This is a MANUAL-PULL feature end to end: nothing in this module runs on a
schedule or import side effect. fetch_channel_analytics() is only ever
called from the web UI's "Refresh" button handler. Once pulled, the cache
file is the only thing the GUI reads on normal page loads -- see
load_cache()/save_cache().

Uses the same OAuth token as upload_dream.py (get_authenticated_service),
just with the additional yt-analytics.readonly scope added to that module's
SCOPES list. Adding a scope to that list forces a
one-time browser re-consent for each project -- expected, not a bug (see
upload_dream.SCOPES's own comment).
"""
import json
import re
import time
from datetime import datetime, timedelta, timezone

import upload_dream
import dream_step as ds
from googleapiclient.discovery import build

# YouTube Analytics API doesn't have real data before the platform existed;
# an arbitrary far-past floor is simpler and cheaper than looking up each
# video's actual publish date just to build a startDate.
_EARLIEST_POSSIBLE_DATE = "2005-01-01"

# reports().query()'s video==... filter caps out well under this in
# practice, but 200 is the documented ceiling for a single call.
_VIDEO_FILTER_BATCH = 200
# videos().list(id=...) (Data API v3) caps at 50 ids per call.
_VIDEO_LIST_BATCH = 50

# engagedViews is YouTube's "Stayed to watch" count: Shorts views that went
# past the first few seconds. engagedViews / views is the stay rate, the one
# figure this channel is judged by, so it is asked for first. dislikes and
# engagedViews are each dropped and retried when an account's API refuses
# them, rather than failing the whole refresh over one optional metric.
_BASE_METRICS = "views,likes,comments,averageViewPercentage,estimatedMinutesWatched,subscribersGained"
ANALYTICS_METRIC_SETS = (
    _BASE_METRICS + ",engagedViews,dislikes",
    _BASE_METRICS + ",engagedViews",
    _BASE_METRICS,
)
# Kept for anything that still imports the old names.
ANALYTICS_METRICS = ANALYTICS_METRIC_SETS[0]
ANALYTICS_METRICS_NO_DISLIKES = ANALYTICS_METRIC_SETS[1]

# Same-age comparison windows: a Tale is compared on its first 7 and first
# 30 days, so a week-old Tale is not ranked against one that has had months.
# A window only counts once YouTube's reporting has caught up past its end
# (the reporting feed lags up to 3 days), so a half-reported week never
# reads as a weak one.
EARLY_WINDOWS = (7, 30)
_REPORTING_LAG_DAYS = 3


def _chunks(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def get_analytics_service(youtube_dir, expected_channel_handle=None):
    """Returns (youtube_v3_client, youtube_analytics_v2_client), both built
    from the same authenticated credentials -- see
    upload_dream.get_authenticated_service's own docstring for how the
    token is resolved/verified/persisted; this just asks it to also hand
    back the raw creds so a second discovery client can be built from them."""
    v3_client, creds = upload_dream.get_authenticated_service(
        youtube_dir, expected_channel_handle, return_creds=True)
    analytics_client = build("youtubeAnalytics", "v2", credentials=creds)
    return v3_client, analytics_client


def _query_analytics_rows(analytics_client, video_ids):
    """One reports().query() call per <=200-id batch, dimensions=video, for
    this channel's whole lifetime -- a single lifetime-to-date snapshot per
    video, not a day-by-day series (that's what "which styles performed
    well" actually needs, and it keeps quota cost to one call per batch
    instead of one per video)."""
    today = datetime.now(timezone.utc).date().isoformat()
    rows_by_id = {}
    for batch in _chunks(video_ids, _VIDEO_FILTER_BATCH):
        video_filter = "video==" + ",".join(batch)
        result = None
        for i, metrics in enumerate(ANALYTICS_METRIC_SETS):
            try:
                result = analytics_client.reports().query(
                    ids="channel==MINE",
                    startDate=_EARLIEST_POSSIBLE_DATE,
                    endDate=today,
                    metrics=metrics,
                    dimensions="video",
                    filters=video_filter,
                    sort="-views",
                ).execute()
                break
            except Exception as e:
                text = str(e).lower()
                last = i == len(ANALYTICS_METRIC_SETS) - 1
                if last or ("dislikes" not in text and "engagedviews" not in text):
                    raise
        headers = [h["name"] for h in result.get("columnHeaders", [])]
        for row in result.get("rows", []):
            values = dict(zip(headers, row))
            vid = values.get("video")
            if not vid:
                continue
            rows_by_id[vid] = values
    return rows_by_id


# Re-fetched every Refresh even though already cached -- YouTube Analytics
# numbers for very recent days are provisional and can still revise for a
# couple days after, confirmed standard behavior of this API (not unique
# to this pipeline).
_TREND_REFETCH_TAIL_DAYS = 3


def _query_daily_trend(analytics_client, start_date, end_date):
    """Channel-WIDE (no video filter) day-dimensioned query -- one row per
    calendar day, real per-day numbers straight from YouTube (not
    synthesized by diffing snapshots across separate manual Refresh
    clicks, which would only show trend points on days the user happened
    to click Refresh). Cheap: one call, no per-video batching needed since
    there's no video filter here at all."""
    result = analytics_client.reports().query(
        ids="channel==MINE",
        startDate=start_date.isoformat(),
        endDate=end_date.isoformat(),
        metrics="views,likes,comments,subscribersGained",
        dimensions="day",
        sort="day",
    ).execute()
    headers = [h["name"] for h in result.get("columnHeaders", [])]
    trend = []
    for row in result.get("rows", []):
        values = dict(zip(headers, row))
        trend.append({
            "date": values.get("day"),
            "views": int(values.get("views", 0) or 0),
            "likes": int(values.get("likes", 0) or 0),
            "comments": int(values.get("comments", 0) or 0),
            "subscribers_gained": int(values.get("subscribersGained", 0) or 0),
        })
    return trend


def merge_daily_trend(existing, fresh):
    """fresh rows win on any overlapping date (they're either newly
    fetched real days, or a re-fetched revision of a recent provisional
    day -- see _TREND_REFETCH_TAIL_DAYS). Returns a new list sorted by
    date, deduped."""
    by_date = {row["date"]: row for row in existing}
    for row in fresh:
        by_date[row["date"]] = row
    return [by_date[d] for d in sorted(by_date)]


def _fetch_video_snippets(v3_client, video_ids):
    """title/publishedAt (snippet), privacyStatus/publishAt (status) and
    the LIVE view/like/comment counters (statistics) per video, via the
    Data API -- the Analytics API's own rows are just numbers keyed by
    video id, nothing human-readable or status-aware, and they LAG: the
    Analytics API is a reporting system whose rows for the last 1-3 days
    are missing or partial, so a video published today shows 0 views
    there while YouTube Studio already shows real numbers. "statistics"
    is that same live counter Studio shows (updated within minutes), and
    it rides along on the call this function already makes -- no extra
    request or quota. "status" is what distinguishes a genuinely
    published video from one still scheduled/private -- worth surfacing
    since a scheduled video sitting at 0 views looks identical to a
    published one still waiting on YouTube's own reporting lag otherwise."""
    snippets = {}
    for batch in _chunks(video_ids, _VIDEO_LIST_BATCH):
        result = v3_client.videos().list(part="snippet,status,statistics,contentDetails", id=",".join(batch)).execute()
        for item in result.get("items", []):
            merged = dict(item.get("snippet", {}))
            status = item.get("status", {})
            merged["seconds"] = _iso_seconds((item.get("contentDetails") or {}).get("duration"))
            merged["privacy_status"] = status.get("privacyStatus")
            merged["scheduled_publish_at"] = status.get("publishAt")
            stats = item.get("statistics") or {}
            # None (not 0) when YouTube omits a counter, so the caller can
            # tell "no live figure" from "genuinely zero".
            for key, field in (("live_views", "viewCount"), ("live_likes", "likeCount"),
                               ("live_comments", "commentCount")):
                merged[key] = int(stats[field]) if stats.get(field) is not None else None
            snippets[item["id"]] = merged
    return snippets


TOP_PERIODS = {"month": 30, "year": 365, "any": None}
TOP_LENGTHS = ("short", "medium", "long", "any")     # YouTube's own: under 4 minutes, 4 to 20, over 20


def _iso_seconds(duration):
    """"PT1H2M3S" -> 3723, None when YouTube gives none (a live stream)."""
    m = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", duration or "")
    if not m or not any(m.groups()):
        return None
    d, h, mi, s = (int(x or 0) for x in m.groups())
    return ((d * 24 + h) * 60 + mi) * 60 + s


def top_videos(v3_client, words="", period="year", length="any", category_id=None, n=25):
    """The most watched videos on YouTube for some words, most views first.

    Asked only when someone presses Search, and never saved: YouTube wants
    data like this gone or refreshed after 30 days, and the user chose not
    to keep it at all. No score of our own is worked out from it either
    (YouTube's policy on derived metrics). One of the 100 searches a day."""
    words = " ".join(str(words or "").split())[:200]
    if not words and not category_id:
        raise ValueError("Type what to look for.")
    ask = {"part": "id", "type": "video", "order": "viewCount", "maxResults": n}
    if words:
        ask["q"] = words
    if category_id:
        ask["videoCategoryId"] = str(category_id)
    if length in TOP_LENGTHS and length != "any":
        ask["videoDuration"] = length
    days = TOP_PERIODS.get(period)
    if days:
        ask["publishedAfter"] = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    found = v3_client.search().list(**ask).execute()
    ids = [i["id"]["videoId"] for i in found.get("items", []) if (i.get("id") or {}).get("videoId")]
    if not ids:
        return []
    details = v3_client.videos().list(part="snippet,statistics,contentDetails", id=",".join(ids)).execute()
    out = []
    for item in details.get("items", []):
        snippet, stats = item.get("snippet") or {}, item.get("statistics") or {}
        number = lambda key: int(stats[key]) if stats.get(key) is not None else None    # hidden is not zero
        out.append({"video_id": item["id"], "url": f"https://youtu.be/{item['id']}", "title": snippet.get("title") or "",
                    "thumbnail": ((snippet.get("thumbnails") or {}).get("medium") or {}).get("url"),
                    "channel": snippet.get("channelTitle") or "", "published_at": snippet.get("publishedAt"),
                    "seconds": _iso_seconds((item.get("contentDetails") or {}).get("duration")),
                    "views": number("viewCount"), "likes": number("likeCount"), "comments": number("commentCount")})
    return sorted(out, key=lambda v: -(v["views"] or 0))


def list_all_channel_video_ids(v3_client):
    """Every public/unlisted/private video on the authenticated channel --
    NOT limited to whatever this project's own index.json happens to have a
    recorded youtube_video_id for (not every index.json entry
    records that field, so early uploads have no local join key). Goes straight to
    the channel's own "uploads" playlist (every channel has exactly one,
    auto-created by YouTube) and pages through it -- this is the standard
    way to enumerate a channel's own uploads via the Data API, there's no
    "videos.list mine=true" equivalent."""
    channel = v3_client.channels().list(part="contentDetails", mine=True).execute()
    items = channel.get("items") or []
    if not items:
        return []
    uploads_playlist_id = items[0]["contentDetails"]["relatedPlaylists"]["uploads"]
    # De-duplicated, order-preserving: playlistItems paging can hand the
    # same videoId back on two consecutive pages (confirmed 2026-09-04 on
    # a 100-video uploads playlist: 3 ids repeated across the page
    # boundary), and a duplicate here becomes a video counted twice in
    # every total, leaderboard and average downstream.
    video_ids = []
    seen = set()
    page_token = None
    while True:
        result = v3_client.playlistItems().list(
            part="contentDetails", playlistId=uploads_playlist_id,
            maxResults=50, pageToken=page_token,
        ).execute()
        for item in result.get("items", []):
            vid = item["contentDetails"]["videoId"]
            if vid not in seen:
                seen.add(vid)
                video_ids.append(vid)
        page_token = result.get("nextPageToken")
        if not page_token:
            break
    return video_ids


def fetch_daily_trend(youtube_dir, existing_trend, expected_channel_handle=None):
    """Real day-by-day channel totals, straight from the Analytics API's
    own day dimension -- not something reverse-engineered by diffing
    separate Refresh clicks over time (which would only ever have data
    points on days the human happened to click Refresh).

    Incremental: with no existing_trend (first-ever pull, or an older
    cache that predates this feature), fetches this CALENDAR YEAR to date
    (Jan 1 through today) -- a plain
    Refresh with no explicit date range "will pull missing data for the
    current year", not an arbitrary trailing-365-day window. Anything
    further back is the explicit date-range picker's job (see
    ensure_daily_trend_range), not this function's. Otherwise only
    fetches from (last cached date minus a short re-fetch tail, since very
    recent days are provisional and can still revise -- see
    _TREND_REFETCH_TAIL_DAYS) through today, then merge_daily_trend folds
    that into what's already cached -- a Refresh after the first one is a
    small query, not a fresh pull every time. Builds its own service call
    rather than reusing fetch_channel_analytics's, since this needs no
    video-id enumeration at all (channel-wide query, no video filter)."""
    today = datetime.now(timezone.utc).date()
    if existing_trend:
        last_cached = datetime.strptime(max(row["date"] for row in existing_trend), "%Y-%m-%d").date()
        start = min(last_cached - timedelta(days=_TREND_REFETCH_TAIL_DAYS - 1), today)
    else:
        start = today.replace(month=1, day=1)
    _v3_client, analytics_client = get_analytics_service(youtube_dir, expected_channel_handle)
    fresh = _query_daily_trend(analytics_client, start, today)
    return merge_daily_trend(existing_trend or [], fresh)


def ensure_daily_trend_range(youtube_dir, existing_trend, start_date, end_date, expected_channel_handle=None):
    """Explicit "get data for this period" action -- the human picks a
    date range (via the trend chart's own period pickers) and this fetches
    ONLY whatever calendar days in [start_date, end_date] aren't already
    cached, grouped into contiguous gaps to keep the API call count down
    (one call per gap, not one per missing day). The most recent
    _TREND_REFETCH_TAIL_DAYS days of the requested range are always
    re-fetched even if already cached, since YouTube's own numbers there
    are still provisional and can revise. start_date/end_date are
    date objects."""
    existing_dates = {row["date"] for row in (existing_trend or [])}
    today = datetime.now(timezone.utc).date()
    tail_start = max(start_date, min(end_date, today) - timedelta(days=_TREND_REFETCH_TAIL_DAYS - 1))
    gaps = []
    gap_start = None
    d = start_date
    while d <= end_date:
        need = d.isoformat() not in existing_dates or d >= tail_start
        if need and gap_start is None:
            gap_start = d
        elif not need and gap_start is not None:
            gaps.append((gap_start, d - timedelta(days=1)))
            gap_start = None
        d += timedelta(days=1)
    if gap_start is not None:
        gaps.append((gap_start, end_date))
    if not gaps:
        return existing_trend or []
    _v3_client, analytics_client = get_analytics_service(youtube_dir, expected_channel_handle)
    merged = existing_trend or []
    for gap_start, gap_end in gaps:
        fresh = _query_daily_trend(analytics_client, gap_start, gap_end)
        merged = merge_daily_trend(merged, fresh)
    return merged


def fetch_channel_analytics(youtube_dir, expected_channel_handle=None, previous_videos=None):
    """The only function in this module that touches the network. Pulls
    stats for EVERY video on the channel (see list_all_channel_video_ids),
    not just ones this project's own records already know about. Returns a
    list of per-video dicts (see the cache schema in load_cache's caller,
    web_ui.h_youtube_analytics_refresh) -- does NOT write the cache itself,
    the caller decides what else (correlation, preserved ai_review) goes
    into the file alongside this."""
    v3_client, analytics_client = get_analytics_service(youtube_dir, expected_channel_handle)
    video_ids = list_all_channel_video_ids(v3_client)
    if not video_ids:
        return []
    rows_by_id = _query_analytics_rows(analytics_client, video_ids)
    snippets = _fetch_video_snippets(v3_client, video_ids)

    # ONE rule for the headline numbers, applied per video, never blended:
    # "views"/"likes"/"comments" are the Data API's live lifetime counters
    # (the same figures YouTube Studio shows, current to within minutes),
    # so a video published today counts today. The Analytics API's own
    # views/likes/comments for the same video are kept as *_reported --
    # a lagging (1-3 day) reporting figure, useful only to see how far
    # behind reporting is. The two are never added or averaged together;
    # counts_source says which one the headline numbers came from (a
    # video the Data API returned no counter for falls back to reported,
    # whole-video, so a single video is always one source or the other).
    # Retention/watch-time/subscriber metrics exist ONLY in the Analytics
    # API, so those stay reporting figures and lag accordingly.
    videos = []
    for vid in video_ids:
        row = rows_by_id.get(vid, {})
        views_reported = int(row.get("views", 0) or 0)
        likes_reported = int(row.get("likes", 0) or 0)
        comments_reported = int(row.get("comments", 0) or 0)
        dislikes = row.get("dislikes")
        snippet = snippets.get(vid, {})
        live_ok = snippet.get("live_views") is not None
        if live_ok:
            views = snippet["live_views"]
            likes = snippet["live_likes"] if snippet.get("live_likes") is not None else likes_reported
            comments = snippet["live_comments"] if snippet.get("live_comments") is not None else comments_reported
        else:
            views, likes, comments = views_reported, likes_reported, comments_reported
        videos.append({
            "video_id": vid,
            "title": snippet.get("title", ""),
            "published_at": snippet.get("publishedAt"),
            "seconds": snippet.get("seconds"),
            "privacy_status": snippet.get("privacy_status"),
            "scheduled_publish_at": snippet.get("scheduled_publish_at"),
            "views": views,
            "likes": likes,
            "comments": comments,
            "counts_source": "live" if live_ok else "reported",
            "views_reported": views_reported,
            "likes_reported": likes_reported,
            "comments_reported": comments_reported,
            "dislikes": int(dislikes) if dislikes is not None else None,
            "engaged_views": int(row["engagedViews"]) if row.get("engagedViews") is not None else None,
            "stay_rate": stay_rate(row.get("engagedViews"), views_reported),
            "avg_view_percentage": float(row.get("averageViewPercentage", 0) or 0),
            "estimated_minutes_watched": float(row.get("estimatedMinutesWatched", 0) or 0),
            "subscribers_gained": int(row.get("subscribersGained", 0) or 0),
            "engagement_rate": (likes / views) if views else 0.0,
            # Straight from YouTube's own snippet, not a local file -- this
            # is literally what upload_dream.py wrote as this video's tags
            # at upload time (spec["tags"]), and it's channel-wide/durable
            # (no dependency on the local render folder or spec_NNN.json
            # still existing, confirmed neither does for older uploads).
            "tags": snippet.get("tags") or [],
        })
    fetch_early_figures(analytics_client, videos, previous_videos or [])
    return videos


def stay_rate(engaged, views):
    """engagedViews / views, both from the reporting feed so the two halves
    lag alike. None when YouTube gave no engagedViews or there are no views
    yet: an unknown stay rate must not read as 0%."""
    if engaged is None or not views:
        return None
    return round(int(engaged) / int(views), 4)


def _to_date(value):
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value)[:10]).date()
    except ValueError:
        return None


def early_window_figures(day_rows, published, today):
    """Pure: views and engagedViews over a video's first N days, for each N
    in EARLY_WINDOWS. day_rows are {"day","views","engagedViews"} from a
    day-dimension report starting on the publish day. A window is left out
    until the reporting feed covers its last day, so every figure kept here
    is final and comparable with every other video's."""
    out = {}
    if not published:
        return out
    reported_through = today - timedelta(days=_REPORTING_LAG_DAYS)
    for n in EARLY_WINDOWS:
        last_day = published + timedelta(days=n - 1)
        if last_day > reported_through:
            continue
        views = engaged = 0
        has_engaged = False
        for r in day_rows:
            d = _to_date(r.get("day"))
            if d is None or d < published or d > last_day:
                continue
            views += int(r.get("views") or 0)
            if r.get("engagedViews") is not None:
                has_engaged = True
                engaged += int(r.get("engagedViews") or 0)
        out[f"views_d{n}"] = views
        out[f"stay_d{n}"] = stay_rate(engaged, views) if has_engaged else None
    # Running total of views on each day since upload, for the same-age
    # chart: day 1 is the upload day. Only days the feed has finished with,
    # so a curve never dips when a late day's figures come in.
    per_day = {}
    for r in day_rows:
        d = _to_date(r.get("day"))
        if d is not None and d >= published:
            per_day[(d - published).days] = int(r.get("views") or 0)
    days = min(max(EARLY_WINDOWS), (reported_through - published).days + 1)
    total, curve = 0, []
    for i in range(max(days, 0)):
        total += per_day.get(i, 0)
        curve.append(total)
    out["views_curve"] = curve
    return out


def _query_early_days(analytics_client, video_id, published, today):
    end = min(published + timedelta(days=max(EARLY_WINDOWS) - 1), today)
    rows = []
    for metrics in ("views,engagedViews", "views"):
        try:
            result = analytics_client.reports().query(
                ids="channel==MINE", startDate=published.isoformat(), endDate=end.isoformat(),
                metrics=metrics, dimensions="day", filters=f"video=={video_id}", sort="day",
            ).execute()
        except Exception as e:
            if metrics != "views" and "engagedviews" in str(e).lower():
                continue
            raise
        headers = [h["name"] for h in result.get("columnHeaders", [])]
        rows = [dict(zip(headers, r)) for r in result.get("rows", [])]
        break
    return rows


def fetch_early_figures(analytics_client, videos, previous_videos, today=None):
    """Adds views_d7/stay_d7/views_d30/stay_d30 to each public video, in
    place. One small day-by-day query per video, and only while a window is
    still open: once both windows are final they are copied from the last
    Refresh's cache and never asked for again, so a channel of a few hundred
    Tales costs a few calls per Refresh, not hundreds."""
    today = today or datetime.now(timezone.utc).date()
    previous = {v.get("video_id"): v for v in previous_videos or []}
    keys = [f"{k}_d{n}" for n in EARLY_WINDOWS for k in ("views", "stay")]
    for v in videos:
        if v.get("privacy_status") not in (None, "public"):
            continue
        published = _to_date(v.get("published_at"))
        if not published:
            continue
        old = previous.get(v["video_id"]) or {}
        if old.get("early_final") and all(k in old for k in keys + ["views_curve"]):
            v.update({k: old[k] for k in keys + ["views_curve"]}, early_final=True)
            continue
        rows = _query_early_days(analytics_client, v["video_id"], published, today)
        v.update(early_window_figures(rows, published, today))
        v["early_final"] = all(f"views_d{n}" in v for n in EARLY_WINDOWS)


def _median_or_none(values):
    values = [x for x in values if x is not None]
    if not values:
        return None
    m = _median(values)
    return round(m, 4) if isinstance(m, float) else m


# Fewer public videos than this in a group is an anecdote, not a finding
# (the channel's own rule): such groups are still listed, but marked and
# sorted after the ones that can be compared.
MIN_GROUP_SIZE = 5
# Below this many views a stay rate swings on a handful of people: a Tale
# with 12 views and 9 who stayed reads 75%. Stay-rate medians leave such
# Tales out (the page's NUMBERS_FEW_VIEWS is the same number).
STAY_MIN_VIEWS = 30
# A tag on (nearly) every video, like the credit tag, cannot tell one
# video from another, so it is left out of the tag table.
_UBIQUITOUS_TAG_SHARE = 0.9


def tale_number_for(video, video_id_to_number):
    n = video_id_to_number.get(video.get("video_id"))
    if n is not None:
        return n
    m = re.search(r"#(\d+)", video.get("title") or "")
    return int(m.group(1)) if m else None


def build_numbers_summary(videos, video_id_to_number, video_id_to_workflow, today=None):
    """Pure: what the Numbers page shows, from the cached videos. Public
    videos only (scheduled and private ones would drag every median toward
    0), medians rather than means (a few videos take most of the views), and
    every figure carries the count of videos behind it."""
    today = today or datetime.now(timezone.utc).date()
    public = [v for v in videos or [] if v.get("privacy_status") in (None, "public")]
    tales = []
    for v in public:
        published = _to_date(v.get("published_at"))
        tales.append({
            "video_id": v.get("video_id"),
            "number": tale_number_for(v, video_id_to_number),
            "title": v.get("title") or "",
            "published": published.isoformat() if published else None,
            "age_days": (today - published).days if published else None,
            "views": v.get("views") or 0,
            "likes": v.get("likes") or 0,
            "comments": v.get("comments") or 0,
            "stay_rate": v.get("stay_rate"),
            **{f"{k}_d{n}": v.get(f"{k}_d{n}") for n in EARLY_WINDOWS for k in ("views", "stay")},
            "views_curve": v.get("views_curve") or [],
        })

    def stats(rows):
        out = {"count": len(rows)}
        for key in ("views", "stay_rate") + tuple(f"views_d{n}" for n in EARLY_WINDOWS):
            vals = [r[key] for r in rows if r.get(key) is not None
                    and (key != "stay_rate" or (r.get("views") or 0) >= STAY_MIN_VIEWS)]
            out[key] = _median_or_none(vals)
            out[key + "_count"] = len(vals)
        out["enough"] = len(rows) >= MIN_GROUP_SIZE
        # A group's stay rate from fewer than MIN_GROUP_SIZE trustworthy
        # Tales is an anecdote, whatever the group's size.
        out["stay_enough"] = out["stay_rate_count"] >= MIN_GROUP_SIZE
        return out

    def groups(key_of):
        buckets = {}
        for t, v in zip(tales, public):
            for k in key_of(v):
                buckets.setdefault(k, []).append(t)
        out = [{"name": k, **stats(rows)} for k, rows in buckets.items()]

        def order(g):
            stay = g["stay_rate"] if g["stay_enough"] else None
            return (not g["enough"], stay is None, -(stay or 0), -(g["views"] or 0))
        return sorted(out, key=order)

    tag_counts = {}
    for v in public:
        for t in {t.strip().lower() for t in v.get("tags") or [] if t.strip()}:
            tag_counts[t] = tag_counts.get(t, 0) + 1
    common = {t for t, c in tag_counts.items()
              if len(public) >= MIN_GROUP_SIZE and c >= _UBIQUITOUS_TAG_SHARE * len(public)}

    def tags_of(v):
        return sorted({t.strip().lower() for t in v.get("tags") or [] if t.strip()} - common)

    def workflow_of(v):
        w = video_id_to_workflow.get(v.get("video_id"))
        return [w] if w else []

    return {
        "headline": stats(tales),
        "tales": tales,
        "by_workflow": groups(workflow_of),
        "by_tag": groups(tags_of)[:20],
        "left_out_tags": sorted(common),
        "min_group_size": MIN_GROUP_SIZE,
        "stay_min_views": STAY_MIN_VIEWS,
        "windows": list(EARLY_WINDOWS),
    }


def build_style_correlation(cache_videos, video_id_to_workflow):
    """Pure function, no network -- buckets performance by workflow (from
    index.json, the only place this pipeline's own rendering-style choice
    is recorded -- YouTube has no concept of it) and by tag (straight off
    each video's own YouTube snippet -- see fetch_channel_analytics).
    video_id_to_workflow is built by the caller from index.json entries
    (video_id -> workflow); tags come from cache_videos itself, no extra
    lookup needed. Returns averages per bucket, not sums -- a style with
    more videos shouldn't look "better" just from volume."""
    by_workflow = {}
    by_tag = {}

    def _bucket(store, key, video):
        b = store.setdefault(key, {"video_count": 0, "_views": 0, "_likes": 0, "_eng": 0.0})
        b["video_count"] += 1
        b["_views"] += video["views"]
        b["_likes"] += video["likes"]
        b["_eng"] += video["engagement_rate"]

    for video in cache_videos:
        workflow = video_id_to_workflow.get(video["video_id"])
        if workflow:
            _bucket(by_workflow, workflow, video)
        for tag in video.get("tags") or []:
            tag = tag.strip()
            if tag:
                _bucket(by_tag, tag, video)

    def _finalize(store, key_name):
        out = []
        for key, b in store.items():
            n = b["video_count"]
            out.append({
                key_name: key,
                "video_count": n,
                "avg_views": round(b["_views"] / n, 1),
                "avg_likes": round(b["_likes"] / n, 1),
                "avg_engagement_rate": round(b["_eng"] / n, 4),
            })
        out.sort(key=lambda r: r["avg_views"], reverse=True)
        return out

    return {
        "by_workflow": _finalize(by_workflow, "workflow"),
        "by_tag": _finalize(by_tag, "tag")[:20],
    }


def summary_from_index(cache, index):
    """The Numbers page's summary for any project, from its cache and its
    own index.json (so another project's can be built too, not only the
    one currently open)."""
    to_number = {e["youtube_video_id"]: e.get("number") for e in index if e.get("youtube_video_id")}
    to_workflow = {e["youtube_video_id"]: e["workflow"]
                   for e in index if e.get("youtube_video_id") and e.get("workflow")}
    return build_numbers_summary(cache.get("videos") or [], to_number, to_workflow)


BEST_VIDEOS = 8
# What "best" means, chosen per project on Numbers (the AI review card):
# stay rate (of those who saw it, how many kept watching), reach (views
# in the first 7 days, so every video is compared at the same age) or
# both lists side by side. Never lifetime views: they favour the oldest
# videos and the few that went viral.
JUDGE_BY = ("stay", "reach", "both")
DEFAULT_JUDGE_BY = "both"


def _by_reach(tales, n):
    ranked = sorted(tales, key=lambda t: (t.get("views_d7") is not None, t.get("views_d7") or 0,
                                          t.get("views") or 0), reverse=True)
    return {"ranked_by": "views_d7", "videos": ranked[:n]}


def best_lists(summary, judge_by=DEFAULT_JUDGE_BY, n=BEST_VIDEOS):
    """The channel's best videos, picked one way for the AI review, Add
    ideas and script writing alike: a list of {"ranked_by", "videos"}.
    Stay rate counts only videos with STAY_MIN_VIEWS or more views, the
    Numbers page's own rule; with fewer than MIN_GROUP_SIZE of those
    there is no stay list to trust, and only the reach list is given."""
    tales = summary.get("tales") or []
    trusted = [t for t in tales if t.get("stay_rate") is not None
               and (t.get("views") or 0) >= STAY_MIN_VIEWS]
    lists = []
    if judge_by in ("stay", "both") and len(trusted) >= MIN_GROUP_SIZE:
        ranked = sorted(trusted, key=lambda t: (t["stay_rate"], t.get("views_d7") or 0), reverse=True)
        lists.append({"ranked_by": "stay_rate", "videos": ranked[:n]})
    if judge_by in ("reach", "both") or not lists:
        lists.append(_by_reach(tales, n))
    keep = ("video_id", "number", "title", "stay_rate", "views", "views_d7", "age_days")
    return [{"ranked_by": lst["ranked_by"], "videos": [{k: t.get(k) for k in keep} for t in lst["videos"]]}
            for lst in lists]


def review_is_current(cache, judge_by=DEFAULT_JUDGE_BY):
    """Whether the saved AI review was made from the numbers as they are
    now (after the last Refresh) and judged them the way the project now
    asks. Both times are the same local "%Y-%m-%dT%H:%M:%S" form, so they
    compare as text."""
    review = cache.get("ai_review") or {}
    return bool(review.get("generated_at") and cache.get("fetched_at")
                and review["generated_at"] >= cache["fetched_at"]
                and review.get("judged_by") == judge_by)


def performance_brief(cache, summary, n=BEST_VIDEOS, judge_by=DEFAULT_JUDGE_BY):
    """What a request that uses performance trends is told about one
    project: the Numbers page's own figures and its saved AI review, so
    ideas and scripts follow the same findings the user reads there, and
    no new AI call is needed to get them."""
    review = cache.get("ai_review")

    def counted(groups):
        return [g for g in (groups or []) if g.get("enough")][:5]
    return {
        "numbers_refreshed": cache.get("fetched_at"),
        "judged_by": judge_by,
        "stay_min_views": STAY_MIN_VIEWS,
        "min_group_size": MIN_GROUP_SIZE,
        "headline": summary.get("headline"),
        "best": best_lists(summary, judge_by, n),
        "by_tag": counted(summary.get("by_tag")),
        "by_workflow": counted(summary.get("by_workflow")),
        "review": ({k: review.get(k) for k in ("generated_at", "judged_by", "summary", "whats_working", "suggestions")}
                   if review else None),
        "review_current": review_is_current(cache, judge_by),
    }


def _empty_cache():
    return {"fetched_at": None, "date_range": None, "videos": [], "correlation": {},
            "daily_trend": [], "ai_review": None}


def dedupe_videos(videos):
    """One entry per video_id, first occurrence wins -- applied on every
    cache read so a cache written before list_all_channel_video_ids
    de-duplicated (see there) stops double-counting without waiting for
    the next Refresh."""
    seen = set()
    out = []
    for v in videos or []:
        vid = v.get("video_id")
        if vid in seen:
            continue
        seen.add(vid)
        out.append(v)
    return out


def load_cache(youtube_dir):
    cache = ds.load_json(youtube_dir / "analytics_cache.json", _empty_cache())
    cache["videos"] = dedupe_videos(cache.get("videos"))
    return cache


def save_cache(youtube_dir, data):
    youtube_dir.mkdir(parents=True, exist_ok=True)
    (youtube_dir / "analytics_cache.json").write_text(
        json.dumps(data, indent=2), encoding="utf-8")


def _median(values):
    values = sorted(values)
    n = len(values)
    if n == 0:
        return 0
    mid = n // 2
    return values[mid] if n % 2 else (values[mid - 1] + values[mid]) / 2


def build_trend_highlights(daily_trend):
    """Pure function, no network -- summarizes the cached day-by-day
    channel totals (see fetch_daily_trend) into the handful of numbers a
    human actually cares about for "which period performed best": the
    single best day, the best rolling 7-day window, the best calendar
    month, and simple recent momentum (last 7 cached days vs the 7 before
    that). Built specifically so run_ai_review can answer "best performing
    period" questions using the trend series, not just per-video/style data."""
    daily_trend = sorted(daily_trend or [], key=lambda r: r["date"])
    if not daily_trend:
        return {}

    best_day = max(daily_trend, key=lambda r: r["views"])

    best_week = None
    for i in range(len(daily_trend) - 6):
        window = daily_trend[i:i + 7]
        # Only a genuine 7-CONSECUTIVE-calendar-day window counts -- skip
        # across any real gaps in the cache instead of silently treating
        # 7 non-adjacent cached rows as if they were one real week.
        start = datetime.strptime(window[0]["date"], "%Y-%m-%d").date()
        end = datetime.strptime(window[-1]["date"], "%Y-%m-%d").date()
        if (end - start).days != 6:
            continue
        total = sum(r["views"] for r in window)
        if best_week is None or total > best_week["views"]:
            best_week = {"start": window[0]["date"], "end": window[-1]["date"], "views": total}

    by_month = {}
    for row in daily_trend:
        month_key = row["date"][:7]
        by_month[month_key] = by_month.get(month_key, 0) + row["views"]
    best_month = max(by_month.items(), key=lambda kv: kv[1]) if by_month else None

    last7 = daily_trend[-7:]
    prior7 = daily_trend[-14:-7]
    last7_views = sum(r["views"] for r in last7)
    prior7_views = sum(r["views"] for r in prior7)
    momentum = None
    if prior7:
        change_pct = ((last7_views - prior7_views) / prior7_views * 100) if prior7_views else None
        momentum = {
            "last_7_cached_days": {"start": last7[0]["date"], "end": last7[-1]["date"], "views": last7_views},
            "prior_7_cached_days": {"start": prior7[0]["date"], "end": prior7[-1]["date"], "views": prior7_views},
            "change_pct": round(change_pct, 1) if change_pct is not None else None,
        }

    return {
        "best_single_day": {"date": best_day["date"], "views": best_day["views"]},
        "best_7_day_window": best_week,
        "best_month": {"month": best_month[0], "views": best_month[1]} if best_month else None,
        "recent_momentum": momentum,
    }


def run_ai_review(cache_data, project_name, judge_by=DEFAULT_JUDGE_BY):
    """One-shot AI call (never automatic -- only called from the Analytics
    tab's "Get AI Review" button). Backend follows config.json's
    creative_backend, same as every other creative-content generation in
    this app (dream_step._creative_completion) -- Ollama (local, free) by
    default, or Gemini if that's what's configured. Feeds it the
    correlation summary plus top-5-per-metric video lists rather than the
    raw per-video dump, so the model reasons about aggregate style
    patterns instead of just narrating individual video stats back.

    channel_baseline (avg/median across THIS channel's own videos) exists
    to stop the model from making an absolute, unearned "is this good"
    judgment call -- without it, the model has been known to call ~1,000 views
    "high performing" with no reference point at all, an outside-benchmark
    claim it has no actual data to back. This tool has no outside-channel comparison data
    (a real cross-channel benchmark feature would need its own search/
    quota/design work) -- the fix here is scoping the model to what it can
    honestly say: how a video did relative to THIS channel's own history,
    never a claim about YouTube norms in general."""
    videos = cache_data.get("videos", [])
    correlation = cache_data.get("correlation", {})
    summary = cache_data.get("summary")

    best = best_lists(summary, judge_by) if summary else None

    def top(metric, n=5):
        ranked = sorted(videos, key=lambda v: v.get(metric, 0), reverse=True)[:n]
        return [{"title": v["title"], "video_id": v["video_id"], metric: v.get(metric)}
                for v in ranked]

    views = [v["views"] for v in videos]
    likes = [v["likes"] for v in videos]
    comments = [v["comments"] for v in videos]
    engagement = [v["engagement_rate"] for v in videos]
    channel_baseline = {
        "avg_views": round(sum(views) / len(views), 1) if views else 0,
        "median_views": _median(views),
        "avg_likes": round(sum(likes) / len(likes), 1) if likes else 0,
        "avg_comments": round(sum(comments) / len(comments), 1) if comments else 0,
        "avg_engagement_rate": round(sum(engagement) / len(engagement), 4) if engagement else 0,
    }

    # Video titles/tags below are the creator's own YouTube upload metadata
    # (not third-party/public user input) and flow into the LLM prompt
    # unsanitized via json.dumps. Intentional for this solo-creator use
    # case -- this is trusted input, not something to reuse as a pattern
    # anywhere a less-trusted source (e.g. viewer comments) is involved.
    summary_payload = {
        "project": project_name,
        "video_count": len(videos),
        "date_range": cache_data.get("date_range"),
        "data_notes": ("views/likes/comments (per video, channel_baseline, top_by_*, by_workflow, "
                       "by_tag) are live lifetime counters current as of the refresh time, so "
                       "they include today. avg_view_percentage, estimated_minutes_watched, "
                       "subscribers_gained and everything in trend_highlights come from YouTube's "
                       "reporting system, which lags 1-3 days -- treat the most recent days there "
                       "as incomplete, not as a decline."),
        "channel_baseline": channel_baseline,
        "trend_highlights": build_trend_highlights(cache_data.get("daily_trend", [])),
        # Medians over public videos only, with the count behind each and
        # same-age views (first 7 / 30 days). Preferred over the averaged
        # correlation when the caller supplied it (web_ui does).
        "stay_rate_and_same_age": ({k: summary.get(k) for k in ("headline", "by_workflow", "by_tag", "min_group_size", "stay_min_views")}
                                   if summary else None),
        "by_workflow": [] if summary else correlation.get("by_workflow", []),
        "by_tag": [] if summary else correlation.get("by_tag", []),
        # The same best videos Add ideas and script writing are given, so
        # the review and what it feeds agree.
        "best": best,
        **({} if summary else {
            "top_by_views": top("views"),
            "top_by_likes": top("likes"),
            "top_by_comments": top("comments"),
            "top_by_engagement_rate": top("engagement_rate"),
        }),
    }

    prompt = (
        "You are reviewing YouTube performance data for a solo creator's short-form "
        "AI-generated video channel. Below is real aggregated stats data (JSON) covering "
        "their uploaded videos, broken down by rendering style (workflow) and by content "
        "tag, plus their top-performing videos by a few metrics, channel_baseline "
        "(this channel's OWN average/median views/likes/comments/engagement rate), and "
        "trend_highlights (best_single_day, best_7_day_window, best_month -- each a real "
        "period straight from the channel's day-by-day view history -- plus "
        "recent_momentum comparing the last 7 cached days against the 7 before that).\n\n"
        f"{json.dumps(summary_payload, indent=2)}\n\n"
        "IMPORTANT: You have NO data about other YouTube channels, industry norms, or what "
        "counts as \"good\" performance on YouTube in general -- do NOT call any number "
        "\"high performing\", \"successful\", \"great\", or similar absolute/comparative-to-"
        "the-outside-world judgments. Only ever compare a video's numbers to THIS channel's "
        "own channel_baseline (e.g. \"above/below this channel's own average\") -- relative "
        "framing only, never an absolute verdict. Use trend_highlights to call out the "
        "channel's actual best-performing day/week/month by date, and note whether recent "
        "momentum is up or down -- these are real dates and numbers, not estimates.\n\n"
        "The channel's main measure is stay rate (engaged views / views, YouTube Studio's "
        "\"Stayed to watch\"); judge videos and groups by it first, and by views at day 7 "
        "rather than lifetime views. best lists this channel's best videos, each list ranked by "
        "its ranked_by: stay_rate (among videos with at least stay_min_views views) or "
        "views_d7 (views in the first 7 days: reach, compared at the same age). When both "
        "lists are given, say where they disagree: many views with a low stay rate means "
        "the topic draws people in but the video loses them; a high stay rate with few "
        "views means a good video with a weak hook or topic. A group whose \"enough\" is false has fewer than "
        "min_group_size videos: mention it only as an anecdote, never as a finding. Stay "
        "rates are medians over videos with at least stay_min_views views; a group whose "
        "\"stay_enough\" is false has too few such videos for its stay rate to count.\n\n"
        "Write a short, specific review referencing the ACTUAL style/tag names and numbers "
        "above -- not generic YouTube advice. Return ONLY a JSON object shaped exactly like:\n"
        '{"summary": "2-3 sentence overview, relative to this channel\'s own baseline only", '
        '"whats_working": ["3-6 short bullet points"], '
        '"suggestions": ["3-6 short, concrete, actionable bullet points for what to try next"]}'
    )
    parsed, _history = ds._creative_completion(prompt)
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "judged_by": judge_by,
        "summary": parsed.get("summary", ""),
        "whats_working": parsed.get("whats_working", []),
        "suggestions": parsed.get("suggestions", []),
    }

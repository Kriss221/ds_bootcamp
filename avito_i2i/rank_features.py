"""Point-in-time numerical ranking features; future labels never enter this module."""

from .common import DAY_US, timed

SOURCES = ("personal", "i2i", "popular", "coview", "transition", "expanded")
BASE_FEATURES = [
    "pool_position", "anchor_age_hours", "same_location",
    "user_item_views", "user_item_views_7d", "user_item_views_24h", "user_item_favorites",
    "user_item_view_age_hours", "user_item_favorite_age_hours", "user_item_first_age_hours",
    "user_item_last_vs_anchor_hours", "user_item_view_share", "user_item_seen",
    "user_group_views_7d", "user_group_favorites_7d", "user_group_messages_7d",
    "user_group_view_age_hours", "user_views_7d", "user_messages_7d",
    "item_views_7d", "item_views_24h", "item_favorites_7d", "item_messages_7d",
    "item_view_age_hours", "item_first_seen_age_hours", "item_message_rate", "item_view_trend",
    "anchor_views_7d", "anchor_messages_7d", "group_views_7d", "group_messages_7d",
    "group_message_rate", "source_count",
]
FEATURE_NAMES = BASE_FEATURES + [f"{name}_{suffix}" for name in SOURCES for suffix in ("rank", "score")]
HOUR_US = DAY_US // 24


def prepare_ranking_statistics(con, cutoff_us, extra_item_table=None):
    """Aggregate only the items/users that can be used by the current request set."""
    with timed("features/catalog scope"):
        parts = ["SELECT item_id FROM candidates", "SELECT item_id FROM personal_items",
                 "SELECT item_id FROM anchor_catalog", "SELECT item_id FROM neighbors"]
        if extra_item_table is not None:
            if extra_item_table != "wide_neighbors":
                raise ValueError("Unsupported additional item scope")
            parts.append("SELECT item_id FROM wide_neighbors")
        for source in ("coview", "transition"):
            parts.append(f"SELECT item_id FROM {source}_neighbors")
        con.execute("CREATE TEMP TABLE feature_item_scope AS " + " UNION ".join(parts))
        con.execute("""
            CREATE TEMP TABLE feature_catalog AS SELECT c.* FROM catalog c
            SEMI JOIN feature_item_scope s USING (item_id)
        """)
    with timed("features/user-item history"):
        con.execute(f"""
            CREATE TEMP TABLE feature_user_item AS
            SELECT h.user_id, h.item_id,
                   count(*) FILTER (WHERE event_type='view') AS views,
                   count(*) FILTER (WHERE event_type='view' AND event_time_offset_us >= {cutoff_us - 7 * DAY_US}) AS views_7d,
                   count(*) FILTER (WHERE event_type='view' AND event_time_offset_us >= {cutoff_us - DAY_US}) AS views_24h,
                   count(*) FILTER (WHERE event_type='favorite') AS favorites,
                   max(event_time_offset_us) FILTER (WHERE event_type='view') AS last_view,
                   max(event_time_offset_us) FILTER (WHERE event_type='favorite') AS last_favorite,
                   min(event_time_offset_us) AS first_seen, max(event_time_offset_us) AS last_seen
            FROM history_before_cutoff h SEMI JOIN request_users u USING (user_id)
            SEMI JOIN feature_item_scope s USING (item_id)
            WHERE event_type IN ('view', 'favorite') GROUP BY h.user_id, h.item_id
        """)
    with timed("features/item popularity and observed age"):
        con.execute(f"""
            CREATE TEMP TABLE feature_item AS
            SELECT h.item_id,
                   count(*) FILTER (WHERE event_type='view' AND event_time_offset_us >= {cutoff_us - 7 * DAY_US}) AS views_7d,
                   count(*) FILTER (WHERE event_type='view' AND event_time_offset_us >= {cutoff_us - DAY_US}) AS views_24h,
                   count(*) FILTER (WHERE event_type='favorite' AND event_time_offset_us >= {cutoff_us - 7 * DAY_US}) AS favorites_7d,
                   count(*) FILTER (WHERE event_type='first_text_message' AND event_time_offset_us >= {cutoff_us - 7 * DAY_US}) AS messages_7d,
                   max(event_time_offset_us) FILTER (WHERE event_type='view') AS last_view,
                   min(event_time_offset_us) AS first_seen
            FROM history_before_cutoff h SEMI JOIN feature_item_scope s USING (item_id)
            GROUP BY h.item_id
        """)
    with timed("features/user and category activity"):
        con.execute(f"""
            CREATE TEMP TABLE feature_user_group AS
            SELECT h.user_id, microcat_id, region_id,
                   count(*) FILTER (WHERE event_type='view') AS views_7d,
                   count(*) FILTER (WHERE event_type='favorite') AS favorites_7d,
                   count(*) FILTER (WHERE event_type='first_text_message') AS messages_7d,
                   max(event_time_offset_us) FILTER (WHERE event_type='view') AS last_view
            FROM history_before_cutoff h SEMI JOIN request_users u USING (user_id)
            WHERE event_time_offset_us >= {cutoff_us - 7 * DAY_US}
            GROUP BY h.user_id, microcat_id, region_id
        """)
        con.execute("""
            CREATE TEMP TABLE feature_user AS SELECT user_id,
                sum(views_7d) AS views_7d, sum(messages_7d) AS messages_7d
            FROM feature_user_group GROUP BY user_id
        """)
        con.execute(f"""
            CREATE TEMP TABLE feature_group AS SELECT microcat_id, region_id,
                   count(*) FILTER (WHERE event_type='view') AS views_7d,
                   count(*) FILTER (WHERE event_type='first_text_message') AS messages_7d
            FROM history_before_cutoff WHERE event_time_offset_us >= {cutoff_us - 7 * DAY_US}
            GROUP BY microcat_id, region_id
        """)
    con.execute("DROP TABLE feature_item_scope")


def create_ranking_features(con, cutoff_us):
    """Join features for a single bounded batch; IDs and cutoffs stay out of X."""
    # Avoid building join hash tables for all users/items of requests_extra.
    # These are exact semi-join lookups into already cutoff-safe aggregates.
    with timed("features/batch lookups"):
        con.execute("""
            CREATE OR REPLACE TEMP TABLE batch_feature_pairs AS
            SELECT DISTINCT r.user_id,p.item_id FROM ranked p JOIN requests r USING (request_id)
        """)
        con.execute("""
            CREATE OR REPLACE TEMP TABLE batch_feature_items AS
            SELECT DISTINCT item_id FROM ranked UNION SELECT DISTINCT anchor_item_id FROM requests
        """)
        con.execute("""
            CREATE OR REPLACE TEMP TABLE batch_feature_user_item AS
            SELECT f.* FROM feature_user_item f SEMI JOIN batch_feature_pairs b USING (user_id,item_id)
        """)
        for table in ("catalog", "item"):
            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE batch_feature_{table} AS
                SELECT f.* FROM feature_{table} f SEMI JOIN batch_feature_items b USING (item_id)
            """)
        con.execute("""
            CREATE OR REPLACE TEMP TABLE batch_feature_user_group AS
            SELECT f.* FROM feature_user_group f
            SEMI JOIN (SELECT DISTINCT user_id,microcat_id,region_id FROM requests) r
                USING (user_id,microcat_id,region_id)
        """)
        con.execute("""
            CREATE OR REPLACE TEMP TABLE batch_feature_user AS
            SELECT f.* FROM feature_user f SEMI JOIN (SELECT DISTINCT user_id FROM requests) r USING (user_id)
        """)
    source_joins = " ".join(
        f"LEFT JOIN {name}_source s{index} ON s{index}.request_id=p.request_id AND s{index}.item_id=p.item_id"
        for index, name in enumerate(SOURCES)
    )
    source_features = []
    source_counts = []
    for index, name in enumerate(SOURCES):
        source_features.extend([f"coalesce(s{index}.position, 101) AS {name}_rank",
                                f"coalesce(s{index}.score, 0) AS {name}_score"])
        source_counts.append(f"CASE WHEN s{index}.item_id IS NULL THEN 0 ELSE 1 END")
    expressions = [
        "p.position AS pool_position",
        f"({cutoff_us} - r.anchor_view_offset_us) / {float(HOUR_US)} AS anchor_age_hours",
        "CASE WHEN c.location_id=a.location_id THEN 1 ELSE 0 END AS same_location",
        "coalesce(ui.views,0) AS user_item_views", "coalesce(ui.views_7d,0) AS user_item_views_7d",
        "coalesce(ui.views_24h,0) AS user_item_views_24h", "coalesce(ui.favorites,0) AS user_item_favorites",
        f"coalesce(({cutoff_us}-ui.last_view)/{float(HOUR_US)},999) AS user_item_view_age_hours",
        f"coalesce(({cutoff_us}-ui.last_favorite)/{float(HOUR_US)},999) AS user_item_favorite_age_hours",
        f"coalesce(({cutoff_us}-ui.first_seen)/{float(HOUR_US)},999) AS user_item_first_age_hours",
        f"coalesce((ui.last_seen-r.anchor_view_offset_us)/{float(HOUR_US)},-999) AS user_item_last_vs_anchor_hours",
        "coalesce(ui.views_7d,0)/(coalesce(ug.views_7d,0)+1.0) AS user_item_view_share",
        "CASE WHEN ui.item_id IS NULL THEN 0 ELSE 1 END AS user_item_seen",
        "coalesce(ug.views_7d,0) AS user_group_views_7d",
        "coalesce(ug.favorites_7d,0) AS user_group_favorites_7d",
        "coalesce(ug.messages_7d,0) AS user_group_messages_7d",
        f"coalesce(({cutoff_us}-ug.last_view)/{float(HOUR_US)},999) AS user_group_view_age_hours",
        "coalesce(u.views_7d,0) AS user_views_7d", "coalesce(u.messages_7d,0) AS user_messages_7d",
        "coalesce(i.views_7d,0) AS item_views_7d", "coalesce(i.views_24h,0) AS item_views_24h",
        "coalesce(i.favorites_7d,0) AS item_favorites_7d", "coalesce(i.messages_7d,0) AS item_messages_7d",
        f"coalesce(({cutoff_us}-i.last_view)/{float(HOUR_US)},999) AS item_view_age_hours",
        f"coalesce(({cutoff_us}-i.first_seen)/{float(HOUR_US)},999) AS item_first_seen_age_hours",
        "(coalesce(i.messages_7d,0)+1.0)/(coalesce(i.views_7d,0)+20.0) AS item_message_rate",
        "7.0*coalesce(i.views_24h,0)/(coalesce(i.views_7d,0)+7.0) AS item_view_trend",
        "coalesce(ai.views_7d,0) AS anchor_views_7d", "coalesce(ai.messages_7d,0) AS anchor_messages_7d",
        "coalesce(g.views_7d,0) AS group_views_7d", "coalesce(g.messages_7d,0) AS group_messages_7d",
        "(coalesce(g.messages_7d,0)+1.0)/(coalesce(g.views_7d,0)+20.0) AS group_message_rate",
        "(" + "+".join(source_counts) + ") AS source_count",
        *source_features,
    ]
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE raw_rank_features AS
        SELECT p.request_id, p.item_id, {int(cutoff_us)}::BIGINT AS cutoff_us,
               {', '.join(expressions)}
        FROM ranked p JOIN requests r USING (request_id)
        JOIN batch_feature_catalog c ON c.item_id=p.item_id
        JOIN batch_feature_catalog a ON a.item_id=r.anchor_item_id
        LEFT JOIN batch_feature_user_item ui ON ui.user_id=r.user_id AND ui.item_id=p.item_id
        LEFT JOIN batch_feature_user_group ug ON ug.user_id=r.user_id
            AND ug.microcat_id=r.microcat_id AND ug.region_id=r.region_id
        LEFT JOIN batch_feature_user u ON u.user_id=r.user_id
        LEFT JOIN batch_feature_item i ON i.item_id=p.item_id
        LEFT JOIN batch_feature_item ai ON ai.item_id=r.anchor_item_id
        LEFT JOIN feature_group g ON g.microcat_id=r.microcat_id AND g.region_id=r.region_id
        {source_joins}
    """)
    # Store every learning feature as float32 to bound both disk and Python RAM.
    fields = ', '.join(f'CAST({name} AS REAL) AS {name}' for name in FEATURE_NAMES)
    con.execute(f"CREATE OR REPLACE TEMP TABLE rank_features AS SELECT request_id,item_id,cutoff_us,{fields} FROM raw_rank_features")
    con.execute("DROP TABLE raw_rank_features")
    for table in ("pairs", "items", "catalog", "item", "user_item", "user_group", "user"):
        con.execute(f"DROP TABLE batch_feature_{table}")

"""Bounded temporal co-view graph and retrieval through recent user seeds."""

from .common import DAY_US, timed

VIEW_SOURCES = ("coview", "transition", "expanded")


def prepare_view_graph(con, cutoff_us, history_days=7, limit=100, activity_cap=30, radius=3):
    """Use at most 2*radius edges per retained exposure, all before cutoff.

Global activity capping and sequence windows precede request/seed filtering.
Thus adding requests cannot change the learned pair evidence for an anchor.
"""
    with timed("views/anchor and recent-user-seed scope"):
        con.execute("""
            CREATE TEMP TABLE view_anchors AS
            SELECT item_id, microcat_id, region_id FROM anchor_catalog
            UNION
            SELECT DISTINCT p.item_id, p.microcat_id, p.region_id FROM personal_items p
            SEMI JOIN (SELECT DISTINCT user_id, microcat_id, region_id FROM requests) r
                USING (user_id, microcat_id, region_id)
            WHERE p.position <= 3
        """)
    with timed("views/deduplicate exposures and cap activity globally"):
        con.execute(f"""
            CREATE TEMP TABLE view_exposures AS
            WITH deduplicated AS (
                SELECT user_id, item_id, microcat_id, region_id,
                       CAST(floor(event_time_offset_us / {float(DAY_US // 4)}) AS BIGINT) AS bucket,
                       max(event_time_offset_us) AS exposure_time
                FROM history_before_cutoff
                WHERE event_type = 'view'
                    AND event_time_offset_us >= {int(cutoff_us - history_days * DAY_US)}
                GROUP BY user_id, item_id, microcat_id, region_id, bucket
            )
            SELECT user_id, item_id, microcat_id, region_id, exposure_time
            FROM deduplicated
            QUALIFY row_number() OVER (
                PARTITION BY user_id, microcat_id, region_id, bucket
                ORDER BY exposure_time DESC, item_id
            ) <= {int(activity_cap)}
        """)
        con.execute("""
            CREATE TEMP TABLE view_frequency AS
            SELECT item_id, count(*) AS exposures FROM view_exposures GROUP BY item_id
        """)

    window_fields = []
    offsets = []
    for direction, function in (("previous", "lag"), ("next", "lead")):
        for distance in range(1, radius + 1):
            prefix = f"{direction}_{distance}"
            window_fields.extend([
                f"{function}(item_id, {distance}) OVER sequence_window AS {prefix}_item",
                f"{function}(exposure_time, {distance}) OVER sequence_window AS {prefix}_time",
            ])
            offsets.append((prefix, distance if direction == "next" else -distance))
    with timed("views/nearest temporal neighbors (before filtering anchors)"):
        con.execute(f"""
            CREATE TEMP TABLE view_sequences AS
            SELECT s.* FROM (
                SELECT user_id, item_id AS anchor_item_id, exposure_time AS anchor_time,
                       {', '.join(window_fields)}
                FROM view_exposures
                WINDOW sequence_window AS (
                    PARTITION BY user_id, microcat_id, region_id ORDER BY exposure_time, item_id
                )
            ) s SEMI JOIN view_anchors a ON s.anchor_item_id = a.item_id
        """)
        con.execute("DROP TABLE view_exposures")
    parts = [
        f"SELECT user_id, anchor_item_id, anchor_time, {prefix}_item AS item_id, "
        f"{prefix}_time AS candidate_time, {step} AS step FROM view_sequences "
        f"WHERE {prefix}_item IS NOT NULL"
        for prefix, step in offsets
    ]
    with timed("views/unique user votes for close pairs"):
        con.execute(f"""
            CREATE TEMP TABLE view_user_pairs AS
            WITH occurrences AS ({' UNION ALL '.join(parts)})
            SELECT user_id, anchor_item_id, item_id,
                   max(exp(-({int(cutoff_us)} - greatest(anchor_time, candidate_time))
                               / {float(7 * DAY_US)})
                       / (1 + abs(candidate_time - anchor_time) / {float(DAY_US // 144)})) AS coview_vote,
                   max(CASE WHEN step > 0 AND candidate_time > anchor_time
                                  AND candidate_time - anchor_time <= {DAY_US // 48}
                       THEN exp(-({int(cutoff_us)} - candidate_time) / {float(7 * DAY_US)}) / step
                       ELSE 0 END) AS transition_vote
            FROM occurrences
            WHERE item_id <> anchor_item_id
                AND abs(candidate_time - anchor_time) <= {DAY_US // 24}
            GROUP BY user_id, anchor_item_id, item_id
        """)
        con.execute("DROP TABLE view_sequences")
        con.execute("""
            CREATE TEMP TABLE view_pair_scores AS
            SELECT anchor_item_id, item_id, count(*) AS support,
                   count(*) FILTER (WHERE transition_vote > 0) AS transition_support,
                   sum(coview_vote) AS coview_votes, sum(transition_vote) AS transition_votes
            FROM view_user_pairs GROUP BY anchor_item_id, item_id
        """)
        con.execute("DROP TABLE view_user_pairs")
    with timed("views/catalog filters and popularity correction"):
        con.execute("""
            CREATE TEMP TABLE view_scores AS
            SELECT p.anchor_item_id, p.item_id, p.support, p.transition_support,
                   p.coview_votes * p.support / (p.support + 3.0) / sqrt(f.exposures + 10.0) AS coview_score,
                   p.transition_votes * p.transition_support / (p.transition_support + 3.0)
                       / sqrt(f.exposures + 10.0) AS transition_score
            FROM view_pair_scores p JOIN view_frequency f USING (item_id)
            JOIN view_anchors a ON p.anchor_item_id = a.item_id
            JOIN catalog c ON c.item_id = p.item_id
                AND c.microcat_id = a.microcat_id AND c.region_id = a.region_id
        """)
        for table in ("view_pair_scores", "view_frequency", "view_anchors"):
            con.execute(f"DROP TABLE {table}")
        for source in ("coview", "transition"):
            support = "support" if source == "coview" else "transition_support"
            con.execute(f"""
                CREATE TEMP TABLE {source}_neighbors AS
                SELECT anchor_item_id, item_id, {support} AS support, {source}_score AS score,
                       row_number() OVER (
                           PARTITION BY anchor_item_id ORDER BY {source}_score DESC, item_id
                       ) AS position
                FROM view_scores WHERE {source}_score > 0
                QUALIFY position <= {int(limit)}
            """)
        con.execute("DROP TABLE view_scores")


def create_view_sources(con, limit=100):
    for source in ("coview", "transition"):
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE {source}_source AS
            SELECT r.request_id, n.item_id, n.score,
                   row_number() OVER (PARTITION BY r.request_id ORDER BY n.position) AS position
            FROM requests r JOIN {source}_neighbors n USING (anchor_item_id)
            ANTI JOIN blocked b ON b.user_id = r.user_id AND b.item_id = n.item_id
            WHERE n.item_id <> r.anchor_item_id
        """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE expanded_source AS
        WITH seed_votes AS (
            SELECT r.request_id, n.item_id,
                   sum(1.0 / ((1 + p.position) * (10 + n.position))) AS score
            FROM requests r JOIN personal_items p USING (user_id, microcat_id, region_id)
            JOIN coview_neighbors n ON n.anchor_item_id = p.item_id
            ANTI JOIN blocked b ON b.user_id = r.user_id AND b.item_id = n.item_id
            WHERE p.position <= 3 AND n.item_id <> r.anchor_item_id
            GROUP BY r.request_id, n.item_id
        )
        SELECT request_id, item_id, score,
               row_number() OVER (PARTITION BY request_id ORDER BY score DESC, item_id) AS position
        FROM seed_votes QUALIFY position <= {int(limit)}
    """)

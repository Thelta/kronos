"""L2 review store: schema, connection helpers and the deviation view.

L2 is append-only and derivable-from-nothing: it holds human decisions plus a
snapshot of what each automated signal claimed at ingest time. It is the only
layer that is not regenerable, so nothing in here is ever destructively
rewritten -- re-ingesting a video supersedes its claims by run id rather than
deleting them.

Keys
----
Everything joins on ``(video_id, start_frame, end_frame)``. ``attempt_seen`` and
``team_seen`` are stored for debugging and are never join keys: they come from
segmentation logic that is known to be wrong, so keying on them would silently
re-point corrections at the wrong team the moment segmentation changes. See
:mod:`.reattach` for how identity survives a re-derivation of L1.

``deviation`` is a VIEW, not a table
------------------------------------
A materialised deviation table would be a fourth copy of a fact that is already
implied by ``truth_member`` and the claim snapshot. It would go stale the
instant either side is re-derived, and staleness in a training-label pipeline is
invisible until the model is already wrong. Computing it on read costs
milliseconds at this corpus size and cannot drift.

Claims are snapshotted at review time
-------------------------------------
A verdict is a judgement about *the claims the reviewer was shown*. If
``deviation`` read live claims, re-deriving L1 would silently rewrite history:
a signal that was wrong at review time could look right afterwards, and the
training labels would quietly stop meaning what they meant. ``truth_scan`` and
``truth_claim`` freeze both what each signal said and whether it said anything,
keyed on the verdict's ``seq``.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

# Deliberately NOT bumped for `video_status` and the views around it. The guard
# below exists because `CREATE TABLE IF NOT EXISTS` cannot retrofit a CHECK onto
# a table that already exists, so a store carrying weaker constraints must be
# rebuilt. Nothing here changes an existing table: `video_status` is new (so its
# constraints apply from birth), the views are `CREATE OR REPLACE`, and
# `not_a_team` is a value in a VARCHAR column that was already unconstrained.
# Bumping would force a delete-and-re-ingest of a store holding real, unrecover-
# able human labelling work in exchange for nothing.
SCHEMA_VERSION = 2

DDL = """
CREATE SEQUENCE IF NOT EXISTS review_run_id_seq START 1;
CREATE SEQUENCE IF NOT EXISTS truth_seq START 1;
CREATE SEQUENCE IF NOT EXISTS video_status_seq START 1;
CREATE SEQUENCE IF NOT EXISTS evidence_wrong_seq START 1;
CREATE SEQUENCE IF NOT EXISTS sequence_override_seq START 1;
CREATE SEQUENCE IF NOT EXISTS score_decision_seq START 1;

CREATE TABLE IF NOT EXISTS review_meta (
    schema_version INTEGER NOT NULL,
    created_at     TIMESTAMP NOT NULL
);

-- One ingest pass. `ingest_hash` fingerprints the inputs (artifact list, their
-- mtimes/sizes, signal registry, tool version) so an unchanged corpus is
-- recognisable without re-reading it.
CREATE TABLE IF NOT EXISTS review_run (
    id            BIGINT PRIMARY KEY,
    created_at    TIMESTAMP NOT NULL,
    tool_version  VARCHAR NOT NULL,
    ingest_hash   VARCHAR NOT NULL,
    corpus        VARCHAR NOT NULL,
    config_json   VARCHAR NOT NULL
);

-- The stable identity of a reviewable unit. Rows are never deleted: a segment
-- that disappears from L1 keeps its row (last_seen_run stops advancing) so any
-- decision attached to it survives to be re-attached or re-reviewed.
CREATE TABLE IF NOT EXISTS segment (
    video_id       VARCHAR NOT NULL,
    start_frame    BIGINT  NOT NULL,
    end_frame      BIGINT  NOT NULL,
    first_seen_run BIGINT  NOT NULL,
    last_seen_run  BIGINT  NOT NULL,
    attempt_seen   INTEGER,          -- observed-at-ingest, debugging only
    team_seen      INTEGER,          -- observed-at-ingest, debugging only
    start_ms       BIGINT,
    end_ms         BIGINT,
    result_outcome VARCHAR,
    transition_kind VARCHAR,
    source_path    VARCHAR,
    -- Re-attachment provenance, written by reattach.plan_reattachment.
    reattach_decision    VARCHAR NOT NULL DEFAULT 'new',
    reattach_from_start  BIGINT,
    reattach_from_end    BIGINT,
    reattach_overlap     DOUBLE,
    needs_rereview       BOOLEAN NOT NULL DEFAULT FALSE,
    reattach_note        VARCHAR NOT NULL DEFAULT '',
    PRIMARY KEY (video_id, start_frame, end_frame)
);

CREATE TABLE IF NOT EXISTS video (
    video_id      VARCHAR PRIMARY KEY,
    source_path   VARCHAR,
    video_path    VARCHAR,
    raid_boss     VARCHAR,
    analysis_created_at VARCHAR,
    last_seen_run BIGINT NOT NULL
);

-- Whether a whole video belongs in the dataset. Append-only exactly like
-- `truth`: the highest `seq` per video_id is current, and re-enabling appends
-- rather than deleting, so a mis-drop and its reversal both stay inspectable.
-- Deliberately NOT a column on `video`: that row is rewritten wholesale by
-- every ingest, so a human decision stored there would be one re-derivation
-- away from silent loss. `video_id` is the YouTube id and survives re-analysis,
-- so none of the frame-bound re-attachment machinery applies here.
-- status: enabled | disabled.  reason: see video_status.DISABLE_REASONS -- an
-- enum because "how many videos were excluded and why" has to be countable;
-- `note` carries whatever the category cannot.
CREATE TABLE IF NOT EXISTS video_status (
    seq         BIGINT PRIMARY KEY,
    video_id    VARCHAR NOT NULL,
    status      VARCHAR NOT NULL,
    reason      VARCHAR NOT NULL DEFAULT '',
    note        VARCHAR NOT NULL DEFAULT '',
    reviewed_at TIMESTAMP NOT NULL
);

-- Which artifact each video was last read from, and in what state. Lets the
-- review server rescan its corpus and re-read only what changed: size + mtime
-- of the artifact, plus a hash of the ingest config (tool version, signals,
-- description store fingerprint), so a new description parse or a new signal
-- re-reads the corpus too. `readable = FALSE` records an artifact that could
-- not be opened -- usually one an analyzer is still writing -- so it is retried
-- when its fingerprint changes rather than on every pass. Bookkeeping only:
-- dropping this table costs one full re-read, never a human decision.
CREATE TABLE IF NOT EXISTS video_source (
    source_key  VARCHAR PRIMARY KEY,   -- normalised absolute path
    source_path VARCHAR NOT NULL,      -- as the corpus spelled it
    video_id    VARCHAR,
    size        BIGINT  NOT NULL,
    mtime_ns    BIGINT  NOT NULL,
    config_hash VARCHAR NOT NULL,
    run_id      BIGINT  NOT NULL,
    readable    BOOLEAN NOT NULL,
    checked_at  TIMESTAMP NOT NULL
);

-- What a signal ran and concluded, whether or not it named anybody. Without
-- this, "signal said nothing" and "signal was never asked" are indistinguishable
-- and every coverage number downstream is a guess.
-- The CHECK is the structural guarantee that a video-scoped claim can never be
-- mistaken for a segment assertion: scope='video' and a segment key are
-- mutually exclusive at the storage layer, so no query -- including one written
-- later by someone who has forgotten the distinction -- can join a thumbnail
-- onto a segment roster.
CREATE TABLE IF NOT EXISTS signal_scan (
    run_id       BIGINT  NOT NULL,
    video_id     VARCHAR NOT NULL,
    start_frame  BIGINT,              -- NULL for a video-scoped claim
    end_frame    BIGINT,
    signal       VARCHAR NOT NULL,
    scope        VARCHAR NOT NULL,    -- scope this claim was actually produced at
    status       VARCHAR NOT NULL,    -- claimed | abstained | error
    member_count INTEGER NOT NULL,
    evidence_json VARCHAR NOT NULL,
    CHECK ((scope = 'video') = (start_frame IS NULL)),
    CHECK ((scope = 'video') = (end_frame IS NULL))
);

-- One row per student a signal named. `rank` is the signal's own ordering
-- (slot index where the signal has slots, frequency rank where it does not).
CREATE TABLE IF NOT EXISTS signal_claim (
    run_id       BIGINT  NOT NULL,
    video_id     VARCHAR NOT NULL,
    start_frame  BIGINT,
    end_frame    BIGINT,
    signal       VARCHAR NOT NULL,
    scope        VARCHAR NOT NULL,
    sid          VARCHAR NOT NULL,
    rank         INTEGER,
    confidence   DOUBLE,
    evidence_json VARCHAR NOT NULL,
    CHECK ((scope = 'video') = (start_frame IS NULL)),
    CHECK ((scope = 'video') = (end_frame IS NULL))
);

-- Human decisions. Append-only: a segment may have many truth rows and the
-- highest `seq` is current, so a reviewer changing their mind is recorded
-- rather than overwriting the earlier judgement.
-- status: confirmed | corrected | unverifiable | not_a_team | unreviewed
--   `unverifiable` means the evidence genuinely cannot settle the roster
--   (formation screen never shown, thumbnail cropped). It is a reviewed
--   outcome and must never be collapsed into `unreviewed`, which only means
--   nobody has looked yet -- conflating them would quietly turn "impossible"
--   into "pending" and inflate the backlog forever.
--   `not_a_team` means this segment is not a team at all -- segmentation split
--   out an informational or explanatory transition. It is a statement about
--   *our segmentation*, not about the evidence, so it must never be collapsed
--   into `unverifiable`: a rising `not_a_team` count is a fixable bug in
--   phase_normalization, whereas a rising `unverifiable` count is footage we
--   cannot read. Averaged together, neither number means anything.
CREATE TABLE IF NOT EXISTS truth (
    seq         BIGINT PRIMARY KEY,
    video_id    VARCHAR NOT NULL,
    start_frame BIGINT  NOT NULL,
    end_frame   BIGINT  NOT NULL,
    status      VARCHAR NOT NULL,
    reviewed_at TIMESTAMP NOT NULL,
    reviewer    VARCHAR NOT NULL DEFAULT '',
    note        VARCHAR NOT NULL DEFAULT ''
);

-- `slot_index` is the student's position in the team, 1-based. It is taken from
-- a signal at save time (see :mod:`.slots`), and `slot_source` names which one,
-- so a consumer can keep only the positions it trusts.
--   thumbnail | description | character_select -- that signal supplied it
--   reviewer                                   -- dragged into place by hand on
--                                                 the review page; strikers
--                                                 still 1-4, specials 5-6
--   form                                       -- no signal placed this member;
--                                                 the position is an ordinal,
--                                                 not a fact about the team
--   NULL                                       -- written before slot ordering
--                                                 existed. Those verdicts are
--                                                 real human truth and are
--                                                 never rewritten, so NULL is
--                                                 the marker that says their
--                                                 `slot_index` is click order.
-- `star` is NOT a star count. It is the nine-state progression the reviewer
-- picks from -- yellow 1-5 then blue 1-4 -- encoded `10 * tier + count` with
-- tier 1 = yellow and tier 2 = blue, so 11..15 are the yellows and 21..24 the
-- blues and the column sorts in advancement order. NULL means nobody recorded
-- one, which no encoded value can collide with. See :mod:`.stars`; a consumer
-- that reads this as a plain count gets an obviously absurd number rather than
-- a plausible wrong one, which is why the encoding is not 1..9.
CREATE TABLE IF NOT EXISTS truth_member (
    seq         BIGINT  NOT NULL,
    video_id    VARCHAR NOT NULL,
    start_frame BIGINT  NOT NULL,
    end_frame   BIGINT  NOT NULL,
    sid         VARCHAR NOT NULL,
    slot_index  INTEGER,
    level       INTEGER,
    star        INTEGER,
    slot_source VARCHAR
);

-- Claim snapshots, frozen against the verdict's `seq`. Segment-scoped only:
-- a video-scoped claim is not an assertion about this segment's roster and so
-- has nothing to deviate from.
-- Why a signal deviated from truth: the signal misread its evidence, or the
-- evidence itself was wrong. Only the second is recorded here, and only a human
-- can tell them apart, which is why this is a table and not a derivation.
--
-- The distinction is the whole point. A `thumbnail` deviation where the
-- uploader put a team in the thumbnail they never ran is a CORRECT reading of a
-- WRONG image: training on it teaches the recogniser to misread a picture it
-- got right. Excluding those is the difference between a training set and a
-- poisoned one, and the same rows counted the other way are the separate,
-- interesting number of how often uploaders misdescribe their own runs.
--
-- Restricted to the uploader-authored signals by CHECK. `character_select` and
-- `cards` read game footage, which can be misread but cannot be wrong, so a
-- mark there would be meaningless -- and a meaningless mark that is merely
-- discouraged by the UI is one refactor away from being written.
--
-- Per (segment, signal, sid): an uploader wrong about one student in a
-- thumbnail is usually right about the other five, and a per-column flag would
-- throw those five away. Append-only like `truth` and `video_status`, keyed on
-- the stable segment identity -- never `attempt_index`/`team_index`, which move
-- when segmentation is re-derived. Highest `seq` wins, and `wrong = FALSE` is
-- how a mark is taken back, so a reviewer changing their mind is recorded
-- rather than erased.
CREATE TABLE IF NOT EXISTS evidence_wrong (
    seq         BIGINT PRIMARY KEY,
    video_id    VARCHAR NOT NULL,
    start_frame BIGINT  NOT NULL,
    end_frame   BIGINT  NOT NULL,
    signal      VARCHAR NOT NULL,
    sid         VARCHAR NOT NULL,
    wrong       BOOLEAN NOT NULL,
    reviewed_at TIMESTAMP NOT NULL,
    note        VARCHAR NOT NULL DEFAULT '',
    CHECK (signal IN ('thumbnail', 'description'))
);

-- Human correction of battle sequence membership. Video order is retained by
-- segment bounds; this append-only label says which logical attempt a segment
-- contributes to (or that it is a separately exportable showcase).
CREATE TABLE IF NOT EXISTS sequence_override (
    seq           BIGINT PRIMARY KEY,
    video_id      VARCHAR NOT NULL,
    start_frame   BIGINT NOT NULL,
    end_frame     BIGINT NOT NULL,
    sequence_id   VARCHAR NOT NULL,
    sequence_kind VARCHAR NOT NULL,
    reviewed_at   TIMESTAMP NOT NULL,
    reviewer      VARCHAR NOT NULL DEFAULT '',
    note          VARCHAR NOT NULL DEFAULT '',
    CHECK (sequence_kind IN ('main', 'showcase', 'other'))
);

-- Which score a video publishes when its sources disagree. Append-only like
-- `video_status`: the highest `seq` per video_id is current. `source` names the
-- evidence the reviewer trusted and `score` is its value at decision time, so
-- the export publishes exactly what was looked at even if a re-analysis later
-- reads the screen differently. `auto` returns the video to the export's
-- default rule (title must agree with every main result screen).
-- Not version-bumped: a new table changes no existing guarantee.
CREATE TABLE IF NOT EXISTS score_decision (
    seq         BIGINT PRIMARY KEY,
    video_id    VARCHAR NOT NULL,
    source      VARCHAR NOT NULL,
    score       BIGINT,
    note        VARCHAR NOT NULL DEFAULT '',
    reviewed_at TIMESTAMP NOT NULL,
    CHECK (source IN ('auto', 'title', 'result', 'calculated', 'none')),
    CHECK ((source IN ('auto', 'none')) = (score IS NULL)),
    CHECK (score IS NULL OR score > 0)
);

CREATE TABLE IF NOT EXISTS truth_scan (
    seq          BIGINT  NOT NULL,
    signal       VARCHAR NOT NULL,
    status       VARCHAR NOT NULL,   -- claimed | abstained, as of review time
    member_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS truth_claim (
    seq        BIGINT  NOT NULL,
    signal     VARCHAR NOT NULL,
    sid        VARCHAR NOT NULL,
    rank       INTEGER,
    confidence DOUBLE
);

-- Merged SchaleDB duplicate ids used by this store, so a future reader can tell
-- whether an sid in signal_claim is a raw id or a canonical stand-in.
CREATE TABLE IF NOT EXISTS student_alias (
    sid           VARCHAR PRIMARY KEY,
    canonical_sid VARCHAR NOT NULL,
    display_name  VARCHAR NOT NULL
);
"""

# Additive, idempotent column adds for stores created before the column existed.
# These are deliberately not gated on SCHEMA_VERSION: adding a nullable column
# changes no existing guarantee and loses no row, which is exactly the case the
# version bump (a delete-and-re-ingest) would be far too blunt for. A CHECK or a
# NOT NULL would be a different matter and would still need the bump.
MIGRATIONS = (
    "ALTER TABLE truth_member ADD COLUMN IF NOT EXISTS slot_source VARCHAR",
)

VIEWS = """
CREATE OR REPLACE VIEW video_status_current AS
SELECT s.*
FROM video_status s
JOIN (
    SELECT video_id, MAX(seq) AS seq FROM video_status GROUP BY 1
) latest USING (video_id, seq);

CREATE OR REPLACE VIEW score_decision_current AS
SELECT d.*
FROM score_decision d
JOIN (
    SELECT video_id, MAX(seq) AS seq FROM score_decision GROUP BY 1
) latest USING (video_id, seq);

-- The dataset's video list. A video with no decision is enabled: the absence of
-- a row means nobody has excluded it, which is the safe default -- forgetting to
-- write an `enabled` row must never silently drop a video from the dataset.
CREATE OR REPLACE VIEW video_enabled AS
SELECT v.*
FROM video v
LEFT JOIN video_status_current s USING (video_id)
WHERE COALESCE(s.status, 'enabled') <> 'disabled';

CREATE OR REPLACE VIEW truth_current AS
SELECT t.*
FROM truth t
JOIN (
    SELECT video_id, start_frame, end_frame, MAX(seq) AS seq
    FROM truth GROUP BY 1, 2, 3
) latest USING (video_id, start_frame, end_frame, seq);

CREATE OR REPLACE VIEW scan_current AS
SELECT s.*
FROM signal_scan s
JOIN (
    SELECT video_id,
           COALESCE(start_frame, -1) AS start_key,
           COALESCE(end_frame, -1)   AS end_key,
           signal,
           MAX(run_id) AS run_id
    FROM signal_scan GROUP BY 1, 2, 3, 4
) latest
  ON s.video_id = latest.video_id
 AND COALESCE(s.start_frame, -1) = latest.start_key
 AND COALESCE(s.end_frame, -1) = latest.end_key
 AND s.signal = latest.signal
 AND s.run_id = latest.run_id;

-- Claims from the run that produced the current scan, so a signal that named
-- students once and abstains after a re-analysis shows nothing rather than its
-- stale names. Every claim row has a scan row from the same run (a claim is
-- only staged alongside one), so joining through `scan_current` loses nothing.
CREATE OR REPLACE VIEW claim_current AS
SELECT c.*
FROM signal_claim c
JOIN scan_current s
  ON c.video_id = s.video_id
 AND COALESCE(c.start_frame, -1) = COALESCE(s.start_frame, -1)
 AND COALESCE(c.end_frame, -1) = COALESCE(s.end_frame, -1)
 AND c.signal = s.signal
 AND c.run_id = s.run_id;

-- Derived, never stored. `kind` is from the human's point of view:
--   missing -- truth names a student the signal did not
--   extra   -- the signal named a student truth does not
--   agreed  -- both named them
-- Only segments with a settled roster participate: `unverifiable`, `not_a_team`
-- and `unreviewed` have no roster to deviate from -- the first because the
-- evidence cannot settle it, the second because there is no team to be right or
-- wrong about, and scoring a signal for failing to name a roster on a title card
-- would make every signal look worse than it is. Segments of disabled videos are
-- excluded too, for the same reason they are excluded from the dataset: a signal
-- must not be scored on footage the dataset does not claim.
-- Only signals that were actually
-- scanned for the segment participate, so a signal that abstained produces
-- `missing` rows (it failed to name the team) while a signal that was never
-- run produces nothing at all.
-- `signal_status` carries whether the signal claimed or abstained, because the
-- two produce identical `missing` rows and mean opposite things: a claimed
-- signal that omitted a student got it wrong, whereas an abstaining one (every
-- video-scoped signal, on every segment) simply had nothing to say. Scoring
-- them together would make a thumbnail look 100% wrong on every segment.
-- Video-scoped claims are excluded by construction: a claim about the whole
-- video cannot be right or wrong about one segment's roster.
CREATE OR REPLACE VIEW deviation AS
WITH reviewed AS (
    SELECT t.seq, t.video_id, t.start_frame, t.end_frame
    FROM truth_current t
    JOIN video_enabled v ON v.video_id = t.video_id
    WHERE t.status IN ('confirmed', 'corrected')
),
pairs AS (
    SELECT r.seq, r.video_id, r.start_frame, r.end_frame, s.signal, s.status
    FROM reviewed r
    JOIN truth_scan s ON s.seq = r.seq
),
truth_side AS (
    SELECT p.seq, p.video_id, p.start_frame, p.end_frame, p.signal, p.status,
           m.sid
    FROM pairs p
    JOIN truth_member m ON m.seq = p.seq
),
claim_side AS (
    SELECT p.seq, p.video_id, p.start_frame, p.end_frame, p.signal, p.status,
           c.sid
    FROM pairs p
    JOIN truth_claim c ON c.seq = p.seq AND c.signal = p.signal
)
SELECT
    COALESCE(t.seq, c.seq)                 AS seq,
    COALESCE(t.video_id, c.video_id)       AS video_id,
    COALESCE(t.start_frame, c.start_frame) AS start_frame,
    COALESCE(t.end_frame, c.end_frame)     AS end_frame,
    COALESCE(t.signal, c.signal)           AS signal,
    COALESCE(t.status, c.status)           AS signal_status,
    COALESCE(t.sid, c.sid)                 AS sid,
    CASE
        WHEN c.sid IS NULL THEN 'missing'
        WHEN t.sid IS NULL THEN 'extra'
        ELSE 'agreed'
    END AS kind
FROM truth_side t
FULL OUTER JOIN claim_side c
  ON t.seq = c.seq
 AND t.signal = c.signal
 AND t.sid = c.sid;

-- Which (segment, signal, student) marks currently stand. Highest `seq` wins,
-- and a retracted mark (`wrong = FALSE`) drops out here while staying in the
-- table -- same shape as `video_status_current`, for the same reason.
CREATE OR REPLACE VIEW evidence_wrong_current AS
SELECT e.*
FROM evidence_wrong e
JOIN (
    SELECT video_id, start_frame, end_frame, signal, sid, MAX(seq) AS seq
    FROM evidence_wrong GROUP BY 1, 2, 3, 4, 5
) latest USING (video_id, start_frame, end_frame, signal, sid, seq)
WHERE e.wrong;

CREATE OR REPLACE VIEW sequence_override_current AS
SELECT s.*
FROM sequence_override s
JOIN (
    SELECT video_id, start_frame, end_frame, MAX(seq) AS seq
    FROM sequence_override GROUP BY 1, 2, 3
) latest USING (video_id, start_frame, end_frame, seq);

-- `deviation` minus the rows a human attributed to bad evidence: the training
-- set. Anti-joined rather than filtered on a flag column so that a segment with
-- no marks at all -- the overwhelming majority -- costs nothing and cannot be
-- accidentally excluded by a NULL.
--
-- The exclusion is by (segment, signal, student) and ignores `kind`, so a mark
-- on a row where the signal and truth agreed removes that `agreed` row too.
-- That is deliberate and harmless rather than meaningful: a training set is
-- built by filtering `kind <> 'agreed'` here exactly as it would be on
-- `deviation`, at which point those rows were never in scope. Keying the
-- anti-join on `kind` as well would make the view's behaviour depend on a
-- column the reviewer cannot see at the moment they tick the box -- deviations
-- are derived after the verdict is saved, not before.
CREATE OR REPLACE VIEW deviation_training AS
SELECT d.*
FROM deviation d
WHERE NOT EXISTS (
    SELECT 1 FROM evidence_wrong_current e
    WHERE e.video_id = d.video_id
      AND e.start_frame = d.start_frame
      AND e.end_frame = d.end_frame
      AND e.signal = d.signal
      AND e.sid = d.sid
);

-- The rosters the dataset actually claims, and the one place L3 should read
-- them from. Every exclusion is applied here exactly once, so a consumer cannot
-- forget one: disabled videos are gone, and only statuses that carry a settled
-- roster survive -- `unverifiable` and `not_a_team` store no members and so
-- would contribute nothing but a row of NULLs anyway.
CREATE OR REPLACE VIEW truth_export AS
SELECT t.seq, t.video_id, t.start_frame, t.end_frame, t.status, t.reviewed_at,
       m.sid, m.slot_index, m.slot_source, m.level, m.star,
       o.sequence_id, o.sequence_kind
FROM truth_current t
JOIN video_enabled v ON v.video_id = t.video_id
JOIN segment s ON s.video_id = t.video_id
              AND s.start_frame = t.start_frame
              AND s.end_frame = t.end_frame
JOIN truth_member m ON m.seq = t.seq
LEFT JOIN sequence_override_current o
  ON o.video_id = t.video_id
 AND o.start_frame = t.start_frame
 AND o.end_frame = t.end_frame
WHERE t.status IN ('confirmed', 'corrected')
  AND NOT s.needs_rereview
  AND s.last_seen_run = v.last_seen_run;
"""


def connect(path: str | Path, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open the L2 store, creating and migrating the schema when writable."""
    path = Path(path)
    if not read_only:
        path.parent.mkdir(parents=True, exist_ok=True)
    try:
        connection = duckdb.connect(str(path), read_only=read_only)
    except duckdb.IOException as error:
        # DuckDB takes an exclusive OS lock on the file, so `review-serve` and
        # `review-ingest` cannot both hold the store. The raw message names a
        # PID and nothing else, which is not actionable.
        raise RuntimeError(
            f"review store {path} is locked by another process -- "
            f"`review-serve` keeps the store up to date itself, so stop it "
            f"before running `review-ingest` or a second server."
        ) from error
    if not read_only:
        connection.execute(DDL)
        for statement in MIGRATIONS:
            connection.execute(statement)
        connection.execute(VIEWS)
        existing = connection.execute(
            "SELECT max(schema_version) FROM review_meta").fetchone()
        version = existing[0] if existing is not None else None
        if version is None:
            connection.execute(
                "INSERT INTO review_meta VALUES (?, now())", [SCHEMA_VERSION])
        elif version < SCHEMA_VERSION:
            # `CREATE TABLE IF NOT EXISTS` cannot retrofit CHECK constraints, so
            # an older store would keep the weaker guarantees while reporting
            # the new version. L2 is cheap to rebuild from L1; silently running
            # on a half-migrated store is not.
            connection.close()
            raise RuntimeError(
                f"review store {path} is schema v{version}, this build needs "
                f"v{SCHEMA_VERSION}. Delete it and re-run review-ingest "
                f"(any truth rows must be exported first).")
    return connection


__all__ = ["DDL", "MIGRATIONS", "SCHEMA_VERSION", "VIEWS", "connect"]

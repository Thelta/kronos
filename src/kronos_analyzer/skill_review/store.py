"""Small transactional store, separate from irreplaceable roster truth."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from datetime import datetime, timezone


def now():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "review.sqlite3"
        with self.db() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS videos (
                    video TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, complete INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS candidates (
                    id TEXT PRIMARY KEY, video TEXT NOT NULL, fingerprint TEXT NOT NULL,
                    payload TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'pending', label TEXT, reason TEXT NOT NULL DEFAULT '',
                    revision INTEGER NOT NULL DEFAULT 0);
                CREATE INDEX IF NOT EXISTS candidate_queue ON candidates(active,status,video,id);
                CREATE TABLE IF NOT EXISTS history (
                    seq INTEGER PRIMARY KEY, candidate TEXT NOT NULL, previous TEXT NOT NULL,
                    current TEXT NOT NULL, created TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS jobs (
                    id INTEGER PRIMARY KEY, kind TEXT NOT NULL, state TEXT NOT NULL,
                    message TEXT NOT NULL, created TEXT NOT NULL, updated TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS diagnostics (
                    seq INTEGER PRIMARY KEY, job INTEGER NOT NULL, video TEXT, message TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS media (id TEXT PRIMARY KEY, path TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS exports (id TEXT PRIMARY KEY, path TEXT NOT NULL, created TEXT NOT NULL);
            """)
            db.execute("UPDATE jobs SET state='interrupted',message='Interrupted; prepare again to resume' WHERE state='running'")

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def settings(self):
        with self.db() as db:
            return {r['key']: json.loads(r['value']) for r in db.execute('SELECT * FROM settings')}

    def save_settings(self, values):
        with self.db() as db:
            db.executemany('INSERT OR REPLACE INTO settings VALUES (?,?)',
                           [(k, json.dumps(v)) for k, v in values.items()])

    def sync_videos(self, fingerprints):
        """Invalidate changed inputs before any new crops are published."""
        with self.db() as db:
            db.execute('UPDATE candidates SET active=0')
            for video, fingerprint in fingerprints.items():
                old = db.execute('SELECT fingerprint FROM videos WHERE video=?', [video]).fetchone()
                if old is None or old[0] != fingerprint:
                    db.execute('INSERT OR REPLACE INTO videos VALUES (?,?,0)', [video, fingerprint])
                db.execute('UPDATE candidates SET active=1 WHERE video=? AND fingerprint=?', [video, fingerprint])

    def completed(self, video, fingerprint):
        with self.db() as db:
            row = db.execute('SELECT complete FROM videos WHERE video=? AND fingerprint=?', [video, fingerprint]).fetchone()
            return bool(row and row[0])

    def publish_video(self, video, fingerprint, candidates):
        with self.db() as db:
            for item in candidates:
                db.execute('INSERT OR IGNORE INTO candidates(id,video,fingerprint,payload,label) VALUES (?,?,?,?,?)',
                           [item['id'], video, fingerprint, json.dumps(item), item.get('proposed')])
            db.execute('UPDATE videos SET complete=1 WHERE video=? AND fingerprint=?', [video, fingerprint])

    def page(self, status='pending', offset=0, video='', limit=24):
        if status not in {'pending', 'accepted', 'rejected', 'skipped', 'unresolved', 'all'}:
            raise ValueError('Unknown status filter')
        clauses, args = ['active=1'], []
        if status == 'unresolved':
            clauses += ["status='pending'", 'label IS NULL']
        elif status != 'all':
            clauses += ['status=?']; args += [status]
        if video:
            clauses += ['video=?']; args += [video]
        where = ' AND '.join(clauses)
        with self.db() as db:
            total = db.execute('SELECT count(*) FROM candidates WHERE '+where, args).fetchone()[0]
            rows = db.execute('SELECT * FROM candidates WHERE '+where+' ORDER BY video,json_extract(payload,\'$.start_frame\'),json_extract(payload,\'$.frame_index\'),id LIMIT ? OFFSET ?', args+[min(24,max(1,limit)),max(0, offset)]).fetchall()
        return [self.unpack(r) for r in rows], total

    @staticmethod
    def unpack(row):
        result = json.loads(row['payload'])
        result.update({k: row[k] for k in ('status', 'label', 'reason', 'revision')})
        return result

    def decide(self, edits):
        """Optimistic revisions make stale pages and repeated POSTs harmless."""
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            for edit in edits:
                row = db.execute('SELECT * FROM candidates WHERE id=? AND active=1', [edit['id']]).fetchone()
                if not row or row['revision'] != edit['revision']:
                    raise ValueError('This page changed. Refresh before saving.')
                before = {k: row[k] for k in ('status', 'label', 'reason')}
                if edit['action'] == 'undo':
                    previous = db.execute('SELECT previous FROM history WHERE candidate=? ORDER BY seq DESC LIMIT 1', [row['id']]).fetchone()
                    if not previous:
                        raise ValueError('No previous decision to restore')
                    after = json.loads(previous[0])
                elif json.loads(row['payload']).get('category') == 'missing':
                    from .detector_review import validate_boxes
                    action=edit['action'];label=row['label'];reason=edit.get('reason','')
                    if action in {'label','accepted'}:
                        if 'boxes' not in edit:
                            raise ValueError('Submit the displayed thumbnail boxes')
                        boxes=validate_boxes(edit['boxes'])
                        if action=='accepted' and edit.get('complete') is not True:
                            raise ValueError('Confirm that all visible portraits are boxed')
                        label=json.dumps(dict(boxes=boxes,complete=action=='accepted'))
                    elif action not in {'skipped','rejected'}:
                        raise ValueError('Unknown decision')
                    if action=='rejected' and reason not in {'bad_crop','unreadable','source_mismatch'}:
                        raise ValueError('Choose a rejection reason')
                    after=dict(status='pending' if action=='label' else action,label=label,reason=reason)
                else:
                    label = edit.get('label', row['label'])
                    valid = {m.get('label_id') or m.get('skill_card_id') for m in json.loads(row['payload'])['matches']}
                    if label is not None and label not in valid:
                        raise ValueError('Choose a roster-valid card')
                    action = edit['action']
                    if action not in {'accepted', 'rejected', 'skipped', 'label'}:
                        raise ValueError('Unknown decision')
                    if action == 'accepted' and not label:
                        raise ValueError('Unresolved crops require a card selection')
                    reason = edit.get('reason', '')
                    if action == 'rejected' and reason not in {'bad_crop', 'unreadable', 'incorrect_roster', 'missing_card', 'source_mismatch'}:
                        raise ValueError('Choose a rejection reason')
                    after = dict(status='pending' if action == 'label' else action, label=label, reason=reason)
                db.execute('INSERT INTO history(candidate,previous,current,created) VALUES (?,?,?,?)',
                           [row['id'], json.dumps(before), json.dumps(after), now()])
                db.execute('UPDATE candidates SET status=?,label=?,reason=?,revision=revision+1 WHERE id=?',
                           [after['status'], after['label'], after['reason'], row['id']])

    def accepted(self):
        with self.db() as db:
            result = []
            for r in db.execute("SELECT * FROM candidates WHERE active=1 AND status='accepted' ORDER BY video,id"):
                item = self.unpack(r)
                item['history'] = [dict(h) for h in db.execute('SELECT seq,previous,current,created FROM history WHERE candidate=? ORDER BY seq', [r['id']])]
                result.append(item)
            return result

    def register_media(self, key, path):
        path = Path(path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('Media must be inside review workspace')
        with self.db() as db:
            db.execute('INSERT OR REPLACE INTO media VALUES (?,?)', [key, str(path)])
        return key

    def media(self, key):
        with self.db() as db:
            row = db.execute('SELECT path FROM media WHERE id=?', [key]).fetchone()
        if not row:
            raise FileNotFoundError(key)
        path = Path(row[0]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('Invalid media location')
        return path

    def job(self, kind):
        with self.db() as db:
            return db.execute('INSERT INTO jobs(kind,state,message,created,updated) VALUES (?,\'running\',\'Starting\',?,?)', [kind, now(), now()]).lastrowid

    def progress(self, job, message, state='running'):
        with self.db() as db:
            db.execute('UPDATE jobs SET message=?,state=?,updated=? WHERE id=?', [message, state, now(), job])

    def diagnostic(self, job, video, message):
        with self.db() as db:
            db.execute('INSERT INTO diagnostics(job,video,message) VALUES (?,?,?)', [job, video, message])

    def status(self):
        with self.db() as db:
            job = db.execute('SELECT * FROM jobs ORDER BY id DESC LIMIT 1').fetchone()
            return dict(job=dict(job) if job else None,
                        counts={r[0]: r[1] for r in db.execute('SELECT status,count(*) FROM candidates WHERE active=1 GROUP BY status')},
                        videos=[r[0] for r in db.execute('SELECT DISTINCT video FROM candidates WHERE active=1 ORDER BY video')],
                        diagnostics=[dict(r) for r in db.execute('SELECT * FROM diagnostics ORDER BY seq DESC LIMIT 100')],
                        exports=[dict(r) for r in db.execute('SELECT * FROM exports ORDER BY created DESC LIMIT 10')])

"""One localhost server for preparation, review, and export."""
from __future__ import annotations

import json
import mimetypes
from pathlib import Path
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .engine import Cancelled, prepare, export_dataset
from .store import Store

DEFAULTS = dict(review_store='outputs/roster-review/S89.duckdb',
                canonical_cache='D:/kronos-training/skill_canonical/skill_embeddings.duckdb')


class App:
    def __init__(self, root):
        self.store = Store(root)
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.worker = None
        self.pages = {}
        self.page_lock = threading.Lock()

    def settings(self):
        return {k: self.store.settings().get(k, v) for k, v in DEFAULTS.items()}

    def start(self, kind, values=None):
        if not self.lock.acquire(blocking=False):
            raise ValueError('A job is already running. Review completed batches while it finishes.')
        try:
            settings = self.settings()
            if kind == 'prepare':
                for key in DEFAULTS:
                    value = str((values or {}).get(key, settings[key])).strip()
                    if not value:
                        raise ValueError(f'{key} is required')
                    settings[key] = str(Path(value).resolve())
                self.store.save_settings(settings)
            elif kind != 'export':
                raise ValueError('Unknown job')
            # Freeze decisions on the requesting thread, before the worker starts.
            accepted = self.store.accepted() if kind == 'export' else None
            job = self.store.job(kind)
            self.cancel.clear()
            def run():
                try:
                    if kind == 'prepare':
                        prepare(self.store, settings, job, self.cancel)
                    else:
                        export_dataset(self.store, settings, job, self.cancel, accepted)
                except Cancelled as exc:
                    self.store.progress(job, str(exc), 'cancelled')
                except Exception as exc:
                    self.store.diagnostic(job, None, f'{type(exc).__name__}: {exc}')
                    self.store.progress(job, str(exc), 'failed')
                finally:
                    self.lock.release()
            self.worker = threading.Thread(target=run, daemon=True)
            self.worker.start()
        except Exception:
            self.lock.release()
            raise

    def page(self, query):
        items, total = self.store.page(query.get('status', ['pending'])[0],
                                      int(query.get('offset', ['0'])[0]), query.get('video', [''])[0])
        token = secrets.token_urlsafe(24)
        with self.page_lock:
            self.pages[token] = {i['id']: i['revision'] for i in items}
            while len(self.pages) > 256:
                self.pages.pop(next(iter(self.pages)))
        return dict(items=items, total=total, page_token=token)

    def decide(self, payload):
        edits = payload.get('edits', [])
        if not edits or len(edits) > 24:
            raise ValueError('Select between 1 and 24 displayed crops')
        with self.page_lock:
            page = self.pages.get(payload.get('page_token'), {})
            if len({e['id'] for e in edits}) != len(edits) or any(page.get(e['id']) != e.get('revision') for e in edits):
                raise ValueError('Only crops from the displayed page can be changed. Refresh the page.')
            self.store.decide(edits)
            self.pages.pop(payload['page_token'], None)


def make_server(app, host='127.0.0.1', port=8732):
    if host not in {'127.0.0.1', 'localhost', '::1'}:
        raise ValueError('Skill review is a local app; bind to localhost')

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, data, mime='application/json', code=200):
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            self.end_headers()
            self.wfile.write(data)

        def json(self, payload, code=200):
            self.send(json.dumps(payload).encode(), 'application/json', code)

        def valid_host(self):
            return self.headers.get('Host', '').split(':')[0] in {'127.0.0.1', 'localhost'}

        def do_GET(self):
            if not self.valid_host():
                self.send_error(403); return
            route = urlparse(self.path)
            try:
                if route.path == '/':
                    content = Path(__file__).with_name('index.html').read_text(encoding='utf-8')
                    self.send(content.replace('__TOKEN__', app.token).encode(), 'text/html; charset=utf-8')
                elif route.path == '/api/status':
                    self.json(dict(app.store.status(), settings=app.settings(), running=app.lock.locked()))
                elif route.path == '/api/candidates':
                    self.json(app.page(parse_qs(route.query)))
                elif route.path.startswith('/media/'):
                    self.file(app.store.media(route.path.removeprefix('/media/')))
                elif route.path.startswith('/exports/'):
                    key = route.path.removeprefix('/exports/')
                    with app.store.db() as db:
                        row = db.execute('SELECT path FROM exports WHERE id=?', [key]).fetchone()
                    if not row:
                        raise FileNotFoundError(key)
                    path = Path(row[0]).resolve()
                    if not path.is_relative_to(app.store.root / 'exports'):
                        raise ValueError('Invalid export location')
                    self.file(path, download=True)
                else:
                    self.send_error(404)
            except FileNotFoundError:
                self.json(dict(error='File not found'), 404)
            except (ValueError, KeyError, TypeError) as exc:
                self.json(dict(error=str(exc)), 400)
            except Exception as exc:
                self.json(dict(error=str(exc)), 500)

        def file(self, path, download=False):
            with path.open('rb') as handle:
                self.send_response(200)
                self.send_header('Content-Type', mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
                self.send_header('Content-Length', str(path.stat().st_size))
                self.send_header('X-Content-Type-Options', 'nosniff')
                if download:
                    self.send_header('Content-Disposition', f'attachment; filename="skill-training-{path.name}"')
                self.end_headers()
                while chunk := handle.read(1024*1024):
                    self.wfile.write(chunk)

        def do_POST(self):
            if not self.valid_host() or self.headers.get('X-Review-Token') != app.token:
                self.send_error(403); return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 65536:
                    raise ValueError('Invalid request size')
                payload = json.loads(self.rfile.read(length))
                if self.path == '/api/prepare':
                    app.start('prepare', payload)
                elif self.path == '/api/export':
                    app.start('export')
                elif self.path == '/api/cancel':
                    app.cancel.set()
                elif self.path == '/api/decisions':
                    app.decide(payload)
                else:
                    self.send_error(404); return
                self.json(dict(ok=True))
            except (ValueError, KeyError, TypeError) as exc:
                self.json(dict(error=str(exc)), 400)
            except Exception as exc:
                self.json(dict(error=str(exc)), 500)

    return ThreadingHTTPServer((host, port), Handler)


def serve(root, *, host='127.0.0.1', port=8732):
    # Hold an OS lock so a second server cannot reset an active workspace's jobs.
    root = Path(root).resolve(); root.mkdir(parents=True, exist_ok=True)
    with (root / 'server.lock').open('a+b') as lock:
        lock.seek(0); lock.write(b'0'); lock.flush(); lock.seek(0)
        try:
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except ImportError:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        app = App(root)
        server = make_server(app, host, port)
        print(f'Skill training review: http://{host}:{server.server_port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            app.cancel.set()
            if app.worker:
                app.worker.join(timeout=10)
            server.server_close()

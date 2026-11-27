"""Batched preparation and reproducible exports, with no source-store writes."""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile
from types import SimpleNamespace
from uuid import uuid4
import zipfile

from .store import now

VERSION = 1


class Cancelled(Exception):
    pass


def check_cancel(cancel):
    if cancel.is_set():
        raise Cancelled('Cancelled; completed videos and decisions are saved')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def file_hash(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def stamp(path):
    path = Path(path).resolve()
    stat = path.stat()
    return dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def roster_snapshot(review_path):
    import duckdb
    from ..reviewed_export import _review_rows
    result = []
    with duckdb.connect(str(Path(review_path).resolve()), read_only=True) as db:
        db.execute('BEGIN TRANSACTION')
        for video, analysis, media in db.execute('SELECT video_id,source_path,video_path FROM video_enabled ORDER BY video_id').fetchall():
            teams = []
            for bounds, row in _review_rows(db, video).items():
                if not row['is_current'] or row['needs_rereview'] or row['status'] not in {'confirmed', 'corrected'}:
                    continue
                members = sorted(str(r[0]) for r in db.execute('SELECT sid FROM truth_member WHERE seq=?', [row['seq']]).fetchall())
                if members:
                    teams.append(dict(start=bounds[0], end=bounds[1], seq=row['seq'], members=members))
            if teams:
                result.append(dict(video=video, analysis=analysis, media=media, teams=sorted(teams, key=lambda t: t['start'])))
        db.execute('COMMIT')
    return result


def rank_embeddings(embeddings, index, allowed):
    """Return unique-card rankings and an explicit unresolved reason per query."""
    import numpy as np
    groups = defaultdict(list)
    for i, record in enumerate(index.records):
        if record.skill_card_id in allowed:
            groups[record.skill_card_id].append(i)
    cards = sorted(groups)
    indices = [i for card in cards for i in groups[card]]
    offsets = {}; cursor = 0
    for card in cards:
        offsets[card] = (cursor, cursor + len(groups[card])); cursor += len(groups[card])
    output = []
    # At most 256 query vectors times the small roster gallery, never a corpus matrix.
    for start in range(0, len(embeddings), 256):
        batch = embeddings[start:start+256]
        valid, queries = [], []
        for pos, embedding in enumerate(batch):
            try:
                q = np.asarray(embedding, dtype=np.float32)
                norm = float(np.linalg.norm(q))
                good = q.shape == (index.metadata.embedding_dim,) and np.isfinite(q).all() and norm > 0
            except (ValueError, TypeError):
                good = False
            if good:
                valid.append(pos); queries.append(q / norm)
        scores = np.asarray(queries) @ index.embeddings[indices].T if queries and indices else None
        by_pos = {pos: scores[i] for i, pos in enumerate(valid)} if scores is not None else {}
        for pos in range(len(batch)):
            row = by_pos.get(pos)
            matches = []
            for card in cards:
                left, right = offsets[card]
                local = int(np.argmax(row[left:right])) if row is not None else 0
                ordinal = groups[card][local]
                record = index.records[ordinal]
                matches.append(dict(skill_card_id=card, character_id=record.character_id,
                                    similarity=float(row[left+local]) if row is not None else None,
                                    record_index=ordinal))
            matches.sort(key=lambda m: (-(m['similarity'] if m['similarity'] is not None else -2), m['skill_card_id']))
            reason = 'no_viable_cards' if not matches else ('invalid_embedding' if row is None else '')
            if not reason and len(matches) > 1 and matches[0]['similarity'] == matches[1]['similarity']:
                reason = 'tied_winners'
            output.append((matches, reason))
    return output


def representative_key(item):
    slot = item['x_slot']
    if slot not in (0, 1, 2):
        slot = (item['frame_index'], item['detection_index'])
    return (item['start_frame'], item['end_frame'], item['video_time_ms']//1000,
            slot, item['original'], item['proposed'])


def validate_preprocessing(meta, index):
    for key in ('embedding_dim', 'image_size', 'input_layout', 'input_color'):
        if key not in meta or meta[key] != getattr(index.metadata, key):
            raise ValueError(f'Analysis and gallery preprocessing differ: {key}')
    for key in ('input_mean', 'input_std'):
        saved = json.loads(meta.get(key+'_json') or 'null')
        expected = getattr(index.metadata, key)
        if saved is None or len(saved) != len(expected) or any(
                not math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-8)
                for a, b in zip(saved, expected)):
            raise ValueError(f'Analysis and gallery preprocessing differ: {key}')


def extract_crop(frame, item, aspect):
    from ..raid_skills import _crop_detection_for_recognition
    left, top, right, bottom = item['roi']
    height, width = frame.shape[:2]
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError('ROI is outside the source frame')
    x1, y1, x2, y2 = item['box']
    if not all(math.isfinite(x) for x in item['box']) or x2 <= x1 or y2 <= y1:
        raise ValueError('Invalid detection box')
    detection = SimpleNamespace(x1=x1-left, y1=y1-top, x2=x2-left, y2=y2-top)
    crop = _crop_detection_for_recognition(frame[top:bottom, left:right], detection, aspect)
    if crop is None or not crop.size:
        raise ValueError('Empty recognition crop')
    return crop


def prepare(store, settings, job, cancel):
    import duckdb
    from ..canonical_embedding_cache import load_canonical_embedding_cache
    from ..roster_review.join import load_join

    store.progress(job, 'Snapshotting reviewed rosters and checking assets')
    snapshot = roster_snapshot(settings['review_store'])
    if not snapshot:
        raise ValueError('No eligible reviewed teams')
    join = load_join()
    source_cache = Path(settings['canonical_cache']).resolve()
    cache_stamp = stamp(source_cache)
    cache_hash = file_hash(source_cache)
    sources = []
    for number, source in enumerate(snapshot, 1):
        check_cancel(cancel)
        store.progress(job, f'Checking source {number}/{len(snapshot)}: {source["video"]}')
        try:
            source = dict(source, analysis_stamp=stamp(source['analysis']), video_stamp=stamp(source['media']),
                          analysis_hash=file_hash(source['analysis']))
            source['fingerprint'] = digest([VERSION, source, cache_hash,
                                             sorted((p, r.sid) for p, r in join.portraits.items())])
            sources.append(source)
        except (OSError, ValueError) as exc:
            store.diagnostic(job, source['video'], str(exc))
    store.sync_videos({s['video']: s['fingerprint'] for s in sources})
    snapshot_path = store.root / f'snapshot-{job}.json'
    snapshot_path.write_text(json.dumps(dict(settings=settings, cache_hash=cache_hash, sources=sources), indent=2), encoding='utf-8')
    store.save_settings(dict(snapshot=str(snapshot_path)))
    indexes = {}
    failures = 0
    for number, source in enumerate(sources, 1):
        check_cancel(cancel)
        video = source['video']
        if store.completed(video, source['fingerprint']):
            store.progress(job, f'{number}/{len(sources)} videos: {video} already prepared')
            continue
        store.progress(job, f'{number}/{len(sources)} videos: matching {video}')
        try:
            with duckdb.connect(str(Path(source['analysis']).resolve()), read_only=True) as db:
                row = db.execute('SELECT * FROM analysis_run').fetchone()
                meta = dict(zip([x[0] for x in db.description], row))
                from ..analysis_store import ANALYSIS_STORE_SCHEMA_VERSION
                if meta.get('schema_version') != ANALYSIS_STORE_SCHEMA_VERSION:
                    raise ValueError('Unsupported analysis schema; regenerate analysis using the native-state skill model')
                model_hash = meta.get('skill_model_sha256')
                if not model_hash:
                    raise ValueError('Analysis has no skill model fingerprint')
                if model_hash not in indexes:
                    indexes[model_hash] = load_canonical_embedding_cache(source_cache,
                        expected_model_sha256=model_hash, expected_model_kind='skill')
                index = indexes[model_hash]
                if index.metadata.canonical_source_sha256 != meta.get('canonical_source_sha256'):
                    raise ValueError('Analysis and gallery canonical fingerprints differ')
                validate_preprocessing(meta, index)
                config = json.loads(meta.get('raid_skill_config_json') or '{}')
                aspect = float(config.get('canonical_card_width', 224)) / float(config.get('canonical_card_height', 176))
                if not math.isfinite(aspect) or aspect <= 0:
                    raise ValueError('Invalid recognition crop aspect ratio')
                card_sids = {r.skill_card_id: resolution.sid for r in index.records
                             if r.skill_card_id and (resolution := join.sid_for_portrait(r.skill_card_id))}
                candidates = []; seen = set()
                for team in source['teams']:
                    allowed = {card for card, sid in card_sids.items() if sid in team['members']}
                    missing = set(team['members']) - {card_sids[c] for c in allowed}
                    if missing:
                        store.diagnostic(job, video, f'Roster members without canonical cards: {sorted(missing)}')
                    cursor = db.execute('''SELECT frame_index,video_time_ms,detection_index,
                        roi_left,roi_top,roi_right,roi_bottom,box_x1,box_y1,box_x2,box_y2,
                        skill_card_id,character_id,similarity,x_slot,rejection_reason,embedding
                        FROM skill_detections WHERE frame_index BETWEEN ? AND ? AND NOT empty_flag
                        ORDER BY frame_index,detection_index''', [team['start'], team['end']])
                    while rows := cursor.fetchmany(1024):
                        check_cancel(cancel)
                        conflicts = [r for r in rows if r[11] not in allowed]
                        rankings = rank_embeddings([r[16] for r in conflicts], index, allowed)
                        for row, (matches, reason) in zip(conflicts, rankings):
                            if missing:
                                reason = 'incomplete_roster_gallery'
                            proposed = matches[0]['skill_card_id'] if matches and not reason else None
                            item = dict(video=video, start_frame=team['start'], end_frame=team['end'],
                                truth_seq=team['seq'], roster=team['members'], frame_index=row[0],
                                video_time_ms=row[1], detection_index=row[2], roi=list(row[3:7]), box=list(row[7:11]),
                                original=row[11], original_character=row[12], original_similarity=row[13],
                                x_slot=row[14], detection_rejection=row[15], proposed=proposed,
                                unresolved_reason=reason, matches=matches,
                                margin=(matches[0]['similarity']-matches[1]['similarity']) if not reason and len(matches)>1 else None,
                                fingerprint=source['fingerprint'], model_sha256=model_hash,
                                canonical_source_sha256=index.metadata.canonical_source_sha256,
                                canonical_cache_sha256=cache_hash, aspect_ratio=aspect,
                                preprocessing_signature=index.metadata.preprocessing_signature,
                                analysis_stamp=source['analysis_stamp'], analysis_hash=source['analysis_hash'],
                                video_stamp=source['video_stamp'])
                            key = representative_key(item)
                            if key in seen:
                                continue
                            seen.add(key)
                            item['id'] = digest([source['fingerprint'], team['start'], team['end'], row[0], row[2]])[:32]
                            candidates.append(item)
            # The database is closed before video decoding or reference extraction.
            store.progress(job, f'{number}/{len(sources)} videos: extracting {len(candidates)} crops from {video}')
            candidates = materialize(store, source, candidates, index, aspect, cancel,
                lambda done, total: store.progress(job, f'{number}/{len(sources)} videos: {video}, crops {done}/{total}'))
            if stamp(source['analysis']) != source['analysis_stamp'] or stamp(source['media']) != source['video_stamp']:
                raise ValueError('Source changed during preparation; prepare again')
            if stamp(source_cache) != cache_stamp:
                raise ValueError('Canonical cache changed during preparation')
            store.publish_video(video, source['fingerprint'], candidates)
        except Cancelled:
            raise
        except Exception as exc:
            failures += 1
            store.diagnostic(job, video, f'{type(exc).__name__}: {exc}')
    failed = failures + len(snapshot) - len(sources)
    store.progress(job, f'Preparation finished: {len(sources)-failures}/{len(snapshot)} videos ready; {failed} failed. See diagnostics.', 'completed')


def materialize(store, source, candidates, index, aspect, cancel, progress):
    import cv2
    directory = store.root / 'images'
    directory.mkdir(exist_ok=True)
    reference_dir = store.root / 'references'
    reference_dir.mkdir(exist_ok=True)
    capture = cv2.VideoCapture(source['media'])
    if not capture.isOpened():
        raise ValueError('Cannot decode source video')
    current_frame = -1; frame = None; output = []; duplicates = set()
    try:
        with ExitStack() as stack:
            archives = {}
            for number, item in enumerate(sorted(candidates, key=lambda c: (c['frame_index'], c['detection_index'])), 1):
                check_cancel(cancel)
                target = item['frame_index']
                if target != current_frame:
                    if current_frame < 0 or target-current_frame > 300:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, target)
                    else:
                        for _ in range(target-current_frame-1):
                            if not capture.grab():
                                raise ValueError(f'Cannot advance to frame {target}')
                    ok, frame = capture.read()
                    if not ok:
                        raise ValueError(f'Cannot decode frame {target}')
                    current_frame = target
                try:
                    crop = extract_crop(frame, item, aspect)
                except ValueError as exc:
                    item['crop_error'] = str(exc)
                    # Failed geometry cannot become a training sample.
                    raise ValueError(f'{item["id"]}: {exc}') from exc
                ok, encoded = cv2.imencode('.png', crop)
                if not ok:
                    raise ValueError('Cannot encode crop')
                data = encoded.tobytes(); checksum = hashlib.sha256(data).hexdigest()
                key = (item['start_frame'], item['end_frame'], item['proposed'], checksum)
                if key in duplicates:
                    continue
                duplicates.add(key)
                image_path = directory / f'{item["id"]}.png'
                image_path.write_bytes(data)
                context_path = directory / f'{item["id"]}-context.jpg'
                if not cv2.imwrite(str(context_path), frame):
                    raise ValueError('Cannot encode frame context')
                item.update(crop_hash=checksum, width=crop.shape[1], height=crop.shape[0],
                            image_dimensions=[frame.shape[1], frame.shape[0]],
                            crop_media=store.register_media(item['id'], image_path),
                            context_media=store.register_media(item['id']+'-context', context_path))
                for match in item['matches']:
                    record = index.records[match['record_index']]
                    ref_id = digest([index.metadata.canonical_source_sha256, record.ordinal, record.member_name])[:32]
                    suffix = Path(record.member_name).suffix.lower()
                    if suffix not in {'.png', '.jpg', '.jpeg', '.webp'}:
                        raise ValueError('Unsupported canonical image format')
                    ref_path = reference_dir / (ref_id+suffix)
                    if not ref_path.exists():
                        if record.shard_path not in archives:
                            archives[record.shard_path] = stack.enter_context(tarfile.open(record.shard_path, 'r:'))
                        member = archives[record.shard_path].extractfile(record.member_name)
                        if member is None:
                            raise ValueError('Canonical reference is missing')
                        with member:
                            ref_path.write_bytes(member.read())
                    match['reference_media'] = store.register_media(ref_id, ref_path)
                output.append(item)
                if number % 24 == 0:
                    progress(number, len(candidates))
    finally:
        capture.release()
    return output


def assign_splits(items):
    """Union duplicate images across videos before hashing a group to a split."""
    parent = {i['video']: i['video'] for i in items}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    hashes = {}
    for item in items:
        video = item['video']; other = hashes.setdefault(item['crop_hash'], video)
        a, b = find(video), find(other)
        parent[max(a, b)] = min(a, b)
    result = {}
    for video in parent:
        group = find(video)
        bucket = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
        result[video] = dict(group=group, split='train' if bucket < 80 else ('val' if bucket < 90 else 'test'))
    return result


def validate_sources(items, settings):
    current = {s['video']: s for s in roster_snapshot(settings['review_store'])}
    checked = set()
    for item in items:
        source = current.get(item['video'])
        if not source or not any(t['start']==item['start_frame'] and t['end']==item['end_frame'] and
                t['seq']==item['truth_seq'] and t['members']==item['roster'] for t in source['teams']):
            raise ValueError('Reviewed roster changed. Prepare review again before exporting.')
        if item['video'] not in checked:
            if stamp(source['analysis']) != item['analysis_stamp'] or stamp(source['media']) != item['video_stamp'] or file_hash(source['analysis']) != item['analysis_hash']:
                raise ValueError('Source changed. Prepare review again before exporting.')
            checked.add(item['video'])


def export_dataset(store, settings, job, cancel, items, *, category='skill'):
    from kronos_shared.synthetic import SkillClassificationRow
    if not items:
        raise ValueError('Accept at least one crop before exporting')
    if category == 'thumbnail':
        from .thumbnail import validate_sources as validate_thumbnail_sources
        validate_thumbnail_sources(items, settings)
    elif category == 'stars':
        from .star_review import validate_sources as validate_star_sources
        validate_star_sources(items, settings)
    elif category == 'skill':
        validate_sources(items, settings)
    else:
        raise ValueError('Unknown training category')
    check_cancel(cancel)
    splits = assign_splits(items)
    # Conflicting labels for identical pixels must not silently enter training.
    labels = defaultdict(set)
    for item in items:
        labels[item['crop_hash']].add(item['label'])
    if any(len(v)>1 for v in labels.values()):
        raise ValueError('Identical crops have conflicting accepted labels. Resolve them before export.')
    export_id = uuid4().hex
    root = store.root / 'exports' / export_id
    root.mkdir(parents=True)
    image_dir = root / 'images'; image_dir.mkdir()
    manifest = []; provenance = []; seen = set()
    with ExitStack() as stack:
        shard = None
        for number, item in enumerate(items, 1):
            check_cancel(cancel)
            store.progress(job, f'Exporting accepted crop {number}/{len(items)}')
            data = store.media(item['crop_media']).read_bytes()
            if hashlib.sha256(data).hexdigest() != item['crop_hash']:
                raise ValueError('Saved crop checksum changed')
            key = (item['crop_hash'], item['label'])
            provenance.append(dict(item, split=splits[item['video']], exported=key not in seen))
            if key in seen:
                continue
            seen.add(key)
            selected = next(m for m in item['matches'] if (m.get('label_id') or m.get('skill_card_id'))==item['label'])
            name = f'images/{item["id"]}.png'
            common = dict(image_path=name, subset=splits[item['video']]['split'],
                mode='real', character_id=selected['character_id'], assist=False, seed=0,
                card_box=[0,0,item['width'],item['height']], portrait_box=[0,0,item['width'],item['height']],
                source_split=splits[item['video']]['split'])
            if category in {'thumbnail', 'stars'}:
                from kronos_shared.synthetic import SyntheticClassificationRow
                row = SyntheticClassificationRow(**common, background_kind='real_thumbnail',
                    portrait_path=None, attack_type=None, role=None, level=None,
                    star_value=selected['star_value'] if category == 'stars' else None,
                    star_color=selected['star_color'] if category == 'stars' else None,
                    identity_only=category == 'thumbnail', stars_only=category == 'stars')
            else:
                row = SkillClassificationRow(**common, background_kind='real_video', skill_card_id=item['label'],
                    card_source='reviewed_real', render_mode=None)
            payload = row.to_dict(); manifest.append(payload)
            (root/name).write_bytes(data)
            if (len(manifest)-1)%1000 == 0:
                if shard is not None:
                    shard.close()
                prefix = 'portrait-stars' if category == 'stars' else 'portrait-real' if category == 'thumbnail' else 'skill-real'
                shard = stack.enter_context(tarfile.open(root/f'{prefix}-{(len(manifest)-1)//1000:06d}.tar', 'w'))
            for suffix, content in [('png', data), ('json', json.dumps(payload).encode())]:
                info = tarfile.TarInfo(f'{item["id"]}.{suffix}'); info.size = len(content)
                shard.addfile(info, io.BytesIO(content))
    (root/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in manifest), encoding='utf-8')
    (root/'provenance.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in provenance), encoding='utf-8')
    (root/'dataset.json').write_text(json.dumps(dict(version=VERSION, created=now(), samples=len(manifest),
        splits=splits, category=category, supplemental=True, requires='Combine with synthetic empty examples and the canonical gallery'), indent=2), encoding='utf-8')
    bundle = root.with_suffix('.zip')
    with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(root.rglob('*')):
            check_cancel(cancel)
            if path.is_file():
                archive.write(path, str(path.relative_to(root)))
    with store.db() as db:
        db.execute('INSERT INTO exports VALUES (?,?,?)', [export_id, str(bundle), now()])
    store.progress(job, f'Exported {len(manifest)} unique crops. Download is ready.', 'completed')

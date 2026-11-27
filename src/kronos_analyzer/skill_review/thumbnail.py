"""Image-grounded thumbnail identity candidates, behind the shared review UI.

No team-count guessing, detector reruns, or propagation of gameplay star labels.
Thumbnail embeddings are not stored in L1, so only the portrait model is rerun.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

from .engine import Cancelled, check_cancel, digest, file_hash, rank_embeddings, roster_snapshot

VERSION = 1


def align_rows(rows, teams):
    """Require a unique roster majority; thumbnail order can differ from gameplay.

    Only recognized identities anchor alignment. Unresolved predictions cannot
    select the roster that will subsequently be used to correct them.
    """
    proposals = {}
    for row_index, slots in rows.items():
        recognized = {str(s['student_id']) for s in slots
                      if s.get('state') == 'recognized' and s.get('student_id') is not None}
        scores = [len(recognized & set(t['members'])) for t in teams]
        if not scores:
            continue
        best = max(scores)
        winners = [i for i, score in enumerate(scores) if score == best]
        if len(winners) == 1 and best >= max(3, len(teams[winners[0]]['members']) // 2 + 1):
            proposals[row_index] = winners[0]
    uses = Counter(proposals.values())
    return {row: teams[index] for row, index in proposals.items() if uses[index] == 1}


def resolver_from_join(join):
    from ..student_identity import StudentIdentity, StudentIdentityResolver, load_default_student_aliases
    return StudentIdentityResolver(tuple(StudentIdentity(s.sid, s.dev_name, s.path_name, s.name, s.name_en)
        for s in join.students.values()), aliases=load_default_student_aliases())


def read_source(source, marks=()):
    """Freeze only thumbnail evidence, plus its exact current L1 frame associations."""
    import duckdb
    with duckdb.connect(str(Path(source['analysis']).resolve()), read_only=True) as db:
        db.execute('BEGIN TRANSACTION')
        if 'thumbnail_analysis' not in {r[0] for r in db.execute('SHOW TABLES').fetchall()}:
            raise ValueError('No thumbnail analysis')
        result = db.execute('SELECT * FROM thumbnail_analysis WHERE is_current')
        names = [c[0] for c in result.description]; rows = result.fetchall()
        if len(rows) != 1:
            raise ValueError('Expected exactly one current thumbnail analysis')
        meta = dict(zip(names, rows[0]))
        # Partial is usable: L1 only writes the pairings it is confident in.
        if meta['association_status'] not in {'roster_overlap_complete', 'roster_overlap_partial'}:
            raise ValueError(f'Thumbnail team association needs review: {meta["association_status"]}')
        links = db.execute('''SELECT a.team_index,s.started_frame_index,s.ended_frame_index,a.method
            FROM thumbnail_team_segment_assignment a JOIN raid_team_segments s
              ON a.attempt_index=s.attempt_index AND a.team_index_in_attempt=s.team_index
            WHERE a.analysis_id=? ORDER BY a.team_index''', [meta['analysis_id']]).fetchall()
        # A segment must never be paired more than once. A thumbnail row may
        # cover several segments (a restarted or split team); align_rows below
        # still needs one unique reviewed roster for it, or excludes it.
        by_bounds = Counter((r[1],r[2]) for r in links)
        if any(n != 1 for n in by_bounds.values()):
            raise ValueError('Ambiguous thumbnail-to-segment association')
        # L1 matched on its own observed rosters, not on reviewed truth.
        # Restrict eligibility to current reviewed bounds, then anchor each row
        # on recognized identities against the reviewed teams as well.
        bounds = {(start, end) for _, start, end, method in links if method == 'roster_overlap'}
        teams = [t for t in source['teams'] if (t['start'], t['end']) in bounds]
        rows = {}
        for team_index in sorted({link[0] for link in links}):
            result = db.execute('SELECT * FROM thumbnail_team_slots WHERE analysis_id=? AND team_index=? ORDER BY slot_index',
                                [meta['analysis_id'], team_index])
            names = [c[0] for c in result.description]
            rows[team_index] = [dict(zip(names, row)) for row in result.fetchall()]
        aligned = align_rows(rows, teams)
        linked = []
        excluded = []
        for team_index in rows:
            if team_index not in aligned:
                excluded.append(dict(team_index=team_index, reason='no unique recognized roster majority'))
                continue
            team = aligned[team_index]
            team_marks = sorted(m for m in marks if m[0] == team['seq'])
            if team_marks:
                excluded.append(dict(team_index=team_index, reason='thumbnail evidence marked wrong', marks=team_marks))
                continue
            linked.append(dict(team, thumbnail_team_index=team_index, slots=rows[team_index]))
        db.execute('COMMIT')
    image = Path(meta['source_image_path']).resolve()
    image_hash = file_hash(image)
    if image_hash != meta['source_image_sha256']:
        raise ValueError('Thumbnail pixels changed since analysis; reanalyze the thumbnail first')
    frozen = dict(video=source['video'], analysis=str(Path(source['analysis']).resolve()),
                  metadata=meta, teams=linked, excluded=excluded, image_path=str(image), image_hash=image_hash)
    frozen['signature'] = digest(frozen)
    return frozen


def evidence_marks(review_path, sources):
    """Match marks on either the inherited truth bounds or current segment bounds."""
    import duckdb
    result = defaultdict(list)
    with duckdb.connect(str(Path(review_path).resolve()), read_only=True) as db:
        for source in sources:
            for team in source['teams']:
                rows = db.execute('''SELECT DISTINCT e.sid FROM evidence_wrong_current e JOIN truth t ON t.seq=?
                    WHERE e.video_id=? AND e.signal='thumbnail' AND
                    ((e.start_frame=t.start_frame AND e.end_frame=t.end_frame) OR
                     (e.start_frame=? AND e.end_frame=?))''',
                    [team['seq'],source['video'],team['start'],team['end']]).fetchall()
                result[source['video']].extend((team['seq'],str(r[0])) for r in rows)
    return result


def conflicting_slots(source):
    for team in source['teams']:
        for slot in team['slots']:
            if slot['state'] in {'missing','empty'}:
                continue
            if any(slot[k] is None for k in ('box_x1','box_y1','box_x2','box_y2')):
                continue
            if slot['state'] == 'recognized' and str(slot['student_id']) in team['members']:
                continue
            yield team, slot


def crop_slot(image, slot):
    box = [slot[k] for k in ('box_x1','box_y1','box_x2','box_y2')]
    x1,y1,x2,y2 = box
    if not (0 <= x1 < x2 <= image.shape[1] and 0 <= y1 < y2 <= image.shape[0]):
        raise ValueError('Thumbnail detection box is outside the source image')
    return image[y1:y2,x1:x2].copy(), box


def load_models(settings):
    from ..canonical_embedding_cache import load_canonical_embedding_cache
    from ..character_recognition import CharacterRecognizer
    from ..inference_layers import ArcFaceModelConfig, CharacterArcFaceLayer
    from ..ort_runtime import OrtRuntimeConfig
    layer = CharacterArcFaceLayer(ArcFaceModelConfig(Path(settings['portrait_model']),
                                     runtime=OrtRuntimeConfig(preferred_provider='cpu')))
    index = load_canonical_embedding_cache(settings['portrait_cache'],
        expected_model_sha256=layer.binding.model_sha256, expected_model_kind='character')
    CharacterRecognizer(layer, index)  # validate all preprocessing and index metadata
    return layer, index


def save_reference(store, index, record_index, archives, stack):
    record = index.records[record_index]
    key = 'portrait-' + digest([index.metadata.canonical_source_sha256,record.ordinal,record.member_name])[:32]
    suffix = Path(record.member_name).suffix.lower()
    if suffix not in {'.png','.jpg','.jpeg','.webp'}:
        raise ValueError('Unsupported portrait reference image format')
    directory = store.root/'references'; directory.mkdir(exist_ok=True)
    path = directory/(key+suffix)
    if not path.exists():
        if record.shard_path not in archives:
            archives[record.shard_path] = stack.enter_context(tarfile.open(record.shard_path, 'r:'))
        member = archives[record.shard_path].extractfile(record.member_name)
        if member is None:
            raise ValueError('Canonical portrait reference is missing')
        with member:
            path.write_bytes(member.read())
    return store.register_media(key, path)


def prepare(store, settings, job, cancel):
    from ..roster_review.join import load_join
    check_cancel(cancel)
    store.progress(job, 'Checking portrait model and canonical gallery')
    model_hash = file_hash(settings['portrait_model'])
    cache_hash = file_hash(settings['portrait_cache'])
    layer, index = load_models(settings)
    join = load_join(); resolver = resolver_from_join(join)
    resolved = {r.character_id: resolver.resolve(r.character_id).resolved for r in index.records}
    ids = {key: value.student_id for key, value in resolved.items() if value is not None}
    # Reuse the identity-max ranking kernel; skill IDs are an internal adapter only.
    adapted = SimpleNamespace(metadata=index.metadata, embeddings=index.embeddings,
        records=tuple(replace(r, skill_card_id=r.character_id) for r in index.records))
    recipe = dict(version=VERSION, model_sha256=model_hash, cache_sha256=cache_hash,
                  identity_mapping=sorted(ids.items()))
    sources = roster_snapshot(settings['review_store'])
    marks = evidence_marks(settings['review_store'], sources)
    ready = []; failures = 0
    for number, source in enumerate(sources, 1):
        check_cancel(cancel)
        store.progress(job, f'Checking thumbnail {number}/{len(sources)}: {source["video"]}')
        try:
            frozen = read_source(source, marks[source['video']])
            frozen['fingerprint'] = digest([frozen['signature'], recipe])
            ready.append(frozen)
            for exclusion in frozen['excluded']:
                store.diagnostic(job, source['video'], f'Thumbnail row {exclusion["team_index"]+1}: {exclusion["reason"]}')
            if not frozen['teams']:
                store.diagnostic(job, source['video'], 'No eligible reviewed thumbnail/team links')
        except (OSError, ValueError) as exc:
            failures += 1
            store.diagnostic(job, source['video'], str(exc))
    store.sync_videos({s['video']: s['fingerprint'] for s in ready})
    (store.root/f'snapshot-{job}.json').write_text(json.dumps(dict(recipe=recipe, settings=settings, sources=ready), indent=2), encoding='utf-8')
    directory = store.root/'images'; directory.mkdir(exist_ok=True)
    import cv2
    for number, source in enumerate(ready, 1):
        check_cancel(cancel)
        video = source['video']
        if store.completed(video, source['fingerprint']):
            store.progress(job, f'Thumbnails {number}/{len(ready)}: {video} already prepared')
            continue
        store.progress(job, f'Thumbnails {number}/{len(ready)}: ranking {video}')
        try:
            image = cv2.imread(source['image_path'])
            meta = source['metadata']
            if image is None or (image.shape[1], image.shape[0]) != (meta['image_width'],meta['image_height']):
                raise ValueError('Thumbnail image dimensions do not match analysis')
            pending = [(team, slot, *crop_slot(image, slot)) for team,slot in conflicting_slots(source)]
            candidates = []; duplicates = set()
            with ExitStack() as stack:
                archives = {}
                # Honor fixed-batch-one models; dynamic models use small CPU batches.
                shape = layer.session.get_inputs()[0].shape
                batch_size = int(shape[0]) if isinstance(shape[0],int) and shape[0]>0 else 32
                for start in range(0,len(pending),batch_size):
                    check_cancel(cancel)
                    batch = pending[start:start+batch_size]
                    crops = [r[2] for r in batch]
                    if len(crops)<batch_size and isinstance(shape[0],int) and shape[0]>0:
                        crops += [crops[-1]]*(batch_size-len(crops))
                    embeddings = layer.embed_batch(crops)[:len(batch)]
                    for (team,slot,crop,box), embedding in zip(batch, embeddings):
                        allowed = {key for key,sid in ids.items() if sid in team['members']}
                        missing = set(team['members']) - {ids[key] for key in allowed}
                        matches, reason = rank_embeddings([embedding],adapted,allowed)[0]
                        if missing:
                            reason = 'incomplete_roster_gallery'
                        for match in matches:
                            match['label_id'] = match.pop('skill_card_id')
                            match['student_id'] = ids[match['label_id']]
                            match['name_en'] = join.name_en(match['student_id'])
                            match['reference_media'] = save_reference(store,index,match['record_index'],archives,stack)
                        proposed = matches[0]['label_id'] if matches and not reason else None
                        ok, encoded = cv2.imencode('.png',crop)
                        if not ok:
                            raise ValueError('Cannot encode portrait crop')
                        data = encoded.tobytes(); checksum = hashlib.sha256(data).hexdigest()
                        key = (team['start'],team['end'],proposed,checksum)
                        if key in duplicates:
                            continue
                        duplicates.add(key)
                        sample_id = 'thumb-' + digest([source['fingerprint'],team['thumbnail_team_index'],slot['slot_index']])[:32]
                        path = directory/(sample_id+'.png'); path.write_bytes(data)
                        context = image.copy(); x1,y1,x2,y2 = box
                        cv2.rectangle(context,(x1,y1),(x2-1,y2-1),(0,210,255),2)
                        context_path = directory/(sample_id+'-context.png')
                        if not cv2.imwrite(str(context_path),context):
                            raise ValueError('Cannot save thumbnail context')
                        candidates.append(dict(id=sample_id, category='thumbnail',video=video,
                            start_frame=team['start'],end_frame=team['end'],truth_seq=team['seq'],roster=team['members'],
                            thumbnail_team_index=team['thumbnail_team_index'],slot_index=slot['slot_index'],
                            x_slot=slot['slot_index'],frame_index=team['start'],video_time_ms=None,
                            original=slot['character_id'],original_sid=slot['student_id'],original_similarity=slot['similarity'],
                            detection_rejection=slot['rejection_reason'],proposed=proposed,matches=matches,
                            unresolved_reason=reason,margin=matches[0]['similarity']-matches[1]['similarity'] if not reason and len(matches)>1 else None,
                            width=crop.shape[1],height=crop.shape[0],box=box,
                            normalized_box=[x1/image.shape[1],y1/image.shape[0],x2/image.shape[1],y2/image.shape[0]],
                            crop_hash=checksum,crop_media=store.register_media(sample_id,path),
                            context_media=store.register_media(sample_id+'-context',context_path),
                            fingerprint=source['fingerprint'],source_signature=source['signature'],
                            analysis_id=meta['analysis_id'],image_path=source['image_path'],image_hash=source['image_hash'],
                            model_sha256=model_hash,canonical_cache_sha256=cache_hash,
                            canonical_source_sha256=index.metadata.canonical_source_sha256,
                            preprocessing_signature=index.metadata.preprocessing_signature,
                            original_slot=slot))
            if file_hash(source['image_path']) != source['image_hash']:
                raise ValueError('Thumbnail changed during preparation')
            store.publish_video(video,source['fingerprint'],candidates)
        except Cancelled:
            raise
        except Exception as exc:
            failures += 1
            store.diagnostic(job,video,f'{type(exc).__name__}: {exc}')
    store.progress(job,f'Thumbnail preparation finished: {len(sources)-failures}/{len(sources)} videos ready; {failures} need attention. See diagnostics.','completed')


def validate_sources(items, settings):
    sources = roster_snapshot(settings['review_store'])
    by_video = {s['video']:s for s in sources}
    marks = evidence_marks(settings['review_store'],sources)
    signatures = {}
    for item in items:
        video = item['video']
        if video not in by_video:
            raise ValueError('Reviewed thumbnail roster changed; prepare again before export')
        if video not in signatures:
            signatures[video] = read_source(by_video[video],marks[video])['signature']
        if signatures[video] != item['source_signature']:
            raise ValueError('Thumbnail evidence or reviewed roster changed; prepare again before export')

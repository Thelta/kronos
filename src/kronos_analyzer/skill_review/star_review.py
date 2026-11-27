"""Review star disagreements on exact thumbnail crops; never copy gameplay labels blindly."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .engine import Cancelled, check_cancel, digest, file_hash, roster_snapshot
from .thumbnail import crop_slot, evidence_marks, read_source
from ..roster_review.stars import STAR_STATES, decode, from_thumbnail


def sources_with_stars(review_path):
    import duckdb
    sources = roster_snapshot(review_path)
    with duckdb.connect(str(Path(review_path).resolve()), read_only=True) as db:
        for source in sources:
            for team in source['teams']:
                team['stars'] = {str(sid): star for sid, star in db.execute(
                    'SELECT sid,star FROM truth_member WHERE seq=?', [team['seq']]).fetchall()}
    return sources


def star_candidates(source):
    for team in source['teams']:
        for slot in team['slots']:
            sid = str(slot['student_id'])
            if slot['state'] != 'recognized' or sid not in team['members'] or not slot['character_id']:
                continue
            if any(slot[k] is None for k in ('box_x1','box_y1','box_x2','box_y2')):
                continue
            target = decode(team['stars'].get(sid))
            observed = from_thumbnail(slot)
            # Include unreadable predictions even when no gameplay star is known.
            if target is None and observed is not None:
                continue
            if target is not None and target.code == observed:
                continue
            yield team, slot, target, decode(observed)


def prepare(store, settings, job, cancel):
    import cv2
    sources = sources_with_stars(settings['review_store'])
    marks = evidence_marks(settings['review_store'], sources)
    ready = []; failures = 0
    for number, source in enumerate(sources, 1):
        check_cancel(cancel)
        store.progress(job, f'Checking thumbnail stars {number}/{len(sources)}: {source["video"]}')
        try:
            frozen = read_source(source, marks[source['video']])
            frozen['fingerprint'] = digest(['stars-v1', frozen['signature']])
            ready.append(frozen)
            for exclusion in frozen['excluded']:
                store.diagnostic(job, source['video'], f'Row {exclusion["team_index"]+1}: {exclusion["reason"]}')
        except (OSError, ValueError) as exc:
            failures += 1
            store.diagnostic(job, source['video'], str(exc))
    store.sync_videos({s['video']:s['fingerprint'] for s in ready})
    (store.root/f'snapshot-{job}.json').write_text(json.dumps(ready,indent=2),encoding='utf-8')
    directory = store.root/'images'; directory.mkdir(exist_ok=True)
    for number, source in enumerate(ready,1):
        check_cancel(cancel)
        video = source['video']
        if store.completed(video,source['fingerprint']):
            continue
        store.progress(job,f'Preparing star crops {number}/{len(ready)}: {video}')
        try:
            image = cv2.imread(source['image_path'])
            meta = source['metadata']
            if image is None or (image.shape[1],image.shape[0]) != (meta['image_width'],meta['image_height']):
                raise ValueError('Thumbnail dimensions changed since analysis')
            items = []
            for team,slot,target,observed in star_candidates(source):
                check_cancel(cancel)
                crop,box = crop_slot(image,slot)
                ok,encoded = cv2.imencode('.png',crop)
                if not ok:
                    raise ValueError('Cannot encode star review crop')
                data = encoded.tobytes()
                key = 'stars-'+digest([source['fingerprint'],team['thumbnail_team_index'],slot['slot_index']])[:32]
                path = directory/(key+'.png'); path.write_bytes(data)
                context = image.copy(); x1,y1,x2,y2 = box
                cv2.rectangle(context,(x1,y1),(x2-1,y2-1),(0,210,255),2)
                context_path = directory/(key+'-context.png')
                if not cv2.imwrite(str(context_path),context):
                    raise ValueError('Cannot save thumbnail context')
                items.append(dict(id=key,category='stars',video=video,start_frame=team['start'],end_frame=team['end'],
                    frame_index=team['start'],video_time_ms=None,truth_seq=team['seq'],roster=team['members'],
                    thumbnail_team_index=team['thumbnail_team_index'],x_slot=slot['slot_index'],
                    original=slot['character_id'],original_sid=slot['student_id'],
                    observed_star=str(observed.code) if observed else None,observed_star_label=observed.label if observed else 'Unreadable / unknown',
                    reviewed_star=str(target.code) if target else None,reviewed_star_label=target.label if target else 'Not recorded',
                    proposed=str(target.code) if target else None,unresolved_reason=None if target else 'choose_visible_star_rating',
                    matches=[dict(label_id=str(state.code),character_id=slot['character_id'],star_color=state.color,
                                  star_value=state.count,name_en=state.label,similarity=None) for state in STAR_STATES],
                    margin=None,original_slot=slot,box=box,normalized_box=[x1/image.shape[1],y1/image.shape[0],x2/image.shape[1],y2/image.shape[0]],
                    width=crop.shape[1],height=crop.shape[0],crop_hash=hashlib.sha256(data).hexdigest(),
                    crop_media=store.register_media(key,path),context_media=store.register_media(key+'-context',context_path),
                    fingerprint=source['fingerprint'],source_signature=source['signature'],analysis_id=meta['analysis_id'],
                    image_path=source['image_path'],image_hash=source['image_hash']))
            if file_hash(source['image_path']) != source['image_hash']:
                raise ValueError('Thumbnail changed during preparation')
            store.publish_video(video,source['fingerprint'],items)
        except Cancelled:
            raise
        except Exception as exc:
            failures += 1
            store.diagnostic(job,video,f'{type(exc).__name__}: {exc}')
    store.progress(job,f'Star preparation finished; {failures} videos need attention. See diagnostics.','completed')


def validate_sources(items, settings):
    sources = sources_with_stars(settings['review_store'])
    by_video = {s['video']:s for s in sources}
    marks = evidence_marks(settings['review_store'],sources)
    signatures = {}
    for item in items:
        video = item['video']
        if video not in by_video:
            raise ValueError('Reviewed star source changed; prepare again before export')
        if video not in signatures:
            signatures[video] = read_source(by_video[video],marks[video])['signature']
        if signatures[video] != item['source_signature']:
            raise ValueError('Thumbnail or reviewed stars changed; prepare again before export')

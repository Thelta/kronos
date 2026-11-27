"""Complete-image portrait box review and single-class YOLO export."""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
import tarfile
from uuid import uuid4
import zipfile

from .engine import check_cancel, digest, file_hash, roster_snapshot, assign_splits
from .store import now


def validate_boxes(boxes):
    if not isinstance(boxes,list) or len(boxes)>200:
        raise ValueError('Expected up to 200 portrait boxes')
    result=[]
    for box in boxes:
        if not isinstance(box,list) or len(box)!=4 or any(type(v) not in (int,float) or not math.isfinite(v) for v in box):
            raise ValueError('Each box needs four finite normalized coordinates')
        x1,y1,x2,y2=box
        if not (0<=x1<x2<=1 and 0<=y1<y2<=1):
            raise ValueError('Portrait boxes must have positive area inside the image')
        result.append([round(float(v),8) for v in box])
    if len({tuple(b) for b in result})!=len(result):
        raise ValueError('Remove duplicate boxes')
    return sorted(result)


def read_source(source):
    import duckdb
    with duckdb.connect(str(Path(source['analysis']).resolve()),read_only=True) as db:
        db.execute('BEGIN TRANSACTION')
        result=db.execute('SELECT * FROM thumbnail_analysis WHERE is_current')
        names=[c[0] for c in result.description]; rows=result.fetchall()
        if len(rows)!=1:
            raise ValueError('Expected one current thumbnail analysis')
        meta=dict(zip(names,rows[0]))
        result=db.execute('SELECT * FROM thumbnail_team_slots WHERE analysis_id=? ORDER BY team_index,slot_index',[meta['analysis_id']])
        names=[c[0] for c in result.description]
        slots=[dict(zip(names,r)) for r in result.fetchall()]
        db.execute('COMMIT')
    path=Path(meta['source_image_path']).resolve()
    if file_hash(path)!=meta['source_image_sha256']:
        raise ValueError('Thumbnail pixels changed since analysis; reanalyze first')
    frozen=dict(video=source['video'],analysis=source['analysis'],metadata=meta,slots=slots,
                image_path=str(path),reviewed_teams=source['teams'])
    frozen['signature']=digest(frozen)
    return frozen


def seed_boxes(source):
    w=source['metadata']['image_width'];h=source['metadata']['image_height']
    boxes=[]
    for slot in source['slots']:
        box=[slot[k] for k in ('box_x1','box_y1','box_x2','box_y2')]
        if any(v is None for v in box):
            continue
        x1,y1,x2,y2=box
        if 0<=x1<x2<=w and 0<=y1<y2<=h:
            boxes.append([x1/w,y1/h,x2/w,y2/h])
    return validate_boxes([list(b) for b in {tuple(b) for b in boxes}])


def prepare(store,settings,job,cancel):
    from PIL import Image
    sources=roster_snapshot(settings['review_store']); ready=[];failed=0
    for n,source in enumerate(sources,1):
        check_cancel(cancel)
        store.progress(job,f'Checking full thumbnail {n}/{len(sources)}: {source["video"]}')
        try:
            frozen=read_source(source);frozen['fingerprint']=digest(['detector-v1',frozen['signature']]);ready.append(frozen)
        except Exception as exc:
            failed+=1;store.diagnostic(job,source['video'],str(exc))
    store.sync_videos({s['video']:s['fingerprint'] for s in ready})
    (store.root/f'snapshot-{job}.json').write_text(json.dumps(ready,indent=2),encoding='utf-8')
    directory=store.root/'images';directory.mkdir(exist_ok=True)
    for n,source in enumerate(ready,1):
        check_cancel(cancel)
        video=source['video'];fingerprint=source['fingerprint']
        if store.completed(video,fingerprint):
            continue
        store.progress(job,f'Preparing full thumbnail {n}/{len(ready)}: {video}')
        try:
            meta=source['metadata'];key='detector-'+digest([video,fingerprint])[:32]
            path=directory/(key+'.png')
            with Image.open(source['image_path']) as image:
                if image.size!=(meta['image_width'],meta['image_height']):
                    raise ValueError('Thumbnail dimensions changed since analysis')
                image.convert('RGB').save(path)
            if file_hash(source['image_path'])!=meta['source_image_sha256']:
                raise ValueError('Thumbnail changed during preparation')
            boxes=seed_boxes(source)
            missing=sum(s['state']=='missing' for s in source['slots'])
            unresolved=sum(s['state']=='unresolved' for s in source['slots'])
            item=dict(id=key,category='missing',video=video,start_frame=0,frame_index=0,
                matches=[],proposed=None,seed_boxes=boxes,width=meta['image_width'],height=meta['image_height'],
                crop_media=store.register_media(key,path),crop_hash=file_hash(path),fingerprint=fingerprint,
                source_signature=source['signature'],analysis_id=meta['analysis_id'],source_image_hash=meta['source_image_sha256'],
                missing_slots=missing,unresolved_slots=unresolved,association_status=meta['association_status'],
                original_slots=source['slots'])
            store.publish_video(video,fingerprint,[item])
        except Exception as exc:
            failed+=1;store.diagnostic(job,video,str(exc))
    store.progress(job,f'Full-thumbnail preparation finished; {failed} videos need attention.','completed')


def validate_sources(items,settings):
    sources={s['video']:s for s in roster_snapshot(settings['review_store'])}
    for item in items:
        source=sources.get(item['video'])
        if source is None or read_source(source)['signature']!=item['source_signature']:
            raise ValueError('Thumbnail or reviewed source changed; prepare again before export')


def yolo_labels(boxes):
    return ''.join(f'0 {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}\n'
                   for x1,y1,x2,y2 in validate_boxes(boxes))


def export_dataset(store,settings,job,cancel,items):
    if not items:
        raise ValueError('Confirm at least one fully annotated thumbnail before exporting')
    validate_sources(items,settings);check_cancel(cancel)
    splits=assign_splits(items);annotations={};labels={}
    for item in items:
        saved=json.loads(item['label'] or '{}')
        if saved.get('complete') is not True:
            raise ValueError('Every exported image needs complete annotation confirmation')
        boxes=validate_boxes(saved['boxes']);annotations[item['id']]=boxes
        encoded=json.dumps(boxes)
        if item['crop_hash'] in labels and labels[item['crop_hash']]!=encoded:
            raise ValueError('Identical thumbnails have conflicting box annotations')
        labels[item['crop_hash']]=encoded
    export_id=uuid4().hex;root=store.root/'exports'/export_id;root.mkdir(parents=True)
    provenance=[];seen=set();count=0
    with tarfile.open(root/'portrait-detection-000000.tar','w') as shard:
        for item in items:
            check_cancel(cancel)
            # Existing YOLO shard loader supports train/val only. Keep duplicate
            # image/video groups together and merge the held-out buckets into val.
            split='train' if splits[item['video']]['split']=='train' else 'val'
            duplicate=item['crop_hash'] in seen
            provenance.append(dict(item,split=split,exported=not duplicate))
            if duplicate:
                continue
            data=store.media(item['crop_media']).read_bytes()
            if hashlib.sha256(data).hexdigest()!=item['crop_hash']:
                raise ValueError('Saved thumbnail checksum changed')
            seen.add(item['crop_hash']);count+=1
            label=yolo_labels(annotations[item['id']]).encode()
            for folder in ('images','labels'):
                (root/folder/split).mkdir(parents=True,exist_ok=True)
            (root/'images'/split/(item['id']+'.png')).write_bytes(data)
            (root/'labels'/split/(item['id']+'.txt')).write_bytes(label)
            metadata=json.dumps(dict(split=split,width=item['width'],height=item['height'],complete=True)).encode()
            for suffix,content in [('png',data),('txt',label),('json',metadata)]:
                info=tarfile.TarInfo(item['id']+'.'+suffix);info.size=len(content);shard.addfile(info,io.BytesIO(content))
            store.progress(job,f'Exporting annotated thumbnail {count}/{len(items)}')
    (root/'data.yaml').write_text('path: .\ntrain: images/train\nval: images/val\nnames:\n  0: portrait\n',encoding='utf-8')
    (root/'provenance.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in provenance),encoding='utf-8')
    (root/'dataset.json').write_text(json.dumps(dict(category='missing',samples=count,classes=['portrait'],
        supplemental=True,requires='Combine with synthetic detector data; small exports may not contain both splits'),indent=2),encoding='utf-8')
    bundle=root.with_suffix('.zip')
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_STORED) as archive:
        for path in root.rglob('*'):
            check_cancel(cancel)
            if path.is_file():archive.write(path,path.relative_to(root))
    with store.db() as db:
        db.execute('INSERT INTO exports VALUES (?,?,?)',[export_id,str(bundle),now()])
    store.progress(job,f'Exported {count} fully annotated thumbnails. Download is ready.','completed')

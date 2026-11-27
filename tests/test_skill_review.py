import hashlib
import io
import json
from pathlib import Path
import tarfile
import threading
from types import SimpleNamespace as NS
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import duckdb
import numpy as np
import pytest

from kronos_analyzer.analysis_store import ANALYSIS_STORE_SCHEMA_VERSION
from kronos_analyzer.skill_review import engine
from kronos_analyzer.skill_review.store import Store
from kronos_analyzer.skill_review.web import App, make_server


def candidate(key='a', video='v', proposed='A'):
    return dict(id=key, video=video, proposed=proposed, start_frame=0, end_frame=10,
                frame_index=0, detection_index=0, video_time_ms=0, x_slot=0, original='Off',
                matches=[dict(skill_card_id='A', character_id='charA', similarity=.9)],
                width=4, height=3, crop_hash='hash', crop_media=key)


def add(store, items):
    store.sync_videos({i['video']: 'fingerprint' for i in items})
    for video in {i['video'] for i in items}:
        store.publish_video(video, 'fingerprint', [i for i in items if i['video']==video])


def index():
    return NS(metadata=NS(embedding_dim=2), records=[
        NS(skill_card_id=c, character_id=c) for c in ['A','A','A_form','Off']],
        embeddings=np.asarray([[0,1],[1,0],[.6,.8],[1,0]], dtype=np.float32))


def test_full_gallery_ranking_variants_invalid_and_ties():
    results = engine.rank_embeddings([[1,0], [0,0], [float('nan'),0]], index(), {'A','A_form'})
    matches, reason = results[0]
    assert not reason and [m['skill_card_id'] for m in matches]==['A','A_form']
    assert matches[0]['record_index']==1
    assert matches[1]['similarity']==pytest.approx(.6)
    assert results[1][1]==results[2][1]=='invalid_embedding'
    assert engine.rank_embeddings([[1,0]], index(), {'A','Off'})[0][1]=='tied_winners'
    assert engine.rank_embeddings([[1,0]], index(), set())[0][1]=='no_viable_cards'


def test_crop_matches_runtime_geometry_and_checks_bounds():
    frame=np.arange(30*40*3,dtype=np.uint8).reshape(30,40,3)
    item=dict(roi=[10,5,30,25],box=[11.2,6.7,21.1,24])
    crop=engine.extract_crop(frame,item,2)
    np.testing.assert_array_equal(crop,frame[6:12,11:22])
    with pytest.raises(ValueError):
        engine.extract_crop(frame,dict(item,roi=[-1,0,10,10]),2)


def test_representatives_keep_pairs_slots_and_seconds_separate():
    a=candidate()
    assert engine.representative_key(a)==engine.representative_key(dict(a,frame_index=1,video_time_ms=500))
    for changes in [dict(video_time_ms=1000),dict(x_slot=1),dict(proposed='B'),dict(original='Other')]:
        assert engine.representative_key(a)!=engine.representative_key(dict(a,**changes))
    assert engine.representative_key(dict(a,x_slot=None))!=engine.representative_key(dict(a,x_slot=None,frame_index=1))


def test_preprocessing_requires_exact_layout_and_compatible_normalization():
    metadata=NS(embedding_dim=2,image_size=128,input_layout='NCHW',input_color='RGB',
                input_mean=(.485,.456,.406),input_std=(.229,.224,.225))
    saved={k:getattr(metadata,k) for k in ('embedding_dim','image_size','input_layout','input_color')}
    saved.update(input_mean_json='[0.485,0.456,0.406]',input_std_json='[0.229,0.224,0.225]')
    engine.validate_preprocessing(saved,NS(metadata=metadata))
    with pytest.raises(ValueError,match='input_color'):
        engine.validate_preprocessing(dict(saved,input_color='BGR'),NS(metadata=metadata))
    with pytest.raises(ValueError,match='input_std'):
        engine.validate_preprocessing(dict(saved,input_std_json='[1,1,1]'),NS(metadata=metadata))


def test_export_rejects_changed_roster_or_media(tmp_path,monkeypatch):
    source=tmp_path/'analysis';source.write_bytes(b'analysis')
    media=tmp_path/'video';media.write_bytes(b'video')
    snapshot=[dict(video='v',analysis=str(source),media=str(media),teams=[dict(start=0,end=10,seq=1,members=['1'])])]
    monkeypatch.setattr(engine,'roster_snapshot',lambda _:snapshot)
    item=dict(candidate(),truth_seq=1,roster=['1'],analysis_stamp=engine.stamp(source),
              analysis_hash=engine.file_hash(source),video_stamp=engine.stamp(media))
    engine.validate_sources([item],dict(review_store='unused'))
    snapshot[0]['teams'][0]['seq']=2
    with pytest.raises(ValueError,match='roster changed'):
        engine.validate_sources([item],dict(review_store='unused'))
    snapshot[0]['teams'][0]['seq']=1;media.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Source changed'):
        engine.validate_sources([item],dict(review_store='unused'))


def test_decision_persistence_history_atomic_bulk_and_invalidation(tmp_path):
    store=Store(tmp_path);add(store,[candidate(),candidate('b',proposed=None)])
    with pytest.raises(ValueError,match='Unresolved'):
        store.decide([dict(id='a',revision=0,action='accepted'),dict(id='b',revision=0,action='accepted')])
    assert store.accepted()==[]
    store.decide([dict(id='a',revision=0,action='accepted')])
    store=Store(tmp_path)
    assert len(store.accepted())==1
    with pytest.raises(ValueError,match='changed'):
        store.decide([dict(id='a',revision=0,action='accepted')])
    store.decide([dict(id='a',revision=1,action='undo')])
    assert not store.accepted()
    store.decide([dict(id='b',revision=0,action='label',label='A')])
    store.decide([dict(id='b',revision=1,action='accepted')])
    assert len(store.accepted()[0]['history'])==2
    store.sync_videos({'v':'new'})
    assert store.page('all')[1]==0
    with pytest.raises(ValueError):
        store.decide([dict(id='b',revision=2,action='accepted')])


def test_media_traversal_and_bulk_only_displayed(tmp_path):
    app=App(tmp_path);add(app.store,[candidate(str(i)) for i in range(25)])
    page=app.page({})
    assert len(page['items'])==24
    hidden=next(str(i) for i in range(25) if str(i) not in {r['id'] for r in page['items']})
    with pytest.raises(ValueError,match='displayed'):
        app.decide(dict(page_token=page['page_token'],edits=[dict(id=hidden,revision=0,action='accepted')]))
    with pytest.raises(ValueError,match='workspace'):
        app.store.register_media('bad',tmp_path.parent/'outside.png')


def test_duplicate_connected_videos_share_split():
    items=[dict(video='a',crop_hash='1'),dict(video='b',crop_hash='1'),
           dict(video='b',crop_hash='2'),dict(video='c',crop_hash='2')]
    splits=engine.assign_splits(items)
    assert splits['a']==splits['b']==splits['c']
    assert splits==engine.assign_splits(list(reversed(items)))


def test_export_readers_deduplication_and_checksum(tmp_path,monkeypatch):
    import cv2
    from kronos_shared.synthetic import load_skill_rows, skill_row_from_dict
    from kronos_shared.webdataset_io import load_classification_shards
    store=Store(tmp_path)
    _, encoded=cv2.imencode('.png',np.zeros((3,4,3),np.uint8))
    data=encoded.tobytes();path=tmp_path/'crop.png';path.write_bytes(data)
    items=[dict(candidate('a'),crop_hash=hashlib.sha256(data).hexdigest()),
           dict(candidate('b'),crop_hash=hashlib.sha256(data).hexdigest())]
    add(store,items)
    for item in items:
        store.register_media(item['id'],path)
        store.decide([dict(id=item['id'],revision=0,action='accepted')])
    monkeypatch.setattr(engine,'validate_sources',lambda *a:None)
    job=store.job('export')
    engine.export_dataset(store,{},job,threading.Event(),store.accepted())
    export=store.status()['exports'][0]
    root=Path(export['path']).with_suffix('')
    rows=load_skill_rows(root/'manifest.jsonl')
    assert len(rows)==1 and rows[0].skill_card_id=='A'
    assert len((root/'provenance.jsonl').read_text().splitlines())==2
    rows,images,_=load_classification_shards([str(root/'*.tar')],row_factory=skill_row_from_dict)
    assert len(rows)==1 and images.open(rows[0].image_path).read()==data
    images.close()
    path.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='checksum'):
        engine.export_dataset(store,{},store.job('export'),threading.Event(),store.accepted())


def test_cancel_and_concurrent_job(tmp_path,monkeypatch):
    import kronos_analyzer.skill_review.web as web
    entered=threading.Event()
    def work(store,settings,job,cancel):
        entered.set();cancel.wait(5);engine.check_cancel(cancel)
    monkeypatch.setattr(web,'prepare',work)
    app=App(tmp_path);app.start('prepare');assert entered.wait(2)
    with pytest.raises(ValueError,match='already running'):
        app.start('export')
    app.cancel.set();app.worker.join(2)
    assert app.store.status()['job']['state']=='cancelled'
    assert not app.lock.locked()


def test_http_security_and_visible_page_acceptance(tmp_path):
    app=App(tmp_path);add(app.store,[candidate()])
    server=make_server(app,port=0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    try:
        assert b'Training review' in urlopen(base).read()
        page=json.load(urlopen(base+'/api/candidates'))
        payload=json.dumps(dict(page_token=page['page_token'],edits=[dict(id='a',revision=0,action='accepted')])).encode()
        with pytest.raises(HTTPError) as error:
            urlopen(Request(base+'/api/decisions',data=payload))
        assert error.value.code==403
        request=Request(base+'/api/decisions',data=payload,headers={'X-Review-Token':app.token})
        assert json.load(urlopen(request))['ok']
        assert app.store.accepted()[0]['id']=='a'
        with pytest.raises(HTTPError):
            urlopen(base+'/media/..%2Foutside')
    finally:
        server.shutdown();server.server_close();thread.join(2)


def test_roster_snapshot_filters_disabled_and_reattaches(tmp_path):
    from kronos_analyzer.roster_review.schema import connect
    path=tmp_path/'truth.duckdb'
    with connect(path) as db:
        db.execute("INSERT INTO video(video_id,last_seen_run) VALUES ('v',2),('disabled',2)")
        db.execute("INSERT INTO video_status VALUES (1,'disabled','disabled','','',now())")
        for v in ['v','disabled']:
            db.execute("INSERT INTO segment(video_id,start_frame,end_frame,first_seen_run,last_seen_run,reattach_decision,reattach_from_start,reattach_from_end) VALUES (?,10,20,2,2,'reattached',0,9)",[v])
        db.execute("INSERT INTO truth VALUES (1,'v',0,9,'corrected',now(),'',''),(2,'disabled',0,9,'confirmed',now(),'','')")
        db.execute("INSERT INTO truth_member(seq,video_id,start_frame,end_frame,sid) VALUES (1,'v',0,9,'1'),(2,'disabled',0,9,'1')")
    result=engine.roster_snapshot(path)
    assert len(result)==1 and result[0]['video']=='v'
    assert result[0]['teams']==[dict(start=10,end=20,seq=1,members=['1'])]
    with duckdb.connect(str(path)) as db:
        db.execute('UPDATE segment SET needs_rereview=true')
    assert engine.roster_snapshot(path)==[]


def test_prepare_resume_and_source_invalidation(tmp_path,monkeypatch):
    import cv2
    import kronos_analyzer.canonical_embedding_cache as cache_module
    import kronos_analyzer.roster_review.join as join_module
    # A real tiny video tests frame decoding, inference crop geometry, references,
    # conflict mining, transactional publication, and resumption together.
    media=tmp_path/'video.avi'
    writer=cv2.VideoWriter(str(media),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,48))
    for i in range(20):
        writer.write(np.full((48,64,3),i*10,np.uint8))
    writer.release()
    analysis=tmp_path/'analysis.duckdb'
    with duckdb.connect(str(analysis)) as db:
        db.execute('CREATE TABLE analysis_run(schema_version INTEGER,skill_model_sha256 VARCHAR,canonical_source_sha256 VARCHAR,raid_skill_config_json VARCHAR,embedding_dim INTEGER,image_size INTEGER,input_layout VARCHAR,input_color VARCHAR,input_mean_json VARCHAR,input_std_json VARCHAR)')
        db.execute("INSERT INTO analysis_run VALUES (?,'model','source','{}',2,128,'NCHW','RGB','[0,0,0]','[1,1,1]')",[ANALYSIS_STORE_SCHEMA_VERSION])
        db.execute('''CREATE TABLE skill_detections(frame_index INTEGER, video_time_ms INTEGER,detection_index INTEGER,
            roi_left INTEGER,roi_top INTEGER,roi_right INTEGER,roi_bottom INTEGER,
            box_x1 FLOAT,box_y1 FLOAT,box_x2 FLOAT,box_y2 FLOAT,skill_card_id VARCHAR,
            character_id VARCHAR,similarity FLOAT,x_slot INTEGER,rejection_reason VARCHAR,embedding FLOAT[],empty_flag BOOLEAN)''')
        for frame,card in [(0,'Off'),(1,'Off'),(10,'Off'),(11,'A')]:
            db.execute('INSERT INTO skill_detections VALUES (?,?,0,0,0,64,48,2,2,34,42,?,?,0.5,0,NULL,[1,0],false)',[frame,frame*100,card,card])
    snapshot=[dict(video='v',analysis=str(analysis),media=str(media),teams=[dict(start=0,end=19,seq=1,members=['1'])])]
    monkeypatch.setattr(engine,'roster_snapshot',lambda p:snapshot)
    fake=index();fake.metadata.canonical_source_sha256='source'
    fake.metadata.image_size=128;fake.metadata.input_layout='NCHW';fake.metadata.input_color='RGB'
    fake.metadata.input_mean=(0,0,0);fake.metadata.input_std=(1,1,1);fake.metadata.preprocessing_signature='test'
    reference=tmp_path/'refs.tar'
    with tarfile.open(reference,'w') as tar:
        _,data=cv2.imencode('.png',np.zeros((4,4,3),np.uint8))
        member=tarfile.TarInfo('ref.png');member.size=len(data);tar.addfile(member,io.BytesIO(data.tobytes()))
    for i,r in enumerate(fake.records):
        r.ordinal=i;r.member_name='ref.png';r.shard_path=str(reference)
    monkeypatch.setattr(cache_module,'load_canonical_embedding_cache',lambda *a,**k:fake)
    join=NS(portraits={'A':NS(sid='1'),'A_form':NS(sid='1'),'Off':NS(sid='2')},
            sid_for_portrait=lambda card:NS(sid='2' if card=='Off' else '1'))
    monkeypatch.setattr(join_module,'load_join',lambda:join)
    cache=tmp_path/'cache';cache.write_bytes(b'cache')
    store=Store(tmp_path/'review');settings=dict(review_store='unused',canonical_cache=str(cache))
    engine.prepare(store,settings,store.job('prepare'),threading.Event())
    items,total=store.page('all');assert total==2
    assert all(i['proposed']=='A' for i in items)
    store.decide([dict(id=items[0]['id'],revision=0,action='accepted')])
    engine.prepare(store,settings,store.job('prepare'),threading.Event())
    assert store.page('all')[1]==2 and len(store.accepted())==1
    snapshot[0]['teams'][0]['seq']=2
    engine.prepare(store,settings,store.job('prepare'),threading.Event())
    assert store.page('all')[1]==2 and not store.accepted()

import json
from pathlib import Path
import threading

import pytest
from PIL import Image

from kronos_analyzer.skill_review import detector_review as detector
from kronos_analyzer.skill_review.web import App


def source_fixture(tmp_path):
    image=tmp_path/'thumbnail.png';Image.new('RGB',(100,50)).save(image)
    return dict(video='v',signature='source',image_path=str(image),slots=[
        dict(state='recognized',box_x1=10,box_y1=10,box_x2=30,box_y2=40),
        dict(state='missing',box_x1=None,box_y1=None,box_x2=None,box_y2=None)],
        metadata=dict(analysis_id='a',source_image_sha256=detector.file_hash(image),image_width=100,
                      image_height=50,association_status='count_mismatch'))


def test_box_validation_and_yolo_coordinates():
    assert detector.yolo_labels([[.1,.2,.3,.8]])=='0 0.20000000 0.50000000 0.20000000 0.60000000\n'
    assert detector.yolo_labels([])==''
    for box in [[0,0,float('nan'),1],[-.1,0,1,1],[.5,0,.4,1],[0,0,0,1],[False,0,1,1]]:
        with pytest.raises(ValueError):detector.validate_boxes([box])
    with pytest.raises(ValueError):detector.validate_boxes([[0,0,1,1]]*2)


def test_full_image_draft_confirmation_and_yolo_export(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'packages/kronos-train/src'))
    from kronos_train.yolo_pipeline import inspect_yolo_webdataset
    from kronos_shared.webdataset_io import build_index
    from kronos_shared.webdataset_io import MappedShardStore
    source=source_fixture(tmp_path)
    monkeypatch.setattr(detector,'roster_snapshot',lambda path:[dict(video='v')])
    monkeypatch.setattr(detector,'read_source',lambda source_arg:source)
    app=App(tmp_path/'app');store=app.stores['missing'];settings=dict(review_store='unused')
    detector.prepare(store,settings,store.job('prepare'),threading.Event())
    page=app.page({'mode':['missing']});item=page['items'][0]
    assert item['association_status']=='count_mismatch' and item['missing_slots']==1
    assert item['seed_boxes']==[[.1,.2,.3,.8]]
    boxes=item['seed_boxes']+[[.5,.2,.7,.8]]
    edit=dict(id=item['id'],revision=0,action='accepted',boxes=boxes)
    with pytest.raises(ValueError,match='all visible'):
        app.decide(dict(mode='missing',page_token=page['page_token'],edits=[edit]))
    app.decide(dict(mode='missing',page_token=page['page_token'],edits=[dict(edit,action='label')]))
    assert not store.accepted()
    with pytest.raises(ValueError,match='at least one'):
        detector.export_dataset(store,settings,store.job('export'),threading.Event(),store.accepted())
    page=app.page({'mode':['missing']});item=page['items'][0]
    app.decide(dict(mode='missing',page_token=page['page_token'],edits=[dict(edit,revision=item['revision'],complete=True)]))
    detector.export_dataset(store,settings,store.job('export'),threading.Event(),store.accepted())
    root=Path(store.status()['exports'][0]['path']).with_suffix('')
    samples=build_index([str(root/'*.tar')]).samples;assert len(samples)==1
    mapped=MappedShardStore()
    try:
        label=mapped.read(samples[0].components['.txt']).decode()
        assert label==detector.yolo_labels(boxes)
        # Pair this supplemental export with a small opposite-split sample so
        # the real training-input inspector can validate its supported schema.
        import tarfile,io
        metadata=json.loads(mapped.read(samples[0].components['.json']))
        with tarfile.open(root/'companion.tar','w') as archive:
            for suffix,data in [('png',(tmp_path/'thumbnail.png').read_bytes()),('txt',b'0 0.2 0.5 0.2 0.6\n'),('json',json.dumps(dict(split='val' if metadata['split']=='train' else 'train')).encode())]:
                member=tarfile.TarInfo('companion.'+suffix);member.size=len(data);archive.addfile(member,io.BytesIO(data))
        assert inspect_yolo_webdataset([str(root/'*.tar')])['total_count']==2
    finally:mapped.close()
    # Completed preparation preserves the accepted annotation.
    detector.prepare(store,settings,store.job('prepare'),threading.Event())
    assert len(store.accepted())==1
    source['signature']='changed'
    with pytest.raises(ValueError,match='source changed'):
        detector.export_dataset(store,settings,store.job('export'),threading.Event(),store.accepted())

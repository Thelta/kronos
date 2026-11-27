import hashlib
import threading
from pathlib import Path
from types import SimpleNamespace as NS

import duckdb
import numpy as np
import pytest

from kronos_analyzer.skill_review import engine, thumbnail
from kronos_analyzer.skill_review.web import App
from test_skill_review import add, candidate


def test_mode_isolation_and_portrait_labels(tmp_path):
    app = App(tmp_path)
    add(app.store, [candidate()])
    item = dict(candidate(), matches=[dict(label_id='A', character_id='A', similarity=.9)])
    add(app.stores['thumbnail'], [item])
    page = app.page({'mode': ['thumbnail']})
    edits = [dict(id='a', revision=0, action='accepted')]
    with pytest.raises(ValueError, match='mode changed'):
        app.decide(dict(page_token=page['page_token'], edits=edits))
    app.decide(dict(mode='thumbnail', page_token=page['page_token'], edits=edits))
    assert app.store.status()['counts'] == {'pending': 1}
    assert app.stores['thumbnail'].accepted()[0]['label'] == 'A'


def test_conflicts_and_exact_crop():
    base = dict(state='recognized', student_id='1', box_x1=1, box_y1=2, box_x2=5, box_y2=6)
    wrong = dict(base, student_id='2')
    unresolved = dict(base, state='unresolved')
    team = dict(members=['1'], slots=[base, wrong, unresolved, dict(base, state='missing'), dict(wrong, box_x1=None)])
    assert [s for _, s in thumbnail.conflicting_slots(dict(teams=[team]))] == [wrong, unresolved]
    image = np.arange(8*8*3).reshape(8,8,3)
    crop, box = thumbnail.crop_slot(image, wrong)
    np.testing.assert_array_equal(crop, image[2:6,1:5])
    with pytest.raises(ValueError):
        thumbnail.crop_slot(image, dict(wrong, box_x2=9))


def test_association_and_changed_pixels(tmp_path):
    image = tmp_path/'thumbnail.jpg'; image.write_bytes(b'pixels')
    path = tmp_path/'source.duckdb'
    with duckdb.connect(str(path)) as db:
        db.execute('CREATE TABLE thumbnail_analysis(analysis_id VARCHAR, is_current BOOLEAN, association_status VARCHAR, source_image_path VARCHAR, source_image_sha256 VARCHAR)')
        db.execute('INSERT INTO thumbnail_analysis VALUES (?,true,?,?,?)', ['a','roster_overlap_complete',str(image),engine.file_hash(image)])
        db.execute('CREATE TABLE raid_team_segments(attempt_index INT,team_index INT,started_frame_index INT,ended_frame_index INT)')
        db.execute('INSERT INTO raid_team_segments VALUES (0,0,10,20)')
        db.execute('CREATE TABLE thumbnail_team_segment_assignment(analysis_id VARCHAR,team_index INT,attempt_index INT,team_index_in_attempt INT,method VARCHAR)')
        db.execute("INSERT INTO thumbnail_team_segment_assignment VALUES ('a',0,0,0,'roster_overlap')")
        db.execute('CREATE TABLE thumbnail_team_slots(analysis_id VARCHAR,team_index INT,slot_index INT,state VARCHAR,student_id VARCHAR)')
        db.executemany("INSERT INTO thumbnail_team_slots VALUES ('a',0,?,'recognized',?)", [(i,str(i+1)) for i in range(3)])
    source = dict(video='v',analysis=str(path),teams=[dict(start=10,end=20,seq=1,members=['1','2','3'])])
    assert len(thumbnail.read_source(source)['teams']) == 1
    assert not thumbnail.read_source(source, [(1,'1')])['teams']
    assert not thumbnail.read_source(dict(source, teams=[dict(start=11,end=20,seq=1,members=['1'])]))['teams']
    # L1 writes only confident pairings, so a partial association is usable.
    with duckdb.connect(str(path)) as db:
        db.execute("UPDATE thumbnail_analysis SET association_status='roster_overlap_partial'")
    assert len(thumbnail.read_source(source)['teams']) == 1
    image.write_bytes(b'changed')
    with pytest.raises(ValueError, match='pixels changed'):
        thumbnail.read_source(source)
    with duckdb.connect(str(path)) as db:
        db.execute("UPDATE thumbnail_analysis SET association_status='roster_overlap_none'")
    with pytest.raises(ValueError, match='association needs review'):
        thumbnail.read_source(source)


def test_row_alignment_handles_swaps_and_abstains_on_ambiguity():
    teams = [dict(start=0,members=['a','b','c','d','e','f']),
             dict(start=10,members=['g','h','i','j','k','l'])]
    def slots(ids, state='recognized'):
        return [dict(state=state,student_id=s) for s in ids]
    rows = {0: slots('ghij') + slots('ab','unresolved'), 1: slots('abcd')}
    assert thumbnail.align_rows(rows,teams) == {0:teams[1],1:teams[0]}
    # No majority, equal scores, repeated identities, or competing rows.
    assert not thumbnail.align_rows({0:slots('abcghi')},teams)
    assert not thumbnail.align_rows({0:slots('aaaaaa')},teams)
    assert not thumbnail.align_rows({0:slots('abcd'),1:slots('abcef')},teams)
    assert not thumbnail.align_rows({0:slots('abcdef','unresolved')},teams)
    assert not thumbnail.align_rows({0:slots('abcd')},[teams[0],dict(members=list('abcdxy'))])


def test_identity_export_loads_and_masks_auxiliary_targets(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'packages/kronos-train/src'))
    from PIL import Image
    from kronos_shared.synthetic import synthetic_row_from_dict
    from kronos_shared.webdataset_io import load_classification_shards
    from kronos_train.data import SyntheticCardDataset, collate_samples
    from kronos_train.pipeline import compute_losses, move_batch_to_device
    import torch
    # Keep this target/mask test independent of optional torchvision transforms.
    monkeypatch.setattr('kronos_train.data.build_transforms', lambda size: lambda image: torch.zeros(3,size,size))

    app = App(tmp_path); store = app.stores['thumbnail']
    path = store.root/'crop.png'; Image.new('RGB',(4,3)).save(path)
    item = dict(candidate(), crop_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                matches=[dict(label_id='A', character_id='A', similarity=.9)])
    add(store,[item]); store.register_media('a',path)
    store.decide([dict(id='a',revision=0,action='accepted')])
    monkeypatch.setattr(thumbnail,'validate_sources',lambda *args: None)
    engine.export_dataset(store,{},store.job('export'),threading.Event(),store.accepted(),category='thumbnail')
    root = Path(store.status()['exports'][0]['path']).with_suffix('')
    rows, images, _ = load_classification_shards([str(root/'*.tar')],row_factory=synthetic_row_from_dict)
    try:
        assert rows[0].identity_only and rows[0].star_value is None
        dataset = SyntheticCardDataset(rows=rows,dataset_root=root,character_to_index={'A':0},image_size=16,image_store=images)
        batch = move_batch_to_device(collate_samples([dataset[0]]),torch.device('cpu'))
        assert batch['non_empty_mask'].tolist() == [True]
        assert batch['auxiliary_mask'].tolist() == [False]
        assert torch.isnan(batch['star_boxes']).all()
        outputs = dict(empty_logits=torch.zeros(1,requires_grad=True),identity_logits=torch.zeros((1,2),requires_grad=True))
        config = NS(data=NS(image_size=16),losses=NS(**{k+'_weight':1 for k in ['identity','empty','star','star_color','assist','star_box']}))
        loss, parts = compute_losses(config,outputs,batch)
        assert parts['identity_loss'] > 0
        assert all(parts[k+'_loss']==0 for k in ['star','star_color','assist','star_box'])
        loss.backward()
        # Mixed batches must still supervise annotated rows, and ignore even
        # invalid placeholder labels on the identity-only row.
        from dataclasses import replace
        annotated = replace(rows[0], identity_only=False, star_value=3, star_color='yellow')
        dataset.rows.append(annotated)
        mixed = collate_samples([dataset[0], dataset[1]])
        mixed['star_indices'][0] = 999
        outputs = dict(empty_logits=torch.zeros(2),identity_logits=torch.zeros((2,2)),
                       star_digit_logits=torch.zeros((2,5)),star_color_logits=torch.zeros((2,2)),
                       assist_logits=torch.zeros(2))
        _, parts = compute_losses(config,outputs,mixed)
        assert parts['star_loss'] > 0 and parts['assist_loss'] > 0
    finally:
        images.close()

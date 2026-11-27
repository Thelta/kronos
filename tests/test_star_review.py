import hashlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from kronos_analyzer.skill_review import engine, star_review
from kronos_analyzer.skill_review.web import App
from test_skill_review import add, candidate


def test_star_queue_uses_identity_not_slot_and_preserves_unknown():
    slot = dict(state='recognized',student_id='1',character_id='A',box_x1=0,box_y1=0,
                box_x2=4,box_y2=3,star_color='yellow',star_value=5)
    source = dict(teams=[dict(members=['1'],stars={'1':22},slots=[slot])])
    _, _, target, observed = list(star_review.star_candidates(source))[0]
    assert target.code == 22 and observed.code == 15
    slot['star_color']='blue';slot['star_value']=2
    assert not list(star_review.star_candidates(source))
    slot['star_value']=None;source['teams'][0]['stars']['1']=None
    assert list(star_review.star_candidates(source))[0][2:] == (None,None)
    slot['state']='unresolved'
    assert not list(star_review.star_candidates(source))
    slot['state']='recognized';slot['student_id']='other'
    assert not list(star_review.star_candidates(source))


def test_star_export_and_independent_training_masks(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'packages/kronos-train/src'))
    from PIL import Image
    import torch
    from kronos_shared.synthetic import load_synthetic_rows
    from kronos_train.data import SyntheticCardDataset,collate_samples
    from kronos_train.pipeline import compute_losses,move_batch_to_device
    monkeypatch.setattr('kronos_train.data.build_transforms',lambda size:lambda image:torch.zeros(3,size,size))
    app=App(tmp_path);store=app.stores['stars']
    path=store.root/'crop.png';Image.new('RGB',(4,3)).save(path)
    item=dict(candidate(),proposed='22',crop_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
              matches=[dict(label_id='22',character_id='A',star_value=2,star_color='blue')])
    add(store,[item]);store.register_media('a',path)
    page=app.page({'mode':['stars']})
    with pytest.raises(ValueError,match='mode changed'):
        app.decide(dict(mode='thumbnail',page_token=page['page_token'],edits=[dict(id='a',revision=0,action='accepted')]))
    app.decide(dict(mode='stars',page_token=page['page_token'],edits=[dict(id='a',revision=0,action='accepted')]))
    monkeypatch.setattr(star_review,'validate_sources',lambda *args:None)
    engine.export_dataset(store,{},store.job('export'),threading.Event(),store.accepted(),category='stars')
    root=Path(store.status()['exports'][0]['path']).with_suffix('')
    rows=load_synthetic_rows(root/'manifest.jsonl')
    assert rows[0].stars_only and not rows[0].identity_only
    assert (rows[0].star_value,rows[0].star_color)==(2,'blue')
    dataset=SyntheticCardDataset(rows=rows,dataset_root=root,character_to_index={'A':0},image_size=16)
    batch=move_batch_to_device(collate_samples([dataset[0]]),torch.device('cpu'))
    assert batch['auxiliary_mask'].tolist()==[True]
    assert batch['identity_mask'].tolist()==batch['assist_mask'].tolist()==[False]
    outputs=dict(empty_logits=torch.zeros(1,requires_grad=True),star_digit_logits=torch.zeros((1,5),requires_grad=True),
                 star_color_logits=torch.zeros((1,2),requires_grad=True))
    config=NS(data=NS(image_size=16),losses=NS(**{k+'_weight':1 for k in ['identity','empty','star','star_color','assist','star_box']}))
    loss,parts=compute_losses(config,outputs,batch)
    assert parts['identity_loss']==parts['assist_loss']==parts['star_box_loss']==0
    assert parts['star_loss']>0 and parts['star_color_loss']>0
    loss.backward()


def test_export_invalidates_changed_reviewed_stars(monkeypatch):
    source=dict(video='v')
    monkeypatch.setattr(star_review,'sources_with_stars',lambda path:[source])
    monkeypatch.setattr(star_review,'evidence_marks',lambda *args:{'v':[]})
    monkeypatch.setattr(star_review,'read_source',lambda *args:dict(signature='changed-star'))
    with pytest.raises(ValueError,match='reviewed stars changed'):
        star_review.validate_sources([dict(video='v',source_signature='old-star')],dict(review_store='unused'))

import json, subprocess
from pathlib import Path
import duckdb
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
DB=ROOT/'outputs/debug/drumbarka1/profile_ops_9/drumbarka1.analysis.duckdb'
OUT=ROOT/'outputs/debug/drumbarka1/gauge_jump_sequences'; OUT.mkdir(parents=True,exist_ok=True)
targets=[207000,467600,1046800,501200]
con=duckdb.connect(str(DB),read_only=True)
run=con.execute('select source_video_path,analysis_fps from analysis_run').fetchone()
rows=[]
for target in targets:
    got=con.execute('''select rf.frame_index,rf.video_time_ms,fe.cost_gauge_raw,fe.scene_payload_json,fe.scene_diagnostics_json
      from raid_frames rf join frame_events fe using(frame_index)
      where rf.video_time_ms between ? and ? order by rf.video_time_ms''',[target-600,target+600]).fetchall()
    seq=[]
    for fi,tm,raw,payload,diag in got:
        d=json.loads(diag or '{}').get('cost_gauge') or {}; p=json.loads(payload or '{}')
        seq.append({'frame_index':fi,'video_time_ms':tm,'cost_gauge_raw':raw,'original_cost':p.get('cost'),'timer':p.get('timer'),
          'method':d.get('method'),'sign_source':d.get('sign_source'),'color_confidence':d.get('color_confidence'),
          'capacity':d.get('capacity'),'region_xyxy':d.get('region_xyxy'),'bar_quad_xy':d.get('bar_quad_xy'),
          'accepted':d.get('accepted'),'value':d.get('value'),'color_state':d.get('color_state')})
    rows.append({'target_time_ms':target,'target_frame_index':round(target*run[1]/1000),'rows':seq})
frames=sorted({r['frame_index'] for s in rows for r in s['rows']})
frame_dir=OUT/'frames'; frame_dir.mkdir(exist_ok=True)
expr='+'.join(f'eq(n,{n})' for n in frames)
subprocess.run(['ffmpeg','-y','-i',str(run[0]),'-vf',f"select='{expr}'",'-vsync','0',str(frame_dir/'frame_%06d.jpg')],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
decoded=sorted(frame_dir.glob('frame_*.jpg'))
manifest={'source_video_path':run[0],'analysis_fps':run[1],'db':str(DB),'decode_filter_frames':frames,'sequences':rows}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
font=ImageFont.load_default()
for si,s in enumerate(rows,1):
    tiles=[]
    for i,r in enumerate(s['rows']):
        im=Image.open(decoded[sum(len(x['rows']) for x in rows[:si-1])+i]).convert('RGB')
        crop=im.crop((1000,820,1920,1080)).resize((920,260))
        canvas=Image.new('RGB',(920,310),'#18202b'); canvas.paste(crop,(0,50)); d=ImageDraw.Draw(canvas)
        label=f"fi {r['frame_index']}  t {r['video_time_ms']}ms  raw {r['cost_gauge_raw']}  cost {r['original_cost']}  cap {r['capacity']}  conf {r['color_confidence']}"
        d.text((6,8),label,fill='white',font=font); d.text((6,28),f"{r['method']} / {r['sign_source']} / {r['color_state']}",fill='#b9d7ff',font=font); tiles.append(canvas)
    sheet=Image.new('RGB',(920,310*len(tiles)),'#18202b')
    for i,t in enumerate(tiles): sheet.paste(t,(0,310*i))
    sheet.save(OUT/f'sequence_{s["target_time_ms"]}.jpg',quality=90)

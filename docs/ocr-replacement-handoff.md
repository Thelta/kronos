# Handoff: replacing OCR with custom detection and readers

Status: design discussion, nothing built or trained. The user is not satisfied with
where the design landed and suspects something is being missed. Do not restart a
broad brainstorm; the user is tired of circular design talk. Bring concrete,
measurable steps and check local evidence before claiming anything.

## Goal

`F:\projects\kronos` analyzes Blue Archive raid videos. Today it runs full-frame
RapidOCR (behind `OCREngine`) and classifies scenes from keywords
(`src/kronos_analyzer/scene_detection.py`, `src/kronos_analyzer/data/scene_definitions.json`),
then extracts fields per scene (`character_select.py`, `raid.py`, `result.py`).

The user wants to drop OCR entirely and use a custom YOLO detector for scene
recognition and component detection, plus small custom readers for text and
numbers. Reasons: full OCR finds and reads everything in the frame, and it fails
in dumb ways (example: it repeatedly cannot find the student "Niko").

## User constraints and preferences

- One-person project. Does not want to review large amounts of real data.
- Real rosters in a raid are very similar, so real data has little student diversity.
- Wants OCR gone completely, not kept as a fallback in the final design.
- Wants to remove "anchor" usage: locating things by offsets from other things.
  Aspect ratio varies between recordings, and the game has its own letterbox mode,
  so cross-screen offsets break.
- Wants popups recognized eventually; some contain useful data.
- Wants the current single `portrait` class split into skill card and the raid
  student portrait card.
- Biggest stated problem: how to structure output for composite components, e.g.
  the character-select student pane, which has a star grade and a name that can
  wrap to two lines; recognition has needed very tight crops.
- Negatives are the main worry with synthetic-only training: models trained
  without them fire on things that are not there.
- From the user's saved memory: portraits appear everywhere and are not scene
  evidence; OCR detection on small crops is weak; server PP-OCR models are worse
  than mobile on this UI; the skill ArcFace model is synthetic-only; keep training fp32.

## Existing assets

- Synthetic renderers: `F:\projects\shittim\lib\synthetic_cards` (NGUI prefab
  simulator). Already renders formation student panes (`formation.py`, returns
  per-field boxes: name, level, grade, role, range, attack, armor, leader,
  assist, start_skill), boss HP bar (`boss_hp.py`, returns named boxes), raid
  clock, battle cost badge, skill cards, portrait cards, damage floaters, game text.
- Detection generator: `generate_detection_dataset` in `lib/synthetic_cards/generator.py`.
  It writes every box as `"class": 0`; the manifest already records `card_source`
  per card. `distractor_icons_dir` exists for distractor sprites.
- Training data: `F:\kronos-training` (e.g. `portrait-detection` 350 synthetic
  single-class images, `real-skill-cards` 93 real screenshots single-class,
  several classification datasets). Reviewed real detection data:
  `C:/Users/atilh/Desktop/re123/labeled_real_data/review` (245 accepted, single class).
- Existing YOLO training: `packages/kronos-train` (`configs/yolo26_v1.sample.json`,
  `docs/yolo26_training.md`), YOLO26n single class `portrait`.
- Non-OCR HUD readers already in kronos: pause-button template tracker
  (`hud_anchor.py`), AUTO goldness from a fixed frame region
  (`data/auto_button_goldness.json`), timer CTC reader, cost classifier.
- Game data: decoded Excel tables at `F:/assdown-out/jp/<rev>/table/decoded`;
  exported prefabs e.g. `F:/assdown-out/jp/r97_s71wespocqarqo4ywey2/bundle/assets/ExportedProject/Assets/_MX/AddressableAsset/UI/UIBattle.prefab`.

## Measured facts

- 347 analyzed videos exist as `outputs/**/*.analysis.duckdb`. Table `frame_events`
  has `scene`, `scene_detection_json`, `ocr_lines_json` per sampled frame; table
  `analysis_run` has `source_video_path`.
- Frame totals across them: raid 844,833; no scene 82,849; raid_pause 57,609;
  result 28,418; character_select 21,346; raid_notification 2,733 (about 1.04M).
- Only 10 of the 347 `source_video_path` values exist on disk; most point at an
  old `D:\` drive. Whether the files exist elsewhere is unchecked.
- In an 8-video sample, character select was 0–4% of frames and raid 86–100%.
- Name label (`Label_Name` in shittim `ui_formation_scene.json`): 274x90 on main
  striker and support cards, 539x90 on the wide special card; font 42,
  spacing_x -1, spacing_y 5, ShrinkContent, centre pivot; max 2 lines on main,
  no cap on support. Two lines never fit at 42, so wrapped names shrink to 40.
- Of 281 SchaleDB JP names: 232 one line and 49 two lines on the 274 labels,
  none three lines, all one line on the wide label. Per-name table:
  `outputs/name_line_counts/name_lines.csv` (script `name_lines.py` next to it).
- 7-character names (67, e.g. ハナコ（水着）) fit on one line at size 40 by 1 px in
  the simulator, and one real screenshot shows them on one line, but OCR
  fragments like （水 / 着） appear in 23 videos, so they wrap in some layout not
  yet identified.

## Changes made (uncommitted, in shittim)

- `lib/synthetic_cards/ngui.py` `_wrap_plain_text`: name wrapping now avoids
  starting a line with certain characters. First fix covered only `）` and was
  verified (109 NGUI/formation tests pass, regenerated table matches real
  footage, e.g. ハルカ（ドレ | ス）). A later session replaced it with the game's own
  lookahead rule using a 35-character list from `ConstCommonExcel.UILabelCharacterWrap`
  (found via Ghidra); it reports 268 related tests passing and that only
  ネル／トキ（バニーガール） change on formation cards. That second change has not been
  independently verified. `ngui.py` also has unrelated older uncommitted edits.
- Tests in `tests/test_synthetic_ngui_unit.py`, doc section in
  `docs/ngui_text_reconstruction.md`.
- Open: the formation asset loader points at `MALGUNBD.ttf`
  (`lib/synthetic_cards/assets.py` near line 406), while the JP client font used
  for measurements is `U-OTF-ShinMGoUpr-DeBold.otf`.

## Ideas rejected by the user, and why

- Embedding model (ArcFace-style) on the whole name crop: poor odds on
  near-identical names such as ハナコ vs ハナコ（水着）.
- Keeping OCR only on character-select frames: user wants OCR gone.
- Finding the game rectangle once per video and reading everything from a
  prefab position table: breaks with aspect ratio and the in-game letterbox mode.
- Deriving pause button, AUTO button and cost gauge from a neighbouring detected
  anchor: this is the anchor usage the user wants removed, and aspect ratio breaks it.
- Squad tab as its own detector class: too generic (white box with "部隊N").

## Where the design currently stands (not accepted)

- Detect directly every element that is read or used as scene evidence
  (boss HP bar, raid clock, cost badge, cost gauge, pause, AUTO, skill card,
  student card, formation panes main/support/empty).
- Derive only sub-fields inside a detected box (name/level/star inside a pane,
  HP digits/groggy/ATG inside the boss bar), using prefab geometry.
- Detect a group where one piece is too plain (the squad tab column, then find
  the dark selected row inside it).
- Scene = rule over which chrome classes co-occur, held over consecutive frames.
- Names: small CTC line reader scored against the closed student-name list;
  split two-line names at the label's middle row (block is centre-pivoted).
- Popups: one generic class; kind read from the title later.
- Boss-specific widgets: derived if inside the HP bar's box, otherwise own class
  only if their data is needed.
- Negatives: out-of-domain footage as empty-label images; fuller synthetic scenes.

Why the user is still unhappy (assistant's reading, not confirmed): the result is
essentially the user's starting plan; each component still costs a class, a
renderer and sometimes a reader; and every piece is an untested bet.

## Last proposal, not yet answered by the user

Use the 347 analyzed videos as free labelled real data for scenes and HUD chrome
(the user's objections to real data are about review effort and student
diversity, which do not apply here):

- Train scene recognition as a whole-frame image classifier on the existing scene
  labels; the 82,849 no-scene frames are real negatives, including whatever
  authors splice in.
- HUD element boxes: the HUD does not move within a video, so the per-video
  median OCR box of e.g. COST or the timer labels every raid frame of that video.
- Caveats: the model learns OCR's consistent errors; most source videos are not
  at their recorded paths; an OCR text box is not the full widget box.
- Unverified idea: skill cards already identify the attempt's students, so the
  name reader could choose among ~6 candidates instead of 281.

## Proposed validation order (each with a pass mark)

1. Synthetic-only raid detector (boss HP bar, clock, cost badge, skill card;
   needs per-class labels in the shittim detection generator). Pass: raid /
   not-raid agrees with existing scene labels on nearly all frames; inspect only
   disagreements.
2. Name reader trained on shittim renders, evaluated on real crops cut with the
   stored OCR boxes. Pass: matches OCR where OCR was right, reads frames where
   OCR failed.
3. Formation pane detection. Pass: stored OCR name boxes fall inside the derived
   name region on nearly all frames.

Steps 1 and 2 are independent. If the real-data proposal above is accepted,
step 1 changes to training on the existing labels instead of synthetic frames.

## Open questions

- Which direction the user wants: synthetic-only detection, real labels from the
  existing analyses, or a mix.
- Where the 337 missing source videos are.
- Whether 7-character names wrap in some card layout.
- Which bosses have extra HUD widgets, and where they sit in the prefabs.
- Renderers do not exist yet for result, pause menu, notification, loading tip,
  popups and squad tabs.

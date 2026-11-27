# YOLO scene and component detection

Run YOLO over the recorded frame to find UI structures. Route the frame using detections that identify a screen or overlay, then run the existing field readers on crops from the source frame. A formation pane gets a second detection pass at crop resolution for its grade and name lines. This lets the scene detector use a practical input size while the name reader keeps the original pixels. The target analyzer has no RapidOCR dependency.

## Evidence from S91

`G:/kronos-analysis/S91` has 142 analysis files and 142 matching MP4s. The review sampler exported 36 frames from 12 prior scene and overlay hints, with up to three videos per hint. The prior OCR output supplies search timestamps. The decoded frame supplies the evidence used for review.

| Observation | Consequence |
| --- | --- |
| The current `portrait` ONNX checkpoint fired on all three formation samples, all three pause samples, two of three result samples, and a Battle Select frame with an edited-in card grid at confidence ≥ 0.50. | Use portrait detections for extraction only. Include edited-in cards in the routing challenge set. |
| Two sampled `raid_notification` frames were give-up confirmations over the pause dialog. The third was a confirmation over formation. | Keep the base scene and overlays separate, including stacked modals. The detection of a confirmation alone cannot identify its base scene. |
| Two sampled `generic_dialog` frames were squad information, and one was a formation-change confirmation. Some `character_select` frames also contained an editor overlay. | Label native modal panels as an object class and use directly visible subtype markers for the panels we extract. Treat editor overlays as a separate source of distractors. |
| `loading_tip` was available in 46 videos, Battle Select in 23, start-skill popup in 33, and support request in 16. | Start with a handful of diverse videos per UI family. Select additional samples by model error and visual novelty. |
| The old detector review has 64 files named `*_negative.txt`, of which 62 are empty. The paired screenshots include live raids with HUD and Battle Complete screens. | Re-evaluate these per target class before assigning empty labels. |

The 36-frame review is a pilot. It deliberately repeats some video sources across categories and contains no training labels. Recreate it with a new output directory when selecting another batch.

```powershell
.venv\Scripts\python.exe tools/sample_yolo_scene_review.py `
  --season G:/kronos-analysis/S91 `
  --output outputs/scene_probe/yolo-s91 `
  --per-hint 3
```

## Scene and popup routing

- Train on actual screen chrome used for decisions, such as the boss HUD, raid clock, formation controls, result banner and loading tip panel. A scene rule references named classes in config. For example, a raid candidate can require a boss HUD and raid clock in a plausible arrangement, with a loading or menu blocker taking priority. Add portrait and skill-card boxes independently of the route.
- Distinguish between visible UI and the action an analyzer can take. A pause or confirmation dialog can overlay a raid with its HUD still visible. Keep the detected HUD boxes, track the overlays separately and suppress the affected readers. Associate a modal subtype cue only with the panel that contains it. Record an unknown subtype for a detected panel without a supported marker. Leave the base scene unknown when a first frame is fully covered. Carry a confirmed base through a brief occlusion with explicit provenance.
- Use typed boxes for the popup families we route or read. The prototype uses `pause_panel`, `start_skill_panel`, `squad_info_panel`, `confirmation_panel`, and `other_modal`. `other_modal` covers observed unsupported families such as support request. Keep entire popup families out of training when testing how often that class catches unseen designs.
- Use visual scales and real fixture coverage to decide whether a HUD-sized object fits the first pass. Train the initial whole-frame experiment at 640 and 1280 with the same split, then compare recall and runtime at the recorded resolution and for inset gameplay. Crop detected regions on the original frame after reversing the model's resize and padding. Avoid assigning downstream crop positions from the pause button or a guessed viewport.

## Detection targets and output

Use `skill_card` for the gameplay skill widget and `raid_student_portrait` for the regular roster portrait widget used in raid UI. Define the box edges on real examples before converting labels. For `skill_card`, keep the existing card-body crop convention used by the skill recognizer. If the cost number is needed as a field, detect the badge separately. A grayed skill card has the same kind. Match synthetic pairs with the same student art in both widget styles so the detector has to learn the frame and chrome. Define a separate label later if a popup slot presents a visually distinct widget with extraction requirements of its own.

The old `F:/kronos-training/portrait-detection` manifest contains 2,842 `skill` and 2,360 `regular` render instances with separate provenance. It also contains 350 `real_crop` instances, one per image. The paired YOLO label files put all 5,552 boxes in class 0. Remap `skill` and any visually verified `regular` render style from the manifest. Generate fresh clean compositions for training unless the third source has been typed. Leaving the pasted `real_crop` present and dropping its label would teach the model to suppress potentially valid cards. The numbered labels in `real-skill-cards` are also legacy labels. Shittim's reader for that corpus pairs a portrait box with an optional crop box, so the existing IDs cannot directly encode the two new kinds.

Keep YOLO's output flat. Kronos already exposes a `Detection` containing a class name, score and frame-space box. The analyzer adds object relationships and field values in its own output. For example, a pane can contain a grade and two ordered line crops, with a single resolved student identity. This sketch omits other fields.

```json
{
  "base_scene": "character_select",
  "overlays": [],
  "formation_panes": [
    {
      "box_xyxy": [401, 710, 587, 776],
      "grade": {"box_xyxy": [407, 752, 433, 772], "value": 3},
      "name": {
        "line_boxes_xyxy": [[440, 736, 570, 752], [469, 754, 537, 769]],
        "text": "ハルカ（ドレス）"
      }
    }
  ]
}
```

Map each child box back to frame coordinates and keep the pane that produced it. That makes grouping deterministic even with adjacent panes, and avoids predefined roster slots. Store localization and recognition confidence separately. The analyzers can leave a field missing when its widget is hidden or unsupported.

## Student name crops

Detect the visible formation information pane once per student. On its source-pixel crop, run a small field detector with `formation_name_line` and `formation_grade_badge`. A line gets a box around visible glyph ink, with a small padding policy tested on actual detector residuals. A two-line name gets two instances of the same class. Order those crops by vertical position, run one line reader on each, and score the concatenated reading against the full locale-specific student catalog. Preserve the raw reading and abstain on a weak or ambiguous match. Batch the pane crops and run this stage on selected formation frames. Refresh the readings when the visible roster changes.

Shittim's `RenderedFormationCard.name_box` is the widget quad. Its NGUI renderer already tracks painted label ink by identity, and the raid clock renderer uses that output. For the formation renderer, add per-line ink boxes and the corresponding laid-out strings from its final glyph placement. Keep the existing widget box for geometry comparisons and grade separately. Feed synthetic line crops to the reader with controlled crop jitter, scale, downsampling and compression. Use student names sampled across the catalog, including short names like Niko and pairs like Hanako and Hanako (Swimsuit).

I rendered five names in each of three Shittim formation layouts using the cached prefab and current JP bold font. At 0.55 UI scale, the main striker widget measured 152×51 px while the painted text measured 43×17 px for Niko and 127×46 px for Haruka (Dress). The same Haruka name fit on one line in the wider main Special layout. That variation is large enough to put glyph coverage, neighboring ink and exact-name accuracy ahead of box IoU as acceptance metrics. These measurements are from render output and do not establish real reader accuracy.

Use a small real challenge set to isolate failures. First compare exact-name accuracy using hand-checked line boxes, then repeat on the detector's crops and on a single widget-bounds crop as a baseline. Count clipped lines, missing second lines, nearby grade or level ink, wrong same-prefix names and abstentions. A missed second line can produce a confident match to the base student. When a one-line reading is a prefix of a catalog name, verify the line count on a broader name-region crop before accepting it. Preserve that case in the holdout across layouts and recording resolutions.

## Negative data with a bounded review loop

1. Generate paired synthetic examples on the same backgrounds. Add and remove a target widget while leaving comparable foreground clutter. For example, use the same student art as a roster portrait, as a skill card and in unrelated thumbnail art. Vary scale, dimming, viewport inset and compression independently of the class. Render an all-background sample only when every trained class is absent.
2. Bootstrap from clean synthetic positives. Use real raid actions, loading tips, pause/result transitions, Battle Select, and edited-in card grids as challenge cases. Keep their expected visible boxes explicit. A result frame can be negative for `skill_card` and positive for `raid_student_portrait` and `result_banner`. On a multi-class YOLO dataset, an empty label means every trained target is absent. If existing labels only cover one class, keep the frame out of full-frame training until the remaining targets are accounted for. [Ultralytics detection dataset format](https://docs.ultralytics.com/datasets/detect/#ultralytics-yolo-format)
3. Run the baseline on videos reserved for mining. Pool detections by video, time span, predicted class and similar crop appearance. Review a representative of each repeated mistake and add a few examples where the model remains confidently wrong. A static error lasting 40 seconds should supply one review item. Include some verified positives in the same real context so real encoding or publisher overlays cannot become the shortcut for an empty label.
4. Hold out complete source videos, group copies of the same footage or templates, and include another boss or season for the final evaluation. Report false scene segments per hour and missed scene segments by type. For objects, compare false positives per video minute and recall at the same operating point. Report threshold curves and per-bucket results before choosing a production threshold. Keep the held-out videos out of mining and retraining.

Start the first training comparison with boss HUD, raid clock and the two card types, using synthetic-only positives and controlled distractors. Compare it to the same recipe with a small verified batch of real hard negatives and matched positives, using the same real holdout in both runs. Measure raid HUD presence, card-type confusions and false raid routes on loading and menus. Leave the full scene router migration until result, formation and popup cues have their own holdout examples. Run the formation crop experiment as its own slice so its outcome is independent of raid routing quality. The current training entry point needs explicit grouped splits and configurable `amp=False` before using it for this comparison.

## Popup labels and the merge

The popup detector uses the same frame and YOLO output as scene and component detection. Teach it the following boxes from the sampled recordings. Draw the white panel edges, including the header and buttons. Omit the dimmed backdrop and drop shadow. Draw two boxes when both stacked panels are identifiable. Label a partially covered panel only when its edges can be placed reliably from what remains visible. Leave ambiguous frames out of the training subset. Keep media from a held-out source out of training and any cutout augmentation.

| Label | What to box | What happens at runtime |
| --- | --- | --- |
| `pause_panel` | Pause window with its toolbar, including when the rim is visible behind a confirmation. | Establish or retain raid and suspend raid readers. |
| `start_skill_panel` | Start-skill window from the header to the buttons. | Open the start-skill handler. |
| `start_skill_selection` | The blue selected-cards strip plus the row of thumbnails directly under it. | Accept roster portrait detections contained inside this strip, in left-to-right order. The six candidates in the upper grid do not feed this handler. |
| `squad_info_panel` | Squad information window with its tabs and visible cards. | Send contained roster portraits to the squad-information handler. Tab, name, or other field extraction can be added when needed. |
| `confirmation_panel` | The observed notification or formation-change confirmation, including when it sits over another panel. | Record the overlay and mask the covered regions. A confirmation provides no base-scene evidence. |
| `other_modal` | An unsupported but recognizable native panel, such as Support Request. | Record the overlay and mask the covered regions. It provides no extraction jobs. |

Use `sample_yolo_scene_review.py --hint` with `start_skill_popup`, `generic_dialog`, `raid_pause`, `raid_notification` and `support_request` to find individual clips. `generic_dialog` includes both squad information and formation changes and must be identified from the picture. Annotate one representative frame per video and family first, then cover a different layout or a stacked example before adding more frames of the same look. The replay annotations are intentionally sparse outside the fields under test. A full-frame training export must account for every visible class it trains, including HUD, panes and portraits underneath a popup when those widgets remain visible. For a popup-only experiment, generate the dataset with only popup targets in its class list. Use fully labeled compositions or fully labeled real frames for the eventual shared detector. A seen-family holdout and a separate unseen-family holdout measure different kinds of popup recall.

`route_ui_frame` takes the existing `YOLOModelLayer` detections in source-frame coordinates. It reads the rules in `config/ui_frame_routing.sample.json`, checks blockers and base-scene evidence, and attaches crop jobs to the base or to the panel that owns them. A panel can use a detected grouping box like `start_skill_selection` to further restrict the jobs. Intersections with a covering panel suppress a job rather than handing a clipped crop to a reader. The layer order comes from the popup policies. Two overlapping panels at the same configured layer leave the shared area ambiguous.

The production integration point is the primary frame stage in `offline_analyzer.py`, where `_publish_mobile_ocr_batch` currently publishes scene evidence and the decoded frame. A YOLO primary stage would publish the same frame index and timestamp with `UIFrame` evidence. Each crop job is dispatched to the named reader once. The formation reader returns one record per pane, including its local name and grade, while the portrait recognizer services the panel jobs. Raid clock and skill-card jobs go to the existing raid model owners. Keep a single event per sampled frame in `frame_events`. Store boxes and panel ownership in `scene_detection_json`, and attach reader values to their owning pane or panel in `scene_payload_json`. The compatibility view should emit `raid_pause` for a suspended raid so the current session aggregator continues to skip those frames. No new frame or attempt is created when a popup opens.

For attempt-level data, keep the popup results as observations attached to the same video and frame. Build the deployed roster from the selected formation run. Associate popup identities by canonical student ID only within that run, using the existing attempt boundary. Promote a complete start-skill selection only from the track that belongs to the selected formation run. An incomplete or contradictory read remains candidate evidence. Popup cards do not supply rows to the base roster, and screen position does not join students across frames.

The runnable replay uses manual input boxes or an exported ONNX detector with the same routing interface. The fixture contains ten real S91 frames. The optional existing ArcFace model produces raw identity candidates on the selected popup crops. It has not been calibrated for this use, particularly for dimmed portraits. The pilot does not train the new YOLO classes or wire this stage into the production analyzer.

```powershell
.venv\Scripts\python.exe tools/replay_yolo_frame_routing.py `
  --images outputs/scene_probe/yolo-s91 `
  --annotations tests/fixtures/ui_frame_routing_s91.json `
  --policy config/ui_frame_routing.sample.json `
  --portrait-model outputs/kronos_arcface_star_v6_count_s7.onnx `
  --portrait-cache outputs/portrait_embeddings.star_v6_count_s7.duckdb `
  --output outputs/scene_probe/yolo-popup-recognition
```

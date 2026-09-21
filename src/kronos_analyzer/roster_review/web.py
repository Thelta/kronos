"""Review page for the L2 store: read the signals, record the verdict.

One video at a time, every signal's claim for every segment side by side, and
the raw OCR readings that produced the ``character_select`` claim -- the point
of the page is to show what the recogniser actually saw, not a cleaned-up
summary of it, because a plausible-looking wrong name is exactly the failure a
human is here to catch. Raw readings stay in Japanese and untouched; the EN name
sits beside the JP one everywhere else purely to make scanning faster.

Portraits carry most of the load. ``シロコ`` versus ``シロコ＊テラー`` is a
two-character difference in text and two completely different pictures, so a
wrong pick is caught at a glance instead of by careful reading.

Server-rendered HTML on ``http.server``. No auth, no framework, no build step.

Evidence is opened, never preloaded. Each signal's evidence sits behind a
control the reviewer clicks: the source video seeked to the formation screen for
``character_select``, the thumbnail with a box drawn on the student for
``thumbnail``, and the parsed line inline for ``description``. A page of six
segments transfers no video bytes until one is asked for, which is what makes
showing 260MB of evidence per video affordable at all -- see :mod:`.media` for
the range serving that lets the player seek instead of downloading.
"""

from __future__ import annotations

import html
import json
import tempfile
import threading
import urllib.parse
from dataclasses import dataclass
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..student_identity import DEFAULT_PORTRAIT_URL_TEMPLATE, student_portrait_url
from .evidence_wrong import (
    EVIDENCE_AUTHORED_SIGNALS,
    segment_marks,
    sync_segment_marks,
)
from .join import StudentJoin
from .media import content_type_for, parse_range, read_slice
from .raid_graph import (
    RaidGraphError,
    compute_graph,
    render_document,
    render_message,
)
from .schema import connect
from .stars import (
    STAR_STATES,
    decode as decode_star,
    from_l1_roster,
    from_thumbnail,
    raw_l1_reading,
)
from .slots import (
    SLOT_PRECEDENCE,
    STRIKER_SLOTS,
    OrderDiscrepancy,
    SlotOrder,
    assign_slots,
    assign_role_slots,
    order_discrepancy,
    resolve_slot_order,
    signal_positions,
)
from .truth import (
    MAX_ROSTER_SIZE,
    ROSTERLESS_STATUSES,
    TruthMember,
    TruthRecord,
    current_truth,
    prefill_members,
    resolve_status,
    write_truth,
)
from .thumbnail_boxes import ThumbnailLayout, layout_for
from .video_status import (
    DISABLE_REASONS,
    current_video_status,
    set_video_status,
)

STYLE = """
:root { color-scheme: light dark; }
body { font: 14px/1.45 system-ui, "Segoe UI", "Yu Gothic UI", sans-serif;
       margin: 0; padding: 0 1.5rem 4rem; }
header { position: sticky; top: 0; background: Canvas; padding: 1rem 0 .6rem;
         border-bottom: 1px solid #8884; z-index: 2; }
h1 { font-size: 1.05rem; margin: 0 0 .3rem; }
a { color: inherit; }
.muted { color: #8a8a8a; }
.nav { display: flex; gap: .8rem; align-items: baseline; flex-wrap: wrap; }
.seg { border: 1px solid #8884; border-radius: 6px; margin: 1.2rem 0;
       overflow: hidden; }
.seg > h2 { font-size: .92rem; margin: 0; padding: .5rem .8rem;
            background: #8881; font-weight: 600; }
.grid { display: flex; gap: 0; align-items: stretch; overflow-x: auto; }
.col { flex: 1 1 0; min-width: 15rem; border-right: 1px solid #8883;
       padding: .6rem .8rem; }
.col:last-child { border-right: none; }
.col h3 { font-size: .78rem; text-transform: uppercase; letter-spacing: .04em;
          margin: 0 0 .4rem; color: #8a8a8a; }
ul { list-style: none; margin: 0; padding: 0; }
li { padding: .12rem 0; }
.sid { color: #8a8a8a; font-size: .78rem; }
.abstain { color: #8a8a8a; font-style: italic; }
.pill { display: inline-block; font-size: .7rem; padding: 0 .35rem;
        border: 1px solid #8886; border-radius: 3px; margin-left: .3rem; }
.warn { border-color: #c56; color: #c56; }
table.readings { border-collapse: collapse; font-size: .8rem; width: 100%; }
table.readings th, table.readings td { border-bottom: 1px solid #8883;
        padding: .18rem .4rem; text-align: left; vertical-align: top; }
table.readings th { color: #8a8a8a; font-weight: 500; }
.chosen { font-weight: 600; }
details { margin: .4rem .8rem .8rem; }
summary { cursor: pointer; font-size: .8rem; color: #8a8a8a; }
pre { font-size: .72rem; overflow-x: auto; background: #8881; padding: .5rem;
      border-radius: 4px; }
/* Evidence: collapsed by default, and the media inside is built on first
   open rather than merely hidden -- a hidden element with a src is still a
   fetch the browser is entitled to start, and the whole point is that a page
   of six segments costs no video bytes until one is asked for. */
details.ev { margin: .5rem 0 0; }
details.ev > summary { cursor: pointer; font-size: .74rem; padding: .2rem .3rem;
                       border: 1px dashed #8886; border-radius: 4px;
                       color: #8a8a8a; user-select: none; }
details.ev > summary:hover { background: #8881; color: inherit; }
details.ev[open] > summary { margin-bottom: .4rem; }
.ev-body { max-width: 100%; }
.ev-body video { width: 100%; max-height: 60vh; background: #000;
                 border-radius: 4px; display: block; }
.shot { position: relative; line-height: 0; }
/* A signal column is ~15rem, which renders a 1280px thumbnail at about 240px
   and each portrait box at ~27px -- too small to judge, which defeats the
   point of showing it. The column widens only while its thumbnail is open, so
   the grid keeps its normal proportions the rest of the time. */
.col:has(details.ev[open] .shot) { min-width: 28rem; }
.shot img { width: 100%; border-radius: 4px; display: block; }
/* Percent-positioned over the served jpg, so the overlay tracks whatever size
   the browser lays the image out at with nothing to recompute on resize. */
.shot .box { position: absolute; border: 2px solid #f80; border-radius: 3px;
             box-shadow: 0 0 0 1px #0008; pointer-events: none; opacity: .55; }
.shot .box-label { position: absolute; left: 0; top: 100%; font-size: .62rem;
                   line-height: 1.3; background: #f80; color: #000;
                   padding: 0 .2rem; white-space: nowrap; border-radius: 0 0 3px 3px; }
.shot .box.lit { opacity: 1; border-color: #4cf; box-shadow: 0 0 0 2px #0009; }
.shot .box.lit .box-label { background: #4cf; }
/* The parsed line exactly as the description parser read it. Monospace and
   unwrapped-looking on purpose: judging it means comparing characters. */
.raw-line { font: .72rem/1.4 ui-monospace, "Cascadia Mono", Consolas, monospace;
            margin: .1rem 0 .3rem 1.55rem; padding: .15rem .35rem;
            background: #8881; border-radius: 3px; word-break: break-word; }
label.ew { display: flex; align-items: center; gap: .3rem; cursor: pointer;
           font-size: .68rem; color: #8a8a8a; margin: 0 0 .35rem 1.55rem; }
label.ew:hover { color: inherit; }
label.ew input { margin: 0; }
label.ew input:checked + span { color: #e55; font-weight: 600; }
.abstain-note { font-size: .72rem; color: #8a8a8a; margin: .4rem 0 0;
                font-style: italic; }

/* The HP/cost graph is a whole standalone document in an iframe -- see
   .raid_graph for why -- so the space it will occupy is reserved from the first
   paint and the "computing" note is laid over it. Sizing the frame on load
   instead would shove the segments below it down several hundred pixels a few
   seconds after the reviewer started reading them. */
.raid-graph { border: 1px solid #8884; border-radius: 6px; margin: 1.2rem 0;
              overflow: hidden; }
.raid-graph > h2 { font-size: .92rem; margin: 0; padding: .5rem .8rem;
                   background: #8881; font-weight: 600; }
.raid-graph .frame { position: relative; }
.raid-graph iframe { display: block; width: 100%; height: 39rem; border: 0; }
.raid-graph .waiting { position: absolute; inset: 0; margin: 0; display: flex;
                       align-items: center; justify-content: center;
                       background: Canvas; color: #8a8a8a; font-size: .85rem; }

/* Portraits are the primary recognition cue, so they get real size in the
   verdict form and a smaller badge in the dense signal columns. */
.who { display: flex; align-items: center; gap: .35rem; }
.who img { width: 30px; height: 30px; border-radius: 4px; object-fit: cover;
           background: #8882; flex: none; }
.en { color: #8a8a8a; font-size: .78rem; }
.truth { border-top: 2px solid #8884; padding: .7rem .8rem; background: #8880; }
.truth h3 { font-size: .78rem; text-transform: uppercase; letter-spacing: .04em;
            margin: 0 0 .5rem; color: #8a8a8a; }
.roster { display: flex; flex-wrap: wrap; gap: .4rem; margin-bottom: .5rem; }
.member { display: flex; align-items: center; gap: .4rem; border: 1px solid #8886;
          border-radius: 5px; padding: .25rem .45rem; }
.member img { width: 38px; height: 38px; border-radius: 4px; object-fit: cover;
              background: #8882; }
.member button { border: none; background: none; color: #c56; cursor: pointer;
                 font-size: 1rem; line-height: 1; padding: 0 .1rem; }
/* The star is one ordered field with nine states -- yellow 1-5 then blue 1-4 --
   because a blue badge already implies the yellow five are full. A dropdown in
   that order, per member, sitting on the student it describes rather than in a
   table off to the side. */
.star-row { display: flex; align-items: center; gap: .3rem; margin-top: .15rem; }
select.star { font: inherit; font-size: .74rem; padding: .1rem .2rem;
              border: 1px solid #8886; border-radius: 4px; background: Canvas;
              color: CanvasText; }
/* l1_roster read the same badge differently. Amber and never auto-applied: the
   two signals disagree systematically and which one is biased is still open, so
   this reports the dissent and lets the reviewer explicitly choose that value. */
button.star-alt { font: inherit; font-size: .68rem; color: #d95;
                  border: 1px solid #d956; border-radius: 3px;
                  padding: 0 .25rem; white-space: nowrap; cursor: pointer;
                  background: transparent; }
button.star-alt:hover, button.star-alt:focus-visible { background: #d956; }

/* A claimed student is a button: clicking toggles them into the verdict roster,
   which is the common case (the signals usually proposed the right people) and
   saves typing katakana. The mark is the at-a-glance answer to "is this one
   already accounted for" -- `+` means click to add, `✓` means already in. */
button.claim { display: flex; align-items: center; gap: .3rem; width: 100%;
    text-align: left; font: inherit; color: inherit; background: none;
    border: 1px solid transparent; border-radius: 5px; padding: .1rem .2rem;
    cursor: pointer; }
button.claim:hover { background: #8882; }
button.claim .mark { flex: none; width: .95rem; text-align: center;
    font-size: .8rem; color: #8a8a8a; }
button.claim .mark::after { content: "+"; }
button.claim.in-roster { border-color: #4a8; background: #4a82; }
button.claim.in-roster .mark { color: #4a8; font-weight: 700; }
button.claim.in-roster .mark::after { content: "\\2713"; }
/* Transient refusal message (roster already at MAX_ROSTER). visibility rather
   than display so the form does not jump when it appears. */
.cap { color: #c56; font-size: .78rem; min-height: 1.2em; visibility: hidden; }
.cap.show { visibility: visible; }
.picker { position: relative; display: inline-block; }
.picker input[type=search] { width: 15rem; padding: .3rem .4rem; font: inherit;
    border: 1px solid #8886; border-radius: 5px; background: Canvas;
    color: CanvasText; }
/* Fixed, not absolute: the enclosing .seg sets overflow:hidden for its rounded
   corners, which clipped an absolutely-positioned dropdown at the card edge.
   Fixed positioning escapes every clipping ancestor; place() supplies the
   coordinates and clamps them to the viewport. */
.results { position: fixed; z-index: 50; width: min(22rem, calc(100vw - 1.5rem));
    max-height: min(22rem, 55vh); overflow-y: auto; background: Canvas;
    border: 1px solid #8886; border-radius: 5px; display: none;
    box-shadow: 0 4px 14px #0004; }
.results.open { display: block; }
.results button { display: flex; align-items: center; gap: .5rem; width: 100%;
    border: none; background: none; color: inherit; font: inherit;
    text-align: left; padding: .25rem .45rem; cursor: pointer; }
.results button:hover, .results button.active { background: #8883; }
.results img { width: 28px; height: 28px; border-radius: 4px; background: #8882; }
.actions { display: flex; gap: .5rem; align-items: center; flex-wrap: wrap;
           margin-top: .55rem; }
.actions button { font: inherit; padding: .3rem .8rem; border-radius: 5px;
    border: 1px solid #8886; background: #8881; color: inherit; cursor: pointer; }
.actions button.primary { border-color: #4a8; background: #4a83; font-weight: 600; }
.actions input[type=text] { flex: 1 1 12rem; padding: .3rem .4rem; font: inherit;
    border: 1px solid #8886; border-radius: 5px; background: Canvas;
    color: CanvasText; }
.verdict { font-size: .78rem; padding: .1rem .45rem; border-radius: 3px;
           border: 1px solid #8886; }
.verdict.confirmed { border-color: #4a8; color: #4a8; }
.verdict.corrected { border-color: #d95; color: #d95; }
.verdict.unverifiable { border-color: #89f; color: #89f; }
/* Deliberately a different colour from .unverifiable: the two mean opposite
   things (unreadable footage vs. not a team at all) and must never be mistaken
   for each other at a glance. */
.verdict.not_a_team { border-color: #a7a; color: #a7a; }

/* A disabled video stays on the page, greyed and collapsed rather than hidden:
   an excluded video that vanishes is an undocumented decision, and re-enabling
   has to be reachable without knowing the id by heart. */
.dropped { border: 1px solid #c565; border-radius: 6px; background: #c561;
           padding: .6rem .8rem; margin: 1rem 0; }
.dropped h2 { font-size: .9rem; margin: 0 0 .3rem; }
.dropped-body { opacity: .45; }
li.dropped-row { opacity: .55; }
li.dropped-row form { display: inline; }
form.status-form { display: inline-flex; gap: .4rem; align-items: center;
                   flex-wrap: wrap; }
form.status-form select, form.status-form input[type=text] { font: inherit;
    padding: .25rem .35rem; border: 1px solid #8886; border-radius: 5px;
    background: Canvas; color: CanvasText; }
form.status-form button { font: inherit; padding: .25rem .7rem; border-radius: 5px;
    border: 1px solid #8886; background: #8881; color: inherit; cursor: pointer; }
form.status-form button.danger { border-color: #c56; color: #c56; }
form.status-form button.undo { border-color: #4a8; color: #4a8; }
.hint { color: #8a8a8a; font-size: .78rem; }

/* Slot ordering. The number in front of a claimed student is that signal's own
   slot position, shown so a reviewer can see the order they are about to
   inherit rather than discovering it in the store afterwards. */
.slot { flex: none; display: inline-block; min-width: 1.1rem; font-size: .72rem;
        color: #8a8a8a; font-variant-numeric: tabular-nums; text-align: right; }
/* thumbnail and description disagree about the order. Surfaced, never resolved:
   the two orders are printed side by side and nothing here picks between them.
   Red-bordered because it is a finding about the corpus, not a UI state. */
.order-clash { margin: .5rem .8rem; border: 1px solid #c565; border-radius: 5px;
               padding: .4rem .6rem; font-size: .8rem; background: #c561; }
.order-clash h4 { margin: 0 0 .3rem; font-size: .76rem; text-transform: uppercase;
                  letter-spacing: .04em; color: #c56; }
.order-clash .row { display: flex; align-items: center; gap: .3rem;
                    flex-wrap: wrap; margin: .15rem 0; }
.order-clash .row > .lbl { min-width: 6.5rem; color: #8a8a8a; font-size: .74rem; }
.order-clash img { width: 26px; height: 26px; border-radius: 4px;
                   object-fit: cover; background: #8882; }
"""

# One inline script for the whole page. It only edits the DOM of a form that is
# then POSTed normally -- there is no client-side state that survives a submit,
# so a lost or stale script cannot cause a wrong write.
PICKER_SCRIPT = """
const STUDENTS = %s;
const PORTRAIT = %s;
const MAX_ROSTER = %d;
// [code, label] for the nine star states, in progression order. Shipped from
// the server so the script and the server-rendered selects offer exactly the
// same list -- two hand-maintained copies would drift the first time the game
// adds a rank.
const STAR_OPTS = %s;
const PLACEHOLDER = 'add student \\u2014 JP, EN or id';
function portrait(sid) { return PORTRAIT.replace('{student_id}', sid); }
// s[3] is set only for students sharing a display name; it is what separates
// e.g. hoshino_battle_tank from hoshino_battle_dealer, which are otherwise
// identical in both locales.
function label(s) { return s[2] + (s[3] ? ' &middot; ' + s[3] : ''); }
function rosterSids(form) {
  return Array.from(form.querySelectorAll('.roster input[name=sid]'))
    .map(i => i.value);
}
function held(form, sid) {
  return form.querySelector('.roster input[name=sid][value="' + sid + '"]');
}
// Refusing silently reads as a broken button, so the cap always says so.
function flash(form, text) {
  const el = form.querySelector('.cap');
  if (!el) return;
  el.textContent = text;
  el.classList.add('show');
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.classList.remove('show'), 3000);
}
// Single source of truth for everything derived from the roster: which claims
// are marked, and whether the picker still accepts input. Called after every
// mutation so the two can never disagree.
function sync(form) {
  const sids = new Set(rosterSids(form));
  const roster = form.querySelector('.roster');
  if (roster) {
    const children = [...roster.children];
    const roleOf = el => {
      const sid = el.querySelector('input[name=sid]')?.value;
      return STUDENTS.find(s => s[0] === sid)?.[4];
    };
    children.sort((a,b) => ({striker:0,special:1}[roleOf(a)] ?? 2)
                         - ({striker:0,special:1}[roleOf(b)] ?? 2));
    children.forEach(el => roster.appendChild(el));
  }
  const seg = form.closest('.seg');
  if (seg) {
    seg.querySelectorAll('button.claim').forEach(b => {
      b.classList.toggle('in-roster', sids.has(b.dataset.sid));
    });
  }
  const input = form.querySelector('input[type=search]');
  if (input) {
    const full = sids.size >= MAX_ROSTER;
    input.disabled = full;
    input.placeholder = full ? 'team full (' + MAX_ROSTER + ')' : PLACEHOLDER;
  }
}
function removeMember(el) {
  const form = el.closest('form.truth-form');
  el.remove();
  if (form) sync(form);
}
// The signals' readings for this segment, parsed once per form. Same shape the
// server used to render the members it drew itself, so a student toggled in
// from a claim column gets the identical dropdown and prefill.
function starData(form) {
  if (!form._stars) {
    try { form._stars = JSON.parse(form.dataset.stars || '{}'); }
    catch (e) { form._stars = {}; }
  }
  return form._stars;
}
// Built with DOM calls rather than innerHTML: `raw` is text lifted straight out
// of a signal's evidence and it goes into a title attribute, so it is set as a
// property and never concatenated into markup.
function starRow(form, sid) {
  const d = starData(form)[sid] || {};
  const wrap = document.createElement('span');
  wrap.className = 'star-row';
  const sel = document.createElement('select');
  sel.className = 'star';
  sel.name = 'star';
  sel.dataset.sid = sid;
  sel.appendChild(new Option('\\u2014 star', ''));
  STAR_OPTS.forEach(o => {
    // Value carries the sid so a star is bound to its student by name and not
    // by field order; see _star_select on the server for why.
    const opt = new Option(o[1], sid + ':' + o[0]);
    if (d.p === o[0]) opt.selected = true;
    sel.appendChild(opt);
  });
  wrap.appendChild(sel);
  if (d.l1 !== null && d.l1 !== undefined) {
    const hit = STAR_OPTS.find(o => o[0] === d.l1);
    const alt = document.createElement('button');
    alt.type = 'button';
    alt.className = 'star-alt';
    alt.dataset.star = d.l1;
    alt.textContent = 'l1: ' + (hit ? hit[1] : '?');
    alt.title = 'l1_roster read this badge differently from thumbnail. '
      + 'Click to select this value.'
      + (d.raw ? ' (raw: ' + d.raw + ')' : '');
    alt.addEventListener('click', () => {
      sel.value = sid + ':' + d.l1;
      sel.dispatchEvent(new Event('change', { bubbles: true }));
    });
    wrap.appendChild(alt);
  }
  return wrap;
}
function addMember(form, sid) {
  if (held(form, sid)) return true;
  if (rosterSids(form).length >= MAX_ROSTER) {
    flash(form, 'a team is at most ' + MAX_ROSTER
      + ' students \\u2014 remove one before adding another');
    return false;
  }
  const s = STUDENTS.find(x => x[0] === sid);
  if (!s) return false;
  const roleLimit = {striker:4, special:2}[s[4]];
  if (roleLimit && rosterSids(form).filter(id => STUDENTS.find(x => x[0] === id)?.[4] === s[4]).length >= roleLimit) {
    flash(form, 'At most ' + roleLimit + ' ' + s[4] + ' units fit in this team');
    return false;
  }
  const box = form.querySelector('.roster');
  const el = document.createElement('span');
  el.className = 'member';
  el.innerHTML = '<img loading="lazy" src="' + portrait(sid) + '" alt="">'
    + '<span>' + s[1] + '<br><span class="en">' + label(s) + '</span></span>'
    + '<input type="hidden" name="sid" value="' + sid + '">'
    + '<button type="button" title="remove">x</button>';
  el.querySelector('span').appendChild(starRow(form, sid));
  const roleLabel = document.createElement('span');
  roleLabel.className = 'hint';
  roleLabel.textContent = ' · ' + (s[4] || 'role unknown');
  el.querySelector('span').appendChild(roleLabel);
  el.querySelector('button').onclick = () => removeMember(el);
  box.appendChild(el);
  sync(form);
  return true;
}
// Claims live in the .grid, outside the form but inside the same .seg card, so
// the segment element is what ties a clicked claim to the roster it edits.
function wireClaims(seg) {
  const form = seg.querySelector('form.truth-form');
  if (!form) return;              // video-scoped panel: nothing to toggle into
  seg.querySelectorAll('button.claim').forEach(b => {
    b.onclick = () => {
      const hit = held(form, b.dataset.sid);
      if (hit) removeMember(hit.closest('.member'));
      else addMember(form, b.dataset.sid);
    };
  });
}
function wire(form) {
  form.querySelectorAll('button.star-alt').forEach(button => {
    button.addEventListener('click', () => {
      const sel = button.closest('.star-row')?.querySelector('select.star');
      if (!sel) return;
      sel.value = sel.dataset.sid + ':' + button.dataset.star;
      sel.dispatchEvent(new Event('change', { bubbles: true }));
    });
  });
  form.querySelectorAll('.member > button').forEach(b => {
    b.onclick = () => removeMember(b.closest('.member'));
  });
  const input = form.querySelector('input[type=search]');
  const list = form.querySelector('.results');
  const render = () => {
    const q = input.value.trim().toLowerCase();
    list.innerHTML = '';
    if (!q) { list.classList.remove('open'); return; }
    STUDENTS.filter(s => s[0].includes(q) || s[1].toLowerCase().includes(q)
                      || s[2].toLowerCase().includes(q)
                      || (s[3] && s[3].toLowerCase().includes(q)))
      .slice(0, 40).forEach(s => {
        const b = document.createElement('button');
        b.type = 'button';
        b.innerHTML = '<img loading="lazy" src="' + portrait(s[0]) + '" alt="">'
          + '<span>' + s[1] + ' <span class="en">' + label(s)
          + ' &middot; ' + s[0] + '</span></span>';
        b.onclick = () => {
          if (!addMember(form, s[0])) return;
          input.value = ''; list.innerHTML = ''; list.classList.remove('open');
        };
        list.appendChild(b);
      });
    list.classList.add('open');
    place();
  };
  // Anchor the fixed-position dropdown under the input, then pull it back
  // inside the viewport if it would run off the right or bottom edge.
  const place = () => {
    const r = input.getBoundingClientRect();
    list.style.left = Math.max(8, Math.min(
      r.left, window.innerWidth - list.offsetWidth - 8)) + 'px';
    const below = window.innerHeight - r.bottom;
    if (below < list.offsetHeight + 12 && r.top > below) {
      list.style.top = Math.max(8, r.top - list.offsetHeight - 4) + 'px';
    } else {
      list.style.top = (r.bottom + 4) + 'px';
    }
  };
  window.addEventListener('resize', () => {
    if (list.classList.contains('open')) place();
  });
  window.addEventListener('scroll', () => {
    if (list.classList.contains('open')) place();
  }, true);
  input.addEventListener('input', render);
  input.addEventListener('keydown', e => {
    if (e.key === 'Enter') {
      e.preventDefault();
      const first = list.querySelector('button');
      if (first) first.click();
    } else if (e.key === 'Escape') {
      input.value = ''; list.innerHTML = ''; list.classList.remove('open');
    }
  });
  input.addEventListener('blur', () => setTimeout(() => {
    list.classList.remove('open');
  }, 200));
}
// Evidence is built on first open and never before. Setting src at render
// time -- even inside a closed <details> -- lets the browser start the fetch,
// which would put 260MB of speculative video behind a page the reviewer may
// only be scrolling past. `open` fires once per element because the node is
// kept afterwards.
function wireEvidence(root) {
  root.querySelectorAll('details.ev').forEach(d => {
    d.addEventListener('toggle', () => {
      if (!d.open) return;
      const body = d.querySelector('.ev-body');
      if (!body || body.dataset.loaded) return;
      body.dataset.loaded = '1';
      if (body.dataset.video) {
        const v = document.createElement('video');
        v.controls = true;
        v.preload = 'none';
        v.src = body.dataset.video;
        body.appendChild(v);
      } else if (body.dataset.img) {
        const img = document.createElement('img');
        img.alt = 'thumbnail';
        img.src = body.dataset.img;
        // Prepended: the boxes are already in the DOM and are positioned
        // against this container, so the image has to be the in-flow child
        // that gives it a height.
        body.insertBefore(img, body.firstChild);
      }
    });
  });
}
// Hovering a claim lights up the box it came from. The thumbnail shows the
// whole team at once -- which is what answers "is this even the right team" --
// and this is what answers "which of these is the student I am looking at".
function wireBoxes(seg) {
  const shot = seg.querySelector('.shot');
  if (!shot) return;
  seg.querySelectorAll('li[data-sid]').forEach(li => {
    const light = on => shot.querySelectorAll('.box').forEach(b => {
      if (b.dataset.sid === li.dataset.sid) b.classList.toggle('lit', on);
    });
    li.addEventListener('mouseenter', () => light(true));
    li.addEventListener('mouseleave', () => light(false));
  });
}
document.querySelectorAll('form.truth-form').forEach(wire);
document.querySelectorAll('.seg').forEach(wireClaims);
wireEvidence(document);
document.querySelectorAll('.seg').forEach(wireBoxes);
// The server already marks claims against the prefill; re-running sync here
// makes the client the single authority from the first paint onwards.
document.querySelectorAll('form.truth-form').forEach(sync);
"""


@dataclass(frozen=True, slots=True)
class ReviewData:
    """One DuckDB connection for the whole server, behind one lock.

    DuckDB takes an exclusive OS-level lock on the database file, so a second
    connection from the same process fails outright -- opening one per request
    means a verdict POST dies whenever the browser happens to be fetching a
    frame still at the same time. A single connection also has to be serialised,
    because a DuckDB connection is not safe for concurrent use.
    """

    store: Path
    join: StudentJoin
    connection: Any
    lock: threading.Lock


def _fetch(connection: Any, sql: str, params: list[Any] | None = None) -> list[dict]:
    cursor = connection.execute(sql, params or [])
    columns = [column[0] for column in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def _segment_claims(
    connection: Any, video_id: str, start: int, end: int,
) -> dict[str, list[dict[str, Any]]]:
    """This segment's current claims, grouped by signal.

    Segment-scoped by construction: the equality on ``start_frame`` excludes the
    video-scoped rows, which the schema CHECK guarantees carry a NULL there. A
    video-scoped thumbnail claim is a candidate pool for the whole video and its
    slot numbers are not this segment's slots.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in _fetch(
        connection,
        "SELECT signal, sid, rank, confidence, evidence_json FROM claim_current "
        "WHERE video_id = ? AND start_frame = ? AND end_frame = ? "
        "ORDER BY rank, sid", [video_id, start, end],
    ):
        grouped.setdefault(row["signal"], []).append(row)
    return grouped


def _slot_order_summary(connection: Any) -> dict[str, Any]:
    """Corpus-wide: who supplies slot order, and where the striker orders clash.

    Computed on read like every other number on the index page. The clash count
    is the one the owner asked to see as a number rather than have handled, so
    it is on the landing page and not buried in a per-segment badge.

    The per-pair breakdown exists because one number cannot carry the owner's
    ruling: ``thumbnail`` disagreeing with ``character_select`` means something
    is genuinely wrong, while ``description`` disagreeing with either is the
    expected background rate. Summed together those two would be indistinguishable.
    """
    grouped: dict[tuple[str, int, int], dict[str, list[dict[str, Any]]]] = {}
    for row in _fetch(connection,
                      "SELECT video_id, start_frame, end_frame, signal, sid, "
                      "evidence_json FROM claim_current "
                      "WHERE start_frame IS NOT NULL AND signal IN "
                      "('thumbnail', 'description', 'character_select')"):
        key = (row["video_id"], int(row["start_frame"]), int(row["end_frame"]))
        grouped.setdefault(key, {}).setdefault(row["signal"], []).append(row)

    by_signal: dict[str, int] = {name: 0 for name in SLOT_PRECEDENCE}
    unordered = 0
    clashes: list[tuple[str, int, int]] = []
    comparable = 0
    pairs: dict[tuple[str, str], dict[str, Any]] = {}
    for key, claims in grouped.items():
        order = resolve_slot_order(claims)
        if order is None:
            unordered += 1
        else:
            by_signal[order.signal] += 1

        clash = order_discrepancy(claims)
        striker: dict[str, dict[str, int]] = {}
        for name in SLOT_PRECEDENCE:
            placed = {sid: slot for sid, slot
                      in signal_positions(name, claims.get(name) or ()).items()
                      if slot <= STRIKER_SLOTS}
            if placed:
                striker[name] = placed
        # `comparable` counts the segments the clash rate is a rate *of*: those
        # where at least two signals put someone in a striker slot. Anything
        # else has nothing to compare and would only dilute the number.
        if len(striker) >= 2:
            comparable += 1
        if clash is not None:
            clashes.append(key)

        # Each pair is measured on its OWN shared students, independently of
        # the headline clash. Reusing the headline's intersection would let a
        # third signal that missed a student shrink the basis two other signals
        # were compared on, and the pair rates would then not reproduce when
        # measured directly -- which is the whole point of showing them.
        for first_index, first in enumerate(SLOT_PRECEDENCE):
            for second in SLOT_PRECEDENCE[first_index + 1:]:
                if first not in striker or second not in striker:
                    continue
                shared = set(striker[first]) & set(striker[second])
                if len(shared) < 2:
                    continue
                bucket = pairs.setdefault((first, second),
                                          {"comparable": 0, "clashes": 0})
                bucket["comparable"] += 1
                orders = tuple(
                    tuple(sid for sid in SlotOrder(name, striker[name]).sequence()
                          if sid in shared)
                    for name in (first, second))
                if orders[0] != orders[1]:
                    bucket["clashes"] += 1
    segments = int(connection.execute("SELECT count(*) FROM segment").fetchone()[0])
    return {
        "by_signal": by_signal,
        # Segments with no slot-carrying claim at all, including those with no
        # claim rows whatsoever -- `grouped` only holds segments some signal
        # spoke about.
        "unordered": unordered + segments - len(grouped),
        "comparable": comparable,
        "clashes": sorted(clashes),
        "pairs": pairs,
    }


def _video_ids(connection: Any) -> list[str]:
    return [row["video_id"] for row in _fetch(
        connection, "SELECT video_id FROM video ORDER BY video_id")]


def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def _portrait_img(sid: str, css: str = "") -> str:
    return (f'<img loading="lazy" class="{css}" alt="" '
            f'src="{_e(student_portrait_url(sid))}">')


def _who(join: StudentJoin, sid: str, *, pills: str = "") -> str:
    """Portrait + JP name + EN name, the standard way a student is shown."""
    english = join.name_en(sid)
    return (
        f'<span class="who">{_portrait_img(sid)}<span>{_e(join.name(sid))}'
        + (f' <span class="en">{_e(english)}</span>' if english else "")
        + f' <span class="sid">{_e(sid)}</span>{pills}</span></span>')


def _overclaim_pill(members: list[dict[str, Any]]) -> str:
    """Warn when a signal asserted more *slots* than a team can hold.

    Counted on distinct ``rank``, never on member count. Several signals emit
    two members at one rank on purpose, because a display name can resolve to
    two real units (ホシノ（臨戦）is 10098 and 10099); that is the recogniser
    being honest about an ambiguity, not over-claiming. Ranks are what the
    signal asserts about team *shape*, and more than six of those is wrong
    whatever the member count says.
    """
    ranks = {member["rank"] for member in members if member["rank"] is not None}
    if len(ranks) <= MAX_ROSTER_SIZE:
        return ""
    return (f'<span class="pill warn">claims {len(ranks)} slots</span>')


@dataclass(frozen=True, slots=True)
class SegmentEvidence:
    """What each signal actually saw for one segment, ready to render.

    Assembled once per segment and handed to every column, because the three
    signals need three unrelated things and threading them as separate
    parameters would put ``thumbnail``'s boxes in ``cards``' signature.
    """

    video_id: str
    start_frame: int
    end_frame: int
    has_video: bool
    # Absolute ms of the formation screen that produced the character_select
    # claim. `episode_ms` is a [start, end] pair and this is its start; the
    # episode always ENDS before the segment does (measured: median 2.8s before
    # the segment's own start, because the formation screen precedes the run),
    # so it is never derivable from the segment window.
    select_ms: int | None
    thumbnail: ThumbnailLayout | None
    # `row_index` in a thumbnail claim's evidence is the analysis file's
    # `team_index`; there is no `team_index` in the claim itself. Held here so
    # the mapping is stated in one place.
    thumbnail_team: int | None
    marks: frozenset[tuple[str, str]]
    form_id: str

    def seek_url(self) -> str:
        return (f"/media?video={urllib.parse.quote(self.video_id)}&kind=video"
                f"#t={max(0, (self.select_ms or 0)) / 1000:.1f}")

    def thumb_url(self) -> str:
        return f"/media?video={urllib.parse.quote(self.video_id)}&kind=thumb"


def _evidence_wrong_box(evidence: SegmentEvidence, signal: str, sid: str) -> str:
    """The "the evidence was wrong, not the signal" tick for one student.

    Offered only for the uploader-authored signals. The control lives in the
    claim column, outside the verdict form, and is bound to it by the HTML
    ``form=`` attribute rather than by script: the marks then submit with the
    verdict for free, and a reviewer who ticks a box and never saves has
    recorded nothing, which is the intended meaning of "one mark per
    correction".

    The paired hidden input is what makes un-ticking work. Without it an
    unchecked box submits nothing at all and a standing mark could never be
    retracted -- the write path needs to know the box was *offered* and left
    empty, as distinct from never shown.
    """
    if signal not in EVIDENCE_AUTHORED_SIGNALS:
        # Game footage. It can be misread but it cannot be wrong, so there is
        # no distinction here for a tick to record.
        return ""
    value = f"{signal}:{sid}"
    checked = " checked" if (signal, sid) in evidence.marks else ""
    return (
        f'<label class="ew" title="the evidence itself is wrong here — the '
        f'uploader described or pictured a team they did not run. Excluded '
        f'from the training set rather than counted as a misread.">'
        f'<input type="checkbox" form="{_e(evidence.form_id)}" '
        f'name="evidence_wrong" value="{_e(value)}"{checked}>'
        f'<span>evidence wrong</span></label>'
        f'<input type="hidden" form="{_e(evidence.form_id)}" '
        f'name="evidence_offered" value="{_e(value)}">')


def _select_ms(scan: dict[str, Any] | None) -> int | None:
    """Where the formation screen is, in absolute video ms.

    ``episode_ms`` is a ``[start, end]`` pair, not a timestamp -- the start is
    what a seek wants. Present on exactly the scans that claimed: measured
    across the corpus, all 178 ``claimed`` character_select scans carry one and
    all 181 ``abstained`` ones carry ``null``, so a missing value always means
    "nothing was found to look at" rather than "the evidence was lost".
    """
    if scan is None or not scan.get("evidence_json"):
        return None
    try:
        window = json.loads(scan["evidence_json"]).get("episode_ms")
    except (TypeError, ValueError):
        return None
    if not isinstance(window, list) or not window:
        return None
    try:
        return max(0, int(window[0]))
    except (TypeError, ValueError):
        return None


def _thumbnail_team(members: list[dict[str, Any]]) -> int | None:
    """Which thumbnail team this segment's claim came from.

    A thumbnail claim's evidence has no ``team_index``; ``row_index`` is that
    number, and it is what joins back to ``thumbnail_team_slots.team_index`` in
    the analysis file. Taken from the members rather than the scan because the
    scan does not carry it at all.
    """
    for member in members:
        if not member.get("evidence_json"):
            continue
        try:
            row = json.loads(member["evidence_json"]).get("row_index")
        except (TypeError, ValueError):
            continue
        if row is not None:
            return int(row)
    return None


def _render_select_evidence(evidence: SegmentEvidence) -> str:
    """The formation screen itself, opened on click and never before.

    ``preload="none"`` plus a ``<video>`` built only when the reviewer opens the
    row is the whole reason this is affordable: six segments of a 260MB source
    would otherwise be 1.5GB of speculative transfer per page. The element is
    created from ``data-src`` on first open rather than merely hidden, because a
    hidden element with a src is still a fetch the browser may start.
    """
    if evidence.select_ms is None:
        return ('<p class="abstain-note">no formation screen was located, so '
                "there is nothing to look at</p>")
    if not evidence.has_video:
        return ('<p class="abstain-note">source video not on disk</p>')
    return (
        '<details class="ev"><summary>watch the formation screen '
        f'<span class="hint">{_ms(evidence.select_ms)}</span></summary>'
        f'<div class="ev-body" data-video="{_e(evidence.seek_url())}"></div>'
        "</details>")


def _render_thumbnail_evidence(
    evidence: SegmentEvidence, sids: list[str], join: StudentJoin,
) -> str:
    """The thumbnail with this segment's team boxed, drawn client-side.

    Boxes are positioned in percentages over the served jpg, so the overlay
    tracks whatever size the browser lays the image out at with no measurement
    and nothing to recompute on resize. Drawing beats serving a cropped or
    annotated image: no image library on the server and no per-request work.

    All of the segment's boxes are drawn at once and each carries its student,
    so hovering a claim lights up the box it came from. Six separate crops would
    answer "where is this one student" and lose "is this even the right team".
    """
    layout = evidence.thumbnail
    if layout is None or evidence.thumbnail_team is None:
        return ""
    boxes = [box for box in layout.boxes
             if box.team_index == evidence.thumbnail_team]
    if not boxes or not layout.image_width or not layout.image_height:
        return ""
    drawn = []
    for box in boxes:
        left, top, width, height = box.as_percent(
            layout.image_width, layout.image_height)
        name = join.name(box.sid) if box.sid else (box.character_id or "?")
        drawn.append(
            f'<span class="box" data-sid="{_e(box.sid or "")}" '
            f'style="left:{left:.3f}%;top:{top:.3f}%;'
            f'width:{width:.3f}%;height:{height:.3f}%">'
            f'<span class="box-label">{_e(name)}</span></span>')
    return (
        '<details class="ev"><summary>see the thumbnail '
        f'<span class="hint">team {evidence.thumbnail_team + 1} · '
        f'{len(boxes)} boxes</span></summary>'
        f'<div class="ev-body shot" data-img="{_e(evidence.thumb_url())}">'
        f'{"".join(drawn)}</div></details>')


def _render_claim_column(
    data: ReviewData,
    signal: str,
    scan: dict[str, Any] | None,
    members: list[dict[str, Any]],
    *,
    in_roster: frozenset[str] = frozenset(),
    segment_scoped: bool = False,
    view: SegmentEvidence | None = None,
) -> str:
    if scan is None:
        body = '<p class="abstain">not scanned</p>'
    elif scan["status"] != "claimed":
        body = '<p class="abstain">abstained</p>'
    elif not members:
        body = '<p class="abstain">claimed nobody</p>'
    else:
        # The slot numbers this signal would contribute to a verdict, shown so
        # the order is visible before it is inherited rather than after. Only
        # for the signals in the precedence chain, and only segment-scoped: the
        # video panel's thumbnail slots belong to a thumbnail team, not to any
        # one segment, and numbering them there would invite reading a candidate
        # pool as a roster.
        positions = signal_positions(signal, members) if segment_scoped else {}
        rows = []
        for member in members:
            evidence = json.loads(member["evidence_json"])
            pills = []
            if evidence.get("share") is not None:
                pills.append(f"{100 * evidence['share']:.0f}% of cards")
            if evidence.get("slot_frame_share") is not None \
                    and evidence["slot_frame_share"] < 0.5:
                pills.append(f"slot on {100 * evidence['slot_frame_share']:.0f}% of frames")
            if evidence.get("won_on_roster_membership"):
                pills.append("won on roster membership")
            if evidence.get("join_sources") and \
                    set(evidence["join_sources"]) - {"costume"}:
                pills.append("+".join(sorted(evidence["join_sources"])))
            if evidence.get("star_state"):
                pills.append(str(evidence["star_state"]))
            pill_html = "".join(
                f'<span class="pill">{_e(text)}</span>' for text in pills)
            who = _who(data.join, member["sid"], pills=pill_html)
            # The description parser's evidence is already text, so it goes
            # inline rather than behind a click: the whole judgement is "does
            # this line say this student", and hiding it would cost a click to
            # reveal one short string.
            line = ""
            if signal == "description" and evidence.get("raw_line"):
                line = (f'<div class="raw-line">'
                        f'{_e(evidence["raw_line"])}</div>')
            if segment_scoped:
                # Rendered marked server-side so the state is right before any
                # script runs; sync() takes over from the first paint.
                state = " in-roster" if member["sid"] in in_roster else ""
                slot = positions.get(member["sid"])
                slot_html = (
                    f'<span class="slot">{_e(slot)}</span>' if slot is not None
                    else ('<span class="slot"></span>' if positions else ""))
                tick = ("" if view is None
                        else _evidence_wrong_box(view, signal, member["sid"]))
                rows.append(
                    f'<li data-sid="{_e(member["sid"])}">'
                    f'<button type="button" class="claim{state}" '
                    f'data-sid="{_e(member["sid"])}" '
                    f'title="toggle into the verdict roster">'
                    f'<span class="mark"></span>{slot_html}{who}</button>'
                    f'{line}{tick}</li>')
            else:
                rows.append(f'<li data-sid="{_e(member["sid"])}">{who}{line}</li>')
        body = f"<ul>{''.join(rows)}</ul>"
    # Only a segment-scoped claim asserts a team shape; the video-scoped panel
    # is a candidate pool and has no six-slot expectation to violate.
    warning = _overclaim_pill(members) if segment_scoped else ""
    # Evidence hangs off the column, not off each student: one formation screen
    # and one thumbnail back every claim in the column, so per-student controls
    # would open the same media six times.
    control = ""
    if view is not None and members:
        if signal == "character_select":
            control = _render_select_evidence(view)
        elif signal == "thumbnail":
            control = _render_thumbnail_evidence(
                view, [member["sid"] for member in members], data.join)
    return (f'<div class="col"><h3>{_e(signal)}{warning}</h3>'
            f'{body}{control}</div>')


def _render_readings(join: StudentJoin, scan: dict[str, Any] | None,
                     members: list[dict[str, Any]]) -> str:
    """The per-slot OCR histogram behind the character_select claim.

    Shown in full rather than summarised: the winning cluster only means
    something next to the losers it beat. Readings stay exactly as OCR produced
    them -- only the *matched student* column gains an EN name, because that
    column is the resolution, not the evidence.
    """
    if scan is None or scan["status"] != "claimed":
        return ""
    evidence = json.loads(scan["evidence_json"])
    rows: list[str] = []
    for member in members:
        member_evidence = json.loads(member["evidence_json"])
        slot = member_evidence.get("slot_index")
        alternatives = member_evidence.get("alternatives") or []
        alt_html = "<br>".join(
            f'{_e(alt["reading"])} <span class="sid">×{alt["frames"]}'
            f'{" ✓roster" if alt.get("in_roster") else ""}</span>'
            for alt in alternatives) or '<span class="muted">—</span>'
        rows.append(
            f"<tr><td>{_e(slot)}</td>"
            f'<td class="chosen">{_e(member_evidence.get("reading"))}</td>'
            f'<td>{_e(member_evidence.get("frames"))}/'
            f'{_e(member_evidence.get("frames_total"))}</td>'
            f'<td>{_e(member_evidence.get("matched_name"))} '
            f'<span class="en">{_e(join.name_en(member["sid"]))}</span> '
            f'<span class="sid">len {_e(member_evidence.get("reading_length"))}'
            f' → {_e(member_evidence.get("matched_length"))}</span></td>'
            f"<td>{alt_html}</td></tr>")
    for unresolved in evidence.get("slots_unresolved") or []:
        alt_html = "<br>".join(
            f'{_e(alt["reading"])} <span class="sid">×{alt["frames"]}</span>'
            for alt in unresolved.get("alternatives") or []) or "—"
        rows.append(
            f'<tr><td>{_e(unresolved.get("slot_index"))}</td>'
            f'<td class="chosen">{_e(unresolved.get("reading"))}</td>'
            f'<td>{_e(unresolved.get("frames"))}/'
            f'{_e(unresolved.get("frames_total"))}</td>'
            f'<td class="warn">no roster match</td><td>{alt_html}</td></tr>')
    if not rows:
        return ""
    return (
        "<details open><summary>character_select raw readings "
        f"(episode frames {_e(evidence.get('episode_frame_count'))})</summary>"
        '<table class="readings"><tr><th>slot</th><th>chosen reading</th>'
        "<th>frames</th><th>matched student</th><th>runners-up</th></tr>"
        f"{''.join(rows)}</table></details>")


def _prefill_for(
    claims: dict[str, list[dict[str, Any]]],
    verdict: TruthRecord | None,
) -> tuple[list[str], str]:
    """The roster the form starts from, and the one-line reason it was chosen.

    Split out of the form because the signal columns need it too: a claimed
    student is drawn already-ticked when the prefill contains them, which has to
    be true on the server's first paint and not only once the script has run.
    """
    # A rosterless verdict stores no members, so honouring it here would blank
    # the form and hide the claims -- exactly the wrong thing when a reviewer is
    # revisiting one to change their mind. Fall back to the signal prefill.
    if verdict is not None and verdict.status not in ROSTERLESS_STATUSES:
        return [member.sid for member in verdict.members], \
            f"current verdict ({verdict.status})"
    by_signal = {name: [row["sid"] for row in rows] for name, rows in claims.items()}
    return prefill_members(by_signal)


@dataclass(frozen=True, slots=True)
class StarProposal:
    """What the signals say about one student's star, before the reviewer rules.

    ``prefill`` is what the dropdown opens on. A stored verdict wins; otherwise
    ``thumbnail`` wins when it read a value, with ``l1_roster`` as the fallback
    when it is the only signal to read one. That preserves visible disagreements
    for review without making an L1-only reading needlessly manual.
    """

    sid: str
    prefill: int | None
    thumbnail: int | None
    l1_roster: int | None
    l1_raw: str = ""
    # True when `prefill` is a star the reviewer already saved rather than a
    # signal's proposal, so the heading can name the right source instead of
    # claiming `thumbnail` for a value that came from the store.
    from_verdict: bool = False

    @property
    def shows_l1(self) -> bool:
        """Whether ``l1_roster``'s reading is worth printing next to the box.

        Compared against ``thumbnail``, not against ``prefill``: this is a fact
        about two signals disagreeing, and it stays true no matter what the
        reviewer subsequently picks. Anchoring it to the form's current value
        would make it flicker in meaning between page loads.
        """
        return self.l1_roster is not None and self.l1_roster != self.thumbnail


def _star_proposals(
    claims: dict[str, list[dict[str, Any]]],
    verdict: TruthRecord | None,
) -> dict[str, StarProposal]:
    """Per-student star readings for one segment, keyed by sid.

    Covers every student either signal named plus every student already in a
    verdict, so a member the reviewer added by hand last time keeps whatever
    star was saved for them even though no signal proposes one.
    """
    thumbnail: dict[str, int | None] = {}
    for row in claims.get("thumbnail", []):
        thumbnail[row["sid"]] = from_thumbnail(json.loads(row["evidence_json"]))
    l1: dict[str, int | None] = {}
    l1_raw: dict[str, str] = {}
    for row in claims.get("l1_roster", []):
        evidence = json.loads(row["evidence_json"])
        l1[row["sid"]] = from_l1_roster(evidence)
        l1_raw[row["sid"]] = raw_l1_reading(evidence)

    # A rosterless verdict stores no members, exactly as in `_prefill_for`, so
    # there is nothing of it to honour and the signals stand.
    stored: dict[str, int | None] = {}
    if verdict is not None and verdict.status not in ROSTERLESS_STATUSES:
        stored = {member.sid: member.star for member in verdict.members}

    proposals: dict[str, StarProposal] = {}
    for sid in set(thumbnail) | set(l1) | set(stored):
        # A stored NULL is "this verdict predates stars", not "the reviewer
        # chose blank": the 196 existing verdicts all look like that, and
        # blanking their dropdowns would make re-reviewing one mean retyping six
        # stars by hand. Fall through to the thumbnail in that case.
        saved = stored.get(sid)
        thumbnail_star = thumbnail.get(sid)
        proposals[sid] = StarProposal(
            sid=sid,
            prefill=(saved if saved is not None else
                     thumbnail_star if thumbnail_star is not None else l1.get(sid)),
            thumbnail=thumbnail_star,
            l1_roster=l1.get(sid),
            l1_raw=l1_raw.get(sid, ""),
            from_verdict=saved is not None,
        )
    return proposals


def _star_select(sid: str, proposal: StarProposal | None) -> str:
    """The nine-state dropdown for one roster member, plus l1's dissent.

    Each option carries ``sid:code`` rather than a bare code, so a submitted
    star is bound to its student by value and not by matching two parallel
    field lists positionally -- the same reason ``evidence_wrong`` posts
    ``signal:sid``. Position alignment would survive normal use and break
    exactly once, on a stale tab or a hand-rolled POST, and silently attach one
    student's star to another.
    """
    options = ['<option value="">— star</option>']
    current = proposal.prefill if proposal is not None else None
    for state in STAR_STATES:
        chosen = " selected" if state.code == current else ""
        options.append(
            f'<option value="{_e(sid)}:{state.code}"{chosen}>'
            f'{_e(state.label)}</option>')
    note = ""
    if proposal is not None and proposal.shows_l1:
        state = decode_star(proposal.l1_roster)
        title = ("l1_roster read this badge differently from thumbnail. "
                 "Click to select this value."
                 + (f" (raw: {proposal.l1_raw})" if proposal.l1_raw else ""))
        note = (f'<button type="button" class="star-alt" '
                f'data-star="{proposal.l1_roster}" title="{_e(title)}">l1: '
                f'{_e(state.label if state else "?")}</button>')
    return (f'<select class="star" name="star" data-sid="{_e(sid)}">'
            f'{"".join(options)}</select>{note}')


def _render_order_clash(join: StudentJoin,
                        clash: OrderDiscrepancy | None) -> str:
    """Print every signal's striker order and stop there.

    No arbitration, by instruction: precedence wins the *write*, but the
    disagreement is a finding about the corpus and hiding it behind a resolved
    order would delete the only place it is visible. Only striker slots, and
    only the students every reporting signal named -- see
    :class:`~.slots.OrderDiscrepancy` for why both restrictions are there.

    Which signals dissent is named in the heading rather than left to the
    reviewer to spot, because under the owner's ruling a dissenting
    ``description`` is routine and a dissenting ``character_select`` is not.
    """
    if clash is None:
        return ""

    def strip(sids: tuple[str, ...]) -> str:
        return "".join(
            f'<span class="who" title="{_e(join.name(sid))}">'
            f'<span class="slot">{index}</span>{_portrait_img(sid)}</span>'
            for index, sid in enumerate(sids, start=1))

    winner = clash.orders[0].signal
    dissent = clash.disagree_with_winner()
    rows = "".join(
        f'<div class="row"><span class="lbl">{_e(entry.signal)}</span>'
        f'{strip(entry.order)}</div>'
        for entry in clash.orders)
    return (
        '<div class="order-clash"><h4>striker order: '
        f'{_e(", ".join(dissent))} disagree'
        f'{"" if len(dissent) > 1 else "s"} with {_e(winner)}</h4>'
        f'{rows}'
        '<p class="hint">Striker slots only; special slots are not compared. '
        f'Shown, not resolved. A saved verdict takes {_e(winner)}&#39;s '
        'order.</p></div>')


def _render_truth_form(
    data: ReviewData,
    video_id: str,
    segment: dict[str, Any],
    prefill: list[str],
    basis: str,
    verdict: TruthRecord | None,
    order: SlotOrder | None = None,
    stars: dict[str, StarProposal] | None = None,
) -> str:
    """The verdict form: prefilled roster, one-click accept, searchable picker.

    The prefill is the current best guess, so accepting it is a single click and
    ``confirmed`` versus ``corrected`` is derived from whether the roster
    actually changed rather than asked as a second question.
    """
    start, end = segment["start_frame"], segment["end_frame"]
    # The evidence-wrong ticks live in the claim columns, outside this form.
    # HTML's `form=` attribute binds them by id, which is why the id has to be
    # stable and unique per segment rather than generated.
    form_id = f"tf-{start}-{end}"
    stars = stars or {}
    positioned = _role_assignments(data.join, prefill, order, reject_overflow=False)
    positions = {item.sid: item.slot_index for item in positioned}
    prefill = [item.sid for item in positioned]

    members = "".join(
        f'<span class="member">{_portrait_img(sid)}'
        f'<span>{_e(data.join.name(sid))}<br>'
        f'<span class="en">{_e(data.join.name_en(sid))}</span>'
        f'<span class="hint"> · {_e(data.join.role(sid) or "role unknown")} '
        f'{_e(positions.get(sid))}</span>'
        f'<span class="star-row">{_star_select(sid, stars.get(sid))}</span>'
        f'</span>'
        f'<input type="hidden" name="sid" value="{_e(sid)}">'
        f'<button type="button" title="remove">x</button></span>'
        for sid in prefill)

    state = ""
    if verdict is not None:
        state = (f'<span class="verdict {_e(verdict.status)}">'
                 f'{_e(verdict.status)}</span> ')
        if verdict.note:
            state += f'<span class="hint">{_e(verdict.note)}</span> '

    # Says up front which signal a save will take slot positions from, so the
    # reviewer is not left to infer it from the store afterwards.
    if order is None:
        slot_note = ('<span class="hint"> · no signal has a slot order; '
                     'positions assigned within striker/special groups</span>')
    else:
        slot_note = (f'<span class="hint"> · slot order from '
                     f'{_e(order.signal)}</span>')

    # Named in the heading for the same reason the slot source is: the star
    # boxes are prefilled from one signal and the reviewer should not have to
    # infer which one from the values.
    clashes = sum(1 for sid in prefill
                  if sid in stars and stars[sid].shows_l1)
    held = [stars[sid] for sid in prefill
            if sid in stars and stars[sid].prefill is not None]
    if not held:
        # No signal read a badge for anybody here. Saying "from thumbnail"
        # would name a source that supplied nothing.
        star_note = '<span class="hint"> · no signal read a star</span>'
    elif any(proposal.from_verdict for proposal in held):
        star_note = ('<span class="hint"> · stars from the saved verdict, '
                     'else thumbnail</span>')
    else:
        star_note = '<span class="hint"> · stars from thumbnail</span>'
    if clashes:
        star_note += (f'<span class="pill warn">l1_roster differs on '
                      f'{clashes}</span>')
    star_data = {
        sid: {
            "p": proposal.prefill,
            "l1": proposal.l1_roster if proposal.shows_l1 else None,
            "raw": proposal.l1_raw if proposal.shows_l1 else "",
        }
        for sid, proposal in stars.items()
    }

    return (
        '<div class="truth"><h3>verdict '
        f'{state}<span class="hint">prefilled from {_e(basis)}</span>'
        f'{slot_note}{star_note}</h3>'
        f'<form class="truth-form" id="{_e(form_id)}" method="post" action="/truth"'
        # Every signal reading for this segment, so a student toggled in from a
        # claim column or the picker arrives with the same prefilled star they
        # would have had on a page load. Data rather than pre-rendered markup:
        # the select is built from one client-side template, so the server and
        # the script cannot drift into offering different option lists.
        f' data-stars="{_e(json.dumps(star_data, ensure_ascii=False))}">'
        f'<input type="hidden" name="video_id" value="{_e(video_id)}">'
        f'<input type="hidden" name="start_frame" value="{_e(start)}">'
        f'<input type="hidden" name="end_frame" value="{_e(end)}">'
        + "".join(f'<input type="hidden" name="prefill" value="{_e(sid)}">'
                  for sid in prefill)
        # The star half of the prefill, hidden the same way and for the same
        # reason: `resolve_status` must compare against what the form actually
        # offered, read from the POST rather than recomputed, so a reviewer who
        # saves a stale tab is judged against the page they were looking at.
        + "".join(
            f'<input type="hidden" name="prefill_star" '
            f'value="{_e(sid)}:{_e(stars[sid].prefill)}">'
            for sid in prefill
            if sid in stars and stars[sid].prefill is not None)
        + f'<div class="roster">{members}</div>'
        '<div class="cap"></div>'
        '<div class="picker">'
        '<input type="search" autocomplete="off" '
        'placeholder="add student — JP, EN or id">'
        '<div class="results"></div></div>'
        '<div class="actions">'
        '<button type="submit" name="action" value="save" class="primary">'
        'save roster</button>'
        '<button type="submit" name="action" value="unverifiable" '
        'title="the roster cannot be read from this footage">'
        'unverifiable</button>'
        # Distinct button, distinct wording: "not a team" is a claim about
        # segmentation having split out a title card or explanation, not about
        # the footage being unreadable. One button for both would make the two
        # counts uninterpretable.
        '<button type="submit" name="action" value="not_a_team" '
        'title="segmentation split out a transition; there is no team here">'
        'not a team</button>'
        '<input type="text" name="note" placeholder="note (optional)" '
        f'value="{_e(verdict.note if verdict is not None else "")}">'
        '</div></form></div>')


def _role_assignments(join: StudentJoin, sids: list[str], order: SlotOrder | None,
                      *, reject_overflow: bool = True):
    assignments = assign_slots(sids, order)
    resolved = assign_role_slots(assignments, {sid: join.role(sid) for sid in sids})
    if resolved.issues:
        if reject_overflow and any("overflow" in issue for issue in resolved.issues):
            raise ValueError("A roster can contain at most four strikers and two specials")
        # Unknown catalog roles can be reviewed; publication explicitly excludes
        # them until resolved. Never discard the saved roster on a catalog gap.
        return assignments
    return resolved.assignments


def _render_sequence_form(video_id: str, segment: dict[str, Any], override: Any) -> str:
    sequence_id = override.sequence_id if override else f'attempt:{segment["attempt_seen"]}'
    kind = override.sequence_kind if override else "main"
    options = "".join(f'<option value="{value}"{" selected" if value == kind else ""}>{label}</option>'
                      for value, label in (("main", "Main attempt"), ("showcase", "Showcase"), ("other", "Other sequence")))
    return ('<details><summary>Attempt sequence</summary>'
            '<p class="hint">Teams with the same sequence name belong together. '
            'Give an inserted showcase a different name; later teams can resume the original name.</p>'
            '<form class="status-form" method="post" action="/sequence">'
            f'<input type="hidden" name="video_id" value="{_e(video_id)}">'
            f'<input type="hidden" name="start_frame" value="{_e(segment["start_frame"])}">'
            f'<input type="hidden" name="end_frame" value="{_e(segment["end_frame"])}">'
            f'<label>Sequence <input name="sequence_id" required maxlength="120" value="{_e(sequence_id)}"></label>'
            f'<label>Kind <select name="sequence_kind">{options}</select></label>'
            f'<label>Note <input name="note" value="{_e(override.note if override else "")}"></label>'
            '<button type="submit">Save sequence</button></form></details>')


def _submit_sequence(data: ReviewData, form: dict[str, list[str]]) -> tuple[str, int, int]:
    from .sequences import set_sequence_override
    video_id = (form.get("video_id") or [""])[0]
    start, end = int((form.get("start_frame") or [""])[0]), int((form.get("end_frame") or [""])[0])
    sequence_id = (form.get("sequence_id") or [""])[0].strip()
    if len(sequence_id) > 120:
        raise ValueError("Sequence name must be at most 120 characters")
    with data.lock:
        set_sequence_override(data.connection, video_id=video_id, start_frame=start, end_frame=end,
                              sequence_id=sequence_id, sequence_kind=(form.get("sequence_kind") or ["main"])[0],
                              note=(form.get("note") or [""])[0])
    return video_id, start, end


def _enable_form(video_id: str, *, back: str, label: str = "re-enable") -> str:
    """One-click undo. A mis-drop must be as cheap to reverse as it was to make."""
    return (
        '<form class="status-form" method="post" action="/video-status">'
        f'<input type="hidden" name="video_id" value="{_e(video_id)}">'
        '<input type="hidden" name="status" value="enabled">'
        f'<input type="hidden" name="back" value="{_e(back)}">'
        f'<button type="submit" class="undo">{_e(label)}</button></form>')


def _disable_form(video_id: str, *, back: str) -> str:
    """Reason picker plus note. The reason is required; the note is not."""
    options = "".join(
        f'<option value="{_e(reason)}">{_e(reason)} — {_e(description)}</option>'
        for reason, description in DISABLE_REASONS.items())
    return (
        '<form class="status-form" method="post" action="/video-status">'
        f'<input type="hidden" name="video_id" value="{_e(video_id)}">'
        '<input type="hidden" name="status" value="disabled">'
        f'<input type="hidden" name="back" value="{_e(back)}">'
        f'<select name="reason">{options}</select>'
        '<input type="text" name="note" placeholder="note (required for other)">'
        '<button type="submit" class="danger">drop this video</button></form>')


RAID_GRAPH_SCRIPT = """
document.querySelectorAll('.raid-graph iframe').forEach(function (frame) {
  frame.addEventListener('load', function () {
    var waiting = frame.parentNode.querySelector('.waiting');
    if (waiting) waiting.remove();
    try {
      // Same-origin, so the rendered height is readable. The clamp keeps a
      // one-line "no graph for this video" page from leaving 39rem of blank
      // space behind it, and keeps a runaway document from eating the page.
      var height = frame.contentDocument.documentElement.scrollHeight;
      frame.style.height = Math.max(80, Math.min(1200, height)) + 'px';
    } catch (error) {
      // Height stays at the CSS default, which is a working graph either way.
    }
  });
});
"""


def _raid_graph_section(video_id: str) -> str:
    """The HP/cost graph slot: reserved space now, the graph itself later.

    An iframe rather than markup spliced into this page, for two reasons. The
    graph template is a complete document that styles ``body``, ``main``, ``h1``
    and bare SVG ``text``; inlining it would restyle the review page around it.
    And the normalizer behind it takes seconds (3.5s typical, 8.4s worst case
    over this corpus), so the graph has to arrive *after* the page -- a
    subresource does that with no fetch plumbing and no partial-render state to
    manage. The iframe carries HTML only, so a page load still transfers zero
    video or thumbnail bytes.
    """
    source = f"/raid-graph?video={urllib.parse.quote(video_id)}"
    return (
        '<section class="raid-graph"><h2>HP and cost timeline '
        '<span class="muted">— informational only; recomputed from the '
        'analysis artifact on every open, so it takes a few seconds</span>'
        '</h2><div class="frame">'
        f'<iframe src="{_e(source)}" loading="eager" '
        f'title="{_e(video_id)} remaining HP and cost"></iframe>'
        '<p class="waiting">running the raid normalizer…</p></div>'
        f"<script>{RAID_GRAPH_SCRIPT}</script></section>")


def render_video(data: ReviewData, video_id: str) -> str:
    with data.lock:
        connection = data.connection
        videos = _video_ids(connection)
        if video_id not in videos:
            return "<h1>unknown video</h1>"
        index = videos.index(video_id)
        video = _fetch(connection,
                       "SELECT * FROM video WHERE video_id = ?", [video_id])[0]
        segments = _fetch(
            connection,
            "SELECT * FROM segment WHERE video_id = ? ORDER BY start_frame, end_frame",
            [video_id])
        scans = _fetch(
            connection, "SELECT * FROM scan_current WHERE video_id = ?", [video_id])
        claims = _fetch(
            connection, "SELECT * FROM claim_current WHERE video_id = ? "
            "ORDER BY rank, sid", [video_id])
        # Only signals that actually assert segment rosters get a column in the
        # per-segment grid; a video-scoped signal lives in the panel above it,
        # so it can never be read as a row of the same table.
        segment_signals = sorted(
            {row["signal"] for row in scans if row["start_frame"] is not None})
        video_signals = sorted(
            {row["signal"] for row in scans if row["start_frame"] is None})
        verdicts = current_truth(connection, video_id)
        from .sequences import current_sequence_overrides
        sequences = current_sequence_overrides(connection, video_id)
        for segment in segments:
            key = (int(segment["start_frame"]), int(segment["end_frame"]))
            if key not in sequences and segment.get("reattach_decision") == "reattached":
                parent = (segment.get("reattach_from_start"), segment.get("reattach_from_end"))
                if parent in sequences:
                    sequences[key] = sequences[parent]
        status = current_video_status(connection).get(video_id)
        marks = _fetch(
            connection,
            "SELECT start_frame, end_frame, signal, sid FROM evidence_wrong_current "
            "WHERE video_id = ?", [video_id])

    # Read outside the lock and off a separate read-only connection: the boxes
    # live in the per-video L1 artifact, which is a different database entirely.
    # Routing it through the review connection's lock would serialise every
    # evidence request behind verdict writes for no reason at all.
    layout = layout_for(video["source_path"]) if video["source_path"] else None
    has_video = bool(video["video_path"]) and Path(video["video_path"]).exists()
    marked: dict[tuple[int, int], set[tuple[str, str]]] = {}
    for row in marks:
        marked.setdefault(
            (int(row["start_frame"]), int(row["end_frame"])), set()
        ).add((str(row["signal"]), str(row["sid"])))

    def bucket(rows: list[dict], start: int | None) -> dict[str, list[dict]]:
        grouped: dict[str, list[dict]] = {}
        for row in rows:
            if row["start_frame"] == start:
                grouped.setdefault(row["signal"], []).append(row)
        return grouped

    parts: list[str] = []
    previous = videos[index - 1] if index > 0 else None
    following = videos[index + 1] if index < len(videos) - 1 else None
    parts.append(
        "<header><h1>"
        f"{_e(video_id)} <span class='muted'>{_e(video['raid_boss'])}</span></h1>"
        '<div class="nav">'
        + (f'<a href="/video/{_e(previous)}">← {_e(previous)}</a>'
           if previous else '<span class="muted">← start</span>')
        + f'<span class="muted">{index + 1} / {len(videos)}</span>'
        + (f'<a href="/video/{_e(following)}">{_e(following)} →</a>'
           if following else '<span class="muted">end</span>')
        + '<a href="/">index</a></div></header>')

    back = f"/video/{urllib.parse.quote(video_id)}"
    dropped = status is not None and status.status == "disabled"
    if dropped:
        # Kept on the page, not hidden. The segments and every truth row below
        # still exist untouched -- the exclusion is a read-time filter, so the
        # evidence for the decision stays right next to the decision.
        parts.append(
            f'<div class="dropped"><h2>dropped from the dataset — '
            f'{_e(status.reason)}</h2>'
            + (f'<p class="hint">{_e(status.note)}</p>' if status.note else "")
            + '<p class="hint">Segments and verdicts below are unchanged and are '
              'still recorded; they are filtered out of exports and deviation '
              'while the video is dropped.</p>'
            + _enable_form(video_id, back=back) + "</div>")
    else:
        parts.append(f'<div class="dropped" style="background:none;'
                     f'border-color:#8884">{_disable_form(video_id, back=back)}'
                     "</div>")

    # Above every segment and outside the dropped-body dimming: one graph for
    # the whole video, and it is just as informative for a video that was
    # dropped as for one that was kept.
    parts.append(_raid_graph_section(video_id))

    if dropped:
        parts.append('<div class="dropped-body">')

    video_scans = bucket(scans, None)
    video_claims = bucket(claims, None)
    video_columns = "".join(
        _render_claim_column(data, signal,
                             (video_scans.get(signal) or [None])[0],
                             video_claims.get(signal, []))
        # Left un-toggleable on purpose: this panel is a candidate pool for the
        # whole video, so there is no single roster a click could edit.
        for signal in video_signals
        if video_scans.get(signal)
        and video_scans[signal][0]["status"] == "claimed")
    if video_columns:
        parts.append(
            '<div class="seg"><h2>video-scoped signals '
            '<span class="muted">— candidate pool only, not a segment roster'
            "</span></h2>"
            f'<div class="grid">{video_columns}</div></div>')

    for segment in segments:
        start = segment["start_frame"]
        segment_scans = bucket(scans, start)
        segment_claims = bucket(claims, start)
        verdict = verdicts.get((int(start), int(segment["end_frame"])))
        prefill, basis = _prefill_for(segment_claims, verdict)
        slot_order = resolve_slot_order(segment_claims)
        clash = order_discrepancy(segment_claims)
        if verdict is None or verdict.status in ROSTERLESS_STATUSES:
            # A signal-derived prefill is drawn in the order a save would store
            # it, using the same function the write path uses, so the form is
            # never showing an order the store would not agree with. An existing
            # verdict is left in ITS stored order instead -- including the ones
            # written before slot ordering existed, whose order is click order
            # and which are never rewritten.
            prefill = [item.sid for item in assign_slots(prefill, slot_order)]
        in_roster = frozenset(prefill)
        flags = ""
        if segment["needs_rereview"]:
            flags = (f'<span class="pill warn">needs re-review: '
                     f'{_e(segment["reattach_note"])}</span>')
        view = SegmentEvidence(
            video_id=video_id,
            start_frame=int(start),
            end_frame=int(segment["end_frame"]),
            has_video=has_video,
            select_ms=_select_ms(
                (segment_scans.get("character_select") or [None])[0]),
            thumbnail=layout,
            thumbnail_team=_thumbnail_team(segment_claims.get("thumbnail", [])),
            marks=frozenset(
                marked.get((int(start), int(segment["end_frame"])), ())),
            form_id=f"tf-{start}-{segment['end_frame']}",
        )
        columns = "".join(
            _render_claim_column(data, signal,
                                 (segment_scans.get(signal) or [None])[0],
                                 segment_claims.get(signal, []),
                                 in_roster=in_roster, segment_scoped=True,
                                 view=view)
            for signal in segment_signals)
        parts.append(
            f'<div class="seg" id="seg-{_e(start)}-{_e(segment["end_frame"])}">'
            f'<h2>frames {_e(start)}–{_e(segment["end_frame"])} '
            f'<span class="muted">{_e(segment["result_outcome"])} · '
            f'{_ms(segment["start_ms"])}–{_ms(segment["end_ms"])} · '
            f'seen as attempt {_e(segment["attempt_seen"])} / '
            f'team {_e(segment["team_seen"])} (debug only)</span>{flags}</h2>'
            f'<div class="grid">{columns}</div>'
            + _render_readings(
                data.join,
                (segment_scans.get("character_select") or [None])[0],
                segment_claims.get("character_select", []))
            + "<details><summary>signal evidence (raw)</summary><pre>"
            + _e(json.dumps({
                signal: json.loads(rows[0]["evidence_json"])
                for signal, rows in sorted(segment_scans.items())
            }, ensure_ascii=False, indent=1))
            + "</pre></details>"
            + _render_order_clash(data.join, clash)
            + _render_sequence_form(video_id, segment, sequences.get((int(start), int(segment["end_frame"]))))
            + _render_truth_form(
                data, video_id, segment, prefill, basis, verdict, slot_order,
                _star_proposals(segment_claims, verdict))
            + "</div>")
    if dropped:
        parts.append("</div>")
    parts.append(f"<script>{_picker_script(data.join)}</script>")
    return "".join(parts)


def _picker_script(join: StudentJoin) -> str:
    """Embed the 267-student catalogue for the picker's client-side filter.

    Small enough (a few tens of KB) to inline, which keeps the page a single
    request and means the picker cannot break because a second fetch failed.
    """
    # Every student is offered, including pairs that share a display name --
    # Hoshino (Armed) Tank vs Dealer are different units, and excluding either
    # would make one of them permanently unrecordable. They are identical in
    # both locales, so the path name rides along as the only thing that tells
    # them apart; it is blank for everyone else to keep the list readable.
    colliding = {sid for sids in join.name_collisions.values() for sid in sids}
    students = [
        [sid, student.name, student.name_en,
         student.path_name if sid in colliding else "", student.role]
        for sid, student in sorted(join.students.items(), key=lambda i: int(i[0]))
    ]
    return PICKER_SCRIPT % (
        json.dumps(students, ensure_ascii=False),
        json.dumps(DEFAULT_PORTRAIT_URL_TEMPLATE),
        MAX_ROSTER_SIZE,
        json.dumps([[state.code, state.label] for state in STAR_STATES]),
    )


def render_index(data: ReviewData) -> str:
    with data.lock:
        connection = data.connection
        rows = _fetch(connection, """
            SELECT v.video_id, v.raid_boss,
                   count(DISTINCT s.start_frame) AS segments,
                   sum(CASE WHEN s.needs_rereview THEN 1 ELSE 0 END) AS rereview,
                   count(DISTINCT t.start_frame) AS reviewed
            FROM video v
            LEFT JOIN segment s USING (video_id)
            LEFT JOIN truth_current t
                   ON t.video_id = s.video_id
                  AND t.start_frame = s.start_frame
                  AND t.end_frame = s.end_frame
            GROUP BY 1, 2 ORDER BY 1""")
        progress = _fetch(connection, """
            SELECT status, count(*) AS n FROM truth_current
            GROUP BY 1 ORDER BY 1""")
        totals = _fetch(connection, """
            SELECT signal, count(*) FILTER (WHERE status = 'claimed') AS claimed,
                   count(*) AS scanned
            FROM scan_current WHERE start_frame IS NOT NULL
            GROUP BY 1 ORDER BY 1""")
        statuses = current_video_status(connection)
        # Counted on enabled videos only: a `not_a_team` inside a dropped video
        # says nothing about segmentation quality on data we actually ship.
        not_a_team = int(_fetch(connection, """
            SELECT count(*) AS n FROM truth_current t
            JOIN video_enabled v ON v.video_id = t.video_id
            WHERE t.status = 'not_a_team'""")[0]["n"])
        dropped_by_reason = _fetch(connection, """
            SELECT reason, count(*) AS n FROM video_status_current
            WHERE status = 'disabled' GROUP BY 1 ORDER BY 2 DESC, 1""")
        slot_summary = _slot_order_summary(connection)

    slot_rows = "".join(
        f'<li>{_e(name)} <span class="sid">{slot_summary["by_signal"][name]} '
        f'segments</span></li>'
        for name in SLOT_PRECEDENCE)
    clashes = slot_summary["clashes"]
    clash_links = ", ".join(
        f'<a href="/video/{_e(video_id)}#seg-{_e(start)}-{_e(end)}">'
        f'{_e(video_id)}@{_e(start)}</a>'
        for video_id, start, end in clashes[:12])
    slot_orders = (
        slot_rows
        + f'<li class="muted">no slot order '
          f'<span class="sid">{slot_summary["unordered"]} segments</span></li>')
    if slot_summary["comparable"]:
        # Denominator is segments where at least two signals placed someone in a
        # striker slot -- a rate against all segments would read as small for
        # the wrong reason.
        rate = 100 * len(clashes) / slot_summary["comparable"]
        links = ""
        if clashes:
            links = (f'<br><span class="hint">{clash_links}'
                     + (" …" if len(clashes) > 12 else "") + "</span>")
        slot_orders += (
            '<li><span class="warn">striker order clash</span> '
            f'<span class="sid">{len(clashes)} of {slot_summary["comparable"]} '
            f'segments where two or more signals have a striker order '
            f'({rate:.0f}%)</span>'
            f"{links}</li>")
        # Broken out per pair because the owner ranked the signals
        # thumbnail >= character_select >> description: a thumbnail vs
        # character_select clash is a real problem, a description clash is the
        # known background rate, and one combined percentage hides which is which.
        pair_keys = [(first, second)
                     for index, first in enumerate(SLOT_PRECEDENCE)
                     for second in SLOT_PRECEDENCE[index + 1:]]
        for first, second in pair_keys:
            bucket = slot_summary["pairs"].get((first, second))
            if not bucket or not bucket["comparable"]:
                continue
            pair_rate = 100 * bucket["clashes"] / bucket["comparable"]
            slot_orders += (
                f'<li class="muted">{_e(first)} vs {_e(second)} '
                f'<span class="sid">{bucket["clashes"]} of '
                f'{bucket["comparable"]} ({pair_rate:.1f}%)</span></li>')

    coverage = "".join(
        f'<li>{_e(row["signal"])} <span class="sid">'
        f'{row["claimed"]} / {row["scanned"]} segments</span></li>'
        for row in totals)

    def item(row: dict[str, Any]) -> str:
        video_id = row["video_id"]
        status = statuses.get(video_id)
        body = (
            f'<a href="/video/{_e(video_id)}">{_e(video_id)}</a> '
            f'<span class="sid">{_e(row["raid_boss"])} · '
            f'{row["reviewed"]}/{row["segments"]} reviewed'
            + (f' · <span class="warn">{row["rereview"]} need re-review</span>'
               if row["rereview"] else "")
            + "</span>")
        if status is None or status.status != "disabled":
            return f"<li>{body}</li>"
        # Greyed rather than removed, with undo inline: the point of recording a
        # drop is that someone can see it was made and reverse it in one click.
        return (f'<li class="dropped-row">{body} '
                f'<span class="pill warn">dropped: {_e(status.reason)}</span> '
                + (f'<span class="hint">{_e(status.note)}</span> '
                   if status.note else "")
                + _enable_form(video_id, back="/") + "</li>")

    items = "".join(item(row) for row in rows)
    reviewed = sum(row["n"] for row in progress)
    total = sum(row["segments"] for row in rows)
    verdicts = ", ".join(f'{row["status"]} {row["n"]}' for row in progress) or "none"
    disabled = sum(1 for record in statuses.values()
                   if record.status == "disabled")
    reasons = ", ".join(f'{row["reason"]} {row["n"]}' for row in dropped_by_reason)
    return (f"<header><h1>roster review — {len(rows) - disabled} videos"
            + (f' <span class="muted">+ {disabled} dropped</span>'
               if disabled else "")
            + "</h1></header>"
            + '<form id="export-form" method="post" action="/export"><label>Season '
              f'<input name="season" required maxlength="80" value="{_e(data.store.stem)}">'
              '</label> <button type="submit">Download reviewed export</button>'
              '<p class="hint">ZIP containing the season database, JSON, CSV tables, and HTML report. '
              'Only settled reviewed teams are published.</p></form>'
            + _EXPORT_PROGRESS_SCRIPT
            + "<h3>dataset</h3><ul>"
            + f'<li>{len(rows) - disabled} enabled · {disabled} dropped'
            + (f' <span class="sid">({_e(reasons)})</span>' if reasons else "")
            + "</li>"
            # Surfaced as a standing number, not buried in the verdict list: it
            # is a diagnostic on `phase_normalization`'s segmentation. A handful
            # is hand-cleanup; 30+ is a bug worth fixing in code.
            + f'<li>{not_a_team} segments marked <span class="verdict '
              f'not_a_team">not_a_team</span> '
              '<span class="hint">segmenter split out a non-team transition — '
              'if this grows, fix phase_normalization rather than hand-dropping'
              "</span></li></ul>"
            + f"<h3>review progress</h3><ul><li>{reviewed} / {total} segments "
            + f'<span class="sid">({_e(verdicts)})</span></li></ul>'
            + f"<h3>segment-scope coverage</h3><ul>{coverage}</ul>"
            # Which signal a new verdict's slot positions come from, and how
            # often the top two disagree. Reported as a standing number by
            # request: the disagreement is a fact about the corpus to look at,
            # and nothing in the code reconciles it.
            + '<h3>slot order <span class="hint">precedence: '
            + " → ".join(_e(name) for name in SLOT_PRECEDENCE)
            + f" · clashes compared on striker slots 1–{STRIKER_SLOTS} only"
            + f"</span></h3><ul>{slot_orders}</ul>"
            + f"<h3>videos</h3><ul>{items}</ul>")


def _submit_truth(data: ReviewData, form: dict[str, list[str]]) -> tuple[str, int, int]:
    """Validate a posted verdict and append it. Returns the segment key."""
    def one(name: str) -> str:
        values = form.get(name) or []
        if not values:
            raise ValueError(f"missing field: {name}")
        return values[0]

    video_id = one("video_id")
    start, end = int(one("start_frame")), int(one("end_frame"))
    action = (form.get("action") or ["save"])[0]
    submitted = [sid for sid in form.get("sid", []) if sid]
    unknown = [sid for sid in submitted if sid not in data.join.students]
    if unknown:
        raise ValueError(f"unknown student ids: {unknown}")
    # Store exactly the sid the reviewer chose. Students sharing a display
    # name are distinct units, so there is nothing to canonicalise onto -- the
    # picker disambiguates them by path name and portrait, and collapsing them
    # here would make one of the pair permanently unrecordable.
    submitted = list(dict.fromkeys(submitted))
    # Server-side is the real guard: the browser's own cap is a convenience and
    # a hand-rolled POST (or a stale page) bypasses it entirely.
    # A rosterless verdict discards the roster, so an oversized one is moot there.
    if action not in ROSTERLESS_STATUSES and len(submitted) > MAX_ROSTER_SIZE:
        raise ValueError(
            f"a team is at most {MAX_ROSTER_SIZE} students; this roster has "
            f"{len(submitted)}: {submitted}")

    with data.lock:
        connection = data.connection
        if not connection.execute(
            "SELECT count(*) FROM segment WHERE video_id = ? AND start_frame = ? "
            "AND end_frame = ?", [video_id, start, end]).fetchone()[0]:
            raise ValueError("no such segment")
        if action in ROSTERLESS_STATUSES:
            # `unverifiable` and `not_a_team` both land here and both store no
            # members, but the status written is the one the reviewer pressed --
            # they are never mapped onto each other.
            status, members = action, []
        else:
            submitted_stars = _star_pairs(form.get("star", []))
            status = resolve_status(
                form.get("prefill", []), submitted,
                _star_pairs(form.get("prefill_star", [])), submitted_stars)
            # Slot order comes from the signals, not from the order the reviewer
            # happened to click students in -- the form order is a record of
            # mouse movements and carries no information about the team. Read
            # here rather than trusted from the page so a stale tab or a
            # hand-rolled POST cannot smuggle in an order.
            order = resolve_slot_order(_segment_claims(connection, video_id, start, end))
            members = [
                TruthMember(assignment.sid,
                            slot_index=assignment.slot_index,
                            star=submitted_stars.get(assignment.sid),
                            slot_source=assignment.slot_source)
                for assignment in _role_assignments(data.join, submitted, order)
            ]
        write_truth(
            connection, video_id=video_id, start_frame=start, end_frame=end,
            status=status, members=members,
            note=(form.get("note") or [""])[0].strip(),
        )
        # Marks ride along with the verdict rather than posting separately, so
        # "the evidence was wrong" is recorded by the same action that records
        # what the roster actually was -- which is what makes it one mark per
        # correction instead of a second thing to remember to press.
        sync_segment_marks(
            connection, video_id=video_id, start_frame=start, end_frame=end,
            marked=_evidence_pairs(form.get("evidence_wrong", [])),
            offered=_evidence_pairs(form.get("evidence_offered", [])),
        )
    return video_id, start, end


def _evidence_pairs(values: list[str]) -> list[tuple[str, str]]:
    """Parse ``signal:sid`` ticks off the form.

    Anything malformed or naming a signal whose evidence nobody authored is
    dropped rather than raising: these arrive alongside a verdict, and a
    hand-rolled or stale POST must not be able to cost the reviewer the roster
    they were actually saving. The schema CHECK is the real guard.
    """
    pairs = []
    for value in values:
        signal, sep, sid = value.partition(":")
        if sep and sid and signal in EVIDENCE_AUTHORED_SIGNALS:
            pairs.append((signal, sid))
    return pairs


def _star_pairs(values: list[str]) -> dict[str, int]:
    """Parse ``sid:code`` star selections off the form, keyed by student.

    Dropped rather than raised on anything malformed or outside the nine states,
    for the same reason ``_evidence_pairs`` is forgiving: a star rides along with
    a verdict, and a stale tab must never cost the reviewer the roster they were
    saving. A blank selection submits an empty value and simply does not appear
    here, which is how "not recorded" stays NULL.
    """
    pairs: dict[str, int] = {}
    for value in values:
        sid, sep, code = value.partition(":")
        state = decode_star(code) if sep and sid else None
        if state is not None:
            # Last wins. Duplicates cannot come from the form -- one select per
            # member, and addMember refuses a student already held -- so this is
            # only ever reached by a hand-rolled POST.
            pairs[sid] = state.code
    return pairs


def _submit_video_status(data: ReviewData, form: dict[str, list[str]]) -> str:
    """Append a video enable/disable decision. Returns where to redirect."""
    video_id = (form.get("video_id") or [""])[0]
    if not video_id:
        raise ValueError("missing field: video_id")
    status = (form.get("status") or [""])[0]
    with data.lock:
        set_video_status(
            data.connection,
            video_id=video_id,
            status=status,
            reason=(form.get("reason") or [""])[0],
            note=(form.get("note") or [""])[0],
        )
    # The control appears on both the index and the video page; each sends the
    # page it was pressed on so the reviewer lands back where they were.
    back = (form.get("back") or ["/"])[0]
    return back if back.startswith("/") else "/"


def _ms(value: Any) -> str:
    if value is None:
        return "?"
    seconds, milliseconds = divmod(int(value), 1000)
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes:d}:{seconds:02d}.{milliseconds // 100}"



_EXPORT_PROGRESS_SCRIPT = r"""
<p id="export-progress" role="status" aria-live="polite"></p>
<script>
(() => {
 const form = document.getElementById('export-form');
 const status = document.getElementById('export-progress');
 form.addEventListener('submit', async event => {
  event.preventDefault();
  const button = form.querySelector('button'); button.disabled = true;
  const started = Date.now(); let active = true;
  status.textContent = 'Starting export';
  const timer = setInterval(async () => {
   try {
    const response = await fetch('/export-status', {cache: 'no-store'});
    const update = await response.json();
    if (active) status.textContent = update.message + ' — ' + Math.floor((Date.now()-started)/1000) + 's elapsed';
   } catch (_) { if (active) status.textContent = 'Waiting for server status'; }
  }, 1500);
  try {
   const response = await fetch('/export', {method: 'POST', body: new URLSearchParams(new FormData(form))});
   if (!response.ok) {
    const doc = new DOMParser().parseFromString(await response.text(), 'text/html');
    throw new Error(doc.body.textContent.trim());
   }
   const url = URL.createObjectURL(await response.blob());
   const link = document.createElement('a'); link.href = url; link.download = 'reviewed-export.zip'; link.click();
   setTimeout(() => URL.revokeObjectURL(url), 60000);
   status.textContent = 'Export complete. Download started.';
  } catch (error) { status.textContent = 'Export failed: ' + error.message; }
  finally { active = false; clearInterval(timer); button.disabled = false; }
 });
})();
</script>
"""

def serve(*, store: str | Path, join: StudentJoin,
          host: str = "127.0.0.1", port: int = 8731) -> None:
    # Writable, because the review page is now also the write path.
    data = ReviewData(Path(store), join, connect(store), threading.Lock())
    export_slot = threading.BoundedSemaphore(1)
    export_status = {"message": "No export running"}
    status_lock = threading.Lock()

    def report_export(message):
        with status_lock:
            export_status["message"] = message
        print(f"Export: {message}", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - http.server API
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/export-status":
                with status_lock:
                    payload = json.dumps(export_status).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif parsed.path == "/":
                self._html(render_index(data))
            elif parsed.path.startswith("/video/"):
                self._html(render_video(
                    data, urllib.parse.unquote(parsed.path[len("/video/"):])))
            elif parsed.path == "/raid-graph":
                self._raid_graph(urllib.parse.parse_qs(parsed.query))
            elif parsed.path == "/media":
                self._media(urllib.parse.parse_qs(parsed.query))
            else:
                self.send_error(404)

        def do_POST(self) -> None:  # noqa: N802 - http.server API
            path = urllib.parse.urlparse(self.path).path
            if path not in ("/truth", "/video-status", "/sequence", "/export"):
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length") or 0)
            form = urllib.parse.parse_qs(
                self.rfile.read(length).decode("utf-8"), keep_blank_values=True)
            try:
                if path == "/export":
                    self._export(form)
                    return
                if path == "/sequence":
                    video_id, start, end = _submit_sequence(data, form)
                    location = (f"/video/{urllib.parse.quote(video_id)}"
                                f"#seg-{start}-{end}")
                elif path == "/truth":
                    video_id, start, end = _submit_truth(data, form)
                    location = (f"/video/{urllib.parse.quote(video_id)}"
                                f"#seg-{start}-{end}")
                else:
                    location = _submit_video_status(data, form)
            except ValueError as error:
                self.send_error(400, str(error))
                return
            except Exception as error:  # noqa: BLE001
                # Anything not anticipated used to escape do_POST and drop the
                # connection, which shows in the browser as a dead button with
                # no message at all. A 500 carrying the exception is the only
                # way the reviewer learns their verdict was not saved.
                self.send_error(500, f"{type(error).__name__}: {error}")
                return
            # POST-then-redirect: a reload must not silently append a second
            # verdict for the same segment.
            self.send_response(303)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _export(self, form: dict[str, list[str]]) -> None:
            from .export import create_review_bundle
            if not export_slot.acquire(blocking=False):
                self.send_error(429, "An export is already running; try again when it finishes")
                return
            try:
                with tempfile.TemporaryDirectory(prefix="kronos-download-") as directory:
                    output = Path(directory) / "reviewed-export.zip"
                    create_review_bundle(data, (form.get("season") or [""])[0], output, progress=report_export)
                    report_export("Export ready; downloading")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Disposition", 'attachment; filename="reviewed-export.zip"')
                    self.send_header("Content-Length", str(output.stat().st_size))
                    self.end_headers()
                    try:
                        with output.open("rb") as handle:
                            while chunk := handle.read(1024 * 1024):
                                self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        return
            finally:
                export_slot.release()

        def _raid_graph(self, query: dict[str, list[str]]) -> None:
            """Serve one video's HP/cost graph as a standalone document.

            The store lookup is the only thing that touches the review
            connection, and it is a single indexed row. Everything after it runs
            on the analysis artifact's own read-only connection, deliberately
            outside ``data.lock``: holding that lock for the seconds the
            normalizer takes would stall every verdict save on the page.
            """
            video_id = (query.get("video") or [""])[0]
            if not video_id:
                self.send_error(404)
                return
            with data.lock:
                rows = _fetch(
                    data.connection,
                    "SELECT source_path, raid_boss FROM video WHERE video_id = ?",
                    [video_id])
                from .export import reviewed_graph_context
                reviewed_rosters, sequences = reviewed_graph_context(data.connection, video_id, data.join)
            if not rows or not rows[0]["source_path"]:
                self.send_error(404)
                return
            try:
                graph = compute_graph(
                    rows[0]["source_path"], video_id=video_id,
                    raid_boss=rows[0]["raid_boss"], reviewed_rosters=reviewed_rosters,
                    sequences=sequences)
                document = render_document(graph)
            except RaidGraphError as error:
                document = render_message(video_id, str(error))
            except Exception as error:  # noqa: BLE001
                # The graph is informational, so nothing about it is worth a
                # broken frame or a dead page: whatever went wrong is shown in
                # the slot the graph would have filled.
                document = render_message(
                    video_id, f"{type(error).__name__}: {error}")
            self._document(document)

        def _document(self, document: str) -> None:
            payload = document.encode("utf-8")
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                # The graph is recomputed on every open by design, so it must
                # not be answered from the browser's cache either.
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                # The reviewer navigated away while the normalizer was still
                # running. The work is finished and discarded; that is the whole
                # cost of an abandoned graph, and it is not an error.
                return

        def _media_path(self, query: dict[str, list[str]]) -> Path | None:
            """Resolve ``?video=<id>&kind=`` to a file, by lookup only.

            The id is looked up and the path comes from the store; a path is
            never accepted from the query string. This server binds to
            localhost with no auth, and a path parameter would make it an
            arbitrary-file reader for anything else running on the machine.
            """
            video_id = (query.get("video") or [""])[0]
            kind = (query.get("kind") or ["video"])[0]
            if not video_id:
                return None
            with data.lock:
                rows = _fetch(
                    data.connection,
                    "SELECT video_path, source_path FROM video WHERE video_id = ?",
                    [video_id])
            if not rows:
                return None
            if kind == "video":
                raw = rows[0]["video_path"]
                return Path(raw) if raw else None
            if kind == "thumb":
                # The jpg's location is a fact about the analysis, not about the
                # review store, so it comes from the same current row the boxes
                # do -- a thumbnail served from anywhere else could disagree
                # with the coordinates drawn over it.
                source = rows[0]["source_path"]
                layout = layout_for(source) if source else None
                return (Path(layout.image_path)
                        if layout and layout.image_path else None)
            return None

        def _media(self, query: dict[str, list[str]]) -> None:
            path = self._media_path(query)
            if path is None or not path.is_file():
                self.send_error(404)
                return
            size = path.stat().st_size
            span = parse_range(self.headers.get("Range"), size)
            if span == "unsatisfiable":
                # A 416 has to carry the real size, or the player has no way to
                # correct its next request and simply retries the same one.
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            try:
                if span is None:
                    payload = path.read_bytes()
                    self.send_response(200)
                else:
                    payload = read_slice(path, span)
                    self.send_response(206)
                    # Recomputed from what was actually read, never from what
                    # was asked for: read_slice caps at CHUNK, and a 206 whose
                    # body is shorter than its declared Content-Range hangs the
                    # player rather than failing visibly.
                    self.send_header(
                        "Content-Range",
                        f"bytes {span.start}-{span.start + len(payload) - 1}"
                        f"/{size}")
                self.send_header("Content-Type", content_type_for(path))
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                # A media element abandons ranges constantly while seeking. That
                # is normal client behaviour, not an error worth a traceback.
                return

        def _html(self, body: str) -> None:
            page = (
                "<!doctype html><meta charset='utf-8'>"
                "<meta name='viewport' content='width=device-width,initial-scale=1'>"
                f"<title>roster review</title><style>{STYLE}</style>{body}")
            payload = page.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"roster review on http://{host}:{port}/  (ctrl-c to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        data.connection.close()


__all__ = ["ReviewData", "render_index", "render_video", "serve"]

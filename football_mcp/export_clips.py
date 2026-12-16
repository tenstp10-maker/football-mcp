"""Exports replay clips (25 fps tracking + events) for the 3D viewer in viewer/.

    python -m football_mcp.export_clips            -> viewer/clips.json

Each clip stores positions as base64 int16 decimetres: per frame, [x, y] for every
player in `players` order, then the ball. -32768 marks 'not on the pitch'.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np

from .data import FPS, load_match

NAN16 = -32768


def _default_clips():
    clips = []
    for mid in ("game1", "game2"):
        m = load_match(mid)
        goals = m.events[(m.events.type == "SHOT") & m.events.subtype.str.contains("GOAL")]
        score = {"Home": 0, "Away": 0}
        for _, g in goals.iterrows():
            score[g.team] += 1
            clips.append(dict(match_id=mid, center=int(g.start_frame), before=20, after=6,
                              title=f"Goal {score['Home']}-{score['Away']} · {g['from']}",
                              focus=g["from"]))
    clips.insert(1, dict(match_id="game1", center=load_match("game1").frame_at_clock("06:23"), before=12, after=6,
                         title="Counterattack · 35 m carry", focus="Player10"))
    return clips


def export_clip(c: dict) -> dict:
    m = load_match(c["match_id"])
    a = max(0, c["center"] - c["before"] * FPS)
    # start when play is live: skip back past any >2 s spell with no ball data
    gone = np.isnan(m.ball[a:c["center"], 0])
    run = 0
    for k in range(len(gone) - 1, -1, -1):
        run = run + 1 if gone[k] else 0
        if run > 2 * FPS:
            a = a + k + run
            break
    a = min(a, c["center"] - 6 * FPS)
    b = min(len(m.period) - 1, c["center"] + c["after"] * FPS)
    per = int(m.period[c["center"]])
    sl = slice(a, b + 1)
    keep = [i for i in range(len(m.players)) if not np.all(np.isnan(m.pos[sl, i, 0]))]
    arr = np.concatenate([m.pos[sl][:, keep], m.ball[sl][:, None]], axis=1)  # (F, P+1, 2)
    q = np.where(np.isnan(arr), NAN16, np.round(arr * 10)).astype("<i2")
    ev = m.events[(m.events.start_frame >= a) & (m.events.start_frame <= b)]
    events = [{"f": int(r.start_frame - a), "fe": int(min(r.end_frame, b) - a), "type": r.type,
               "sub": r.subtype, "team": r.team, "from": r["from"], "to": r["to"], "clock": r.clock}
              for _, r in ev.iterrows()]
    goals = m.events[(m.events.type == "SHOT") & m.events.subtype.str.contains("GOAL")]
    return {
        "id": f"{c['match_id']}-{c['center']}",
        "title": c["title"],
        "match": c["match_id"].replace("game", "Game "),
        "score": f"Home {int((goals.team == 'Home').sum())}-{int((goals.team == 'Away').sum())} Away",
        "focus": c.get("focus"),
        "period": per,
        "fps": FPS,
        "start_clock_s": _clock_s(m, a),
        "frames": int(b - a + 1),
        "attack": {"Home": m.attack("Home", per), "Away": m.attack("Away", per)},
        "players": [{"id": m.players[i], "team": m.team_of[m.players[i]], "no": m.jersey[m.players[i]]} for i in keep],
        "pos": base64.b64encode(q.tobytes()).decode(),
        "events": events,
    }


def _clock_s(m, f):
    per = int(m.period[f])
    return round((0 if per == 1 else 2700) + float(m.time_s[f] - m.period_start[per]), 2)


def main(out: str | None = None):
    out = Path(out or Path(__file__).resolve().parent.parent / "viewer" / "clips.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    clips = [export_clip(c) for c in _default_clips()]
    out.write_text(json.dumps({"clips": clips}, separators=(",", ":")))
    print(f"wrote {len(clips)} clips, {out.stat().st_size / 1e6:.1f} MB -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

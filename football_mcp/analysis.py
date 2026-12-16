"""Question-answering primitives over synced tracking + event data.

Every function returns plain JSON-friendly dicts so they can be handed to an LLM as-is.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .data import FPS, PITCH_L, PITCH_W, Match

SPRINT_MS = 7.0        # 25.2 km/h
HSR_MS = 5.5           # 19.8 km/h
GOAL_HALF_W = 3.66


def _r(x, n=1):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def _window(m: Match, from_clock: str | None, to_clock: str | None) -> slice:
    a = m.frame_at_clock(from_clock) if from_clock else 0
    b = m.frame_at_clock(to_clock) if to_clock else len(m.period) - 1
    if b < a:
        a, b = b, a
    return slice(a, b + 1)


def _norm_x(m: Match, team: str, period: int, x):
    """x in the team's attacking frame (always attacking towards +52.5)."""
    return x * m.attack(team, period)


def _label(m: Match, i: int) -> str:
    p = m.players[i]
    return f"{p} ({m.team_of[p]} #{m.jersey[p]})"


def _speed(m: Match, f: int, i: int) -> float:
    return float(np.linalg.norm(m.vel[f, i]))


def _on_pitch(m: Match, f: int) -> np.ndarray:
    return ~np.isnan(m.pos[f, :, 0])


def _carrier(m: Match, f: int, max_d: float = 2.5):
    if np.isnan(m.ball[f, 0]):
        return None
    d = np.linalg.norm(m.pos[f] - m.ball[f], axis=1)
    if np.all(np.isnan(d)):
        return None
    i = int(np.nanargmin(d))
    return i if d[i] <= max_d else None


def _seg_dist(p, a, b):
    ab = b - a
    L = float(ab @ ab)
    if L == 0:
        return float(np.linalg.norm(p - a))
    t = np.clip(((p - a) @ ab) / L, 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def _shape(m: Match, f: int, team: str) -> dict | None:
    idx = [i for i in m.players_of(team) if not np.isnan(m.pos[f, i, 0])]
    if len(idx) < 5:
        return None
    per = int(m.period[f])
    xs = _norm_x(m, team, per, m.pos[f, idx, 0])
    ys = m.pos[f, idx, 1]
    gk = int(np.argmin(xs))
    out_x = np.delete(xs, gk); out_y = np.delete(ys, gk)
    return {
        "defensive_line_m_from_own_goal": _r(np.clip(np.min(out_x) + PITCH_L / 2, 0, PITCH_L)),
        "highest_player_m_from_own_goal": _r(np.clip(np.max(out_x) + PITCH_L / 2, 0, PITCH_L)),
        "length_m": _r(np.ptp(out_x)),
        "width_m": _r(np.ptp(out_y)),
        "area_m2": _r(np.ptp(out_x) * np.ptp(out_y), 0),
    }


# ---------------------------------------------------------------- overview tools

def match_summary(m: Match) -> dict:
    ev = m.events
    rows = []
    sl = slice(None)
    for i, p in enumerate(m.players):
        on = ~np.isnan(m.pos[:, i, 0])
        if on.sum() < FPS * 30:
            continue
        mine = ev[ev["from"] == p]
        passes = int((mine.type == "PASS").sum())
        lost_pass = int(((mine.type == "BALL LOST") & mine.subtype.str.contains("INTERCEPTION|CROSS|HEAD|CLEARANCE|GOAL KICK|THROUGH", regex=True)).sum())
        shots = mine[mine.type == "SHOT"]
        phys = _physical(m, i, sl)
        rows.append({
            "player": p, "team": m.team_of[p], "jersey": m.jersey[p],
            "minutes": _r(on.sum() / FPS / 60, 0),
            "passes": passes, "pass_accuracy_pct": _r(100 * passes / max(1, passes + lost_pass), 0),
            "shots": len(shots), "goals": int(shots.subtype.str.contains("GOAL").sum()),
            "distance_km": phys["distance_km"], "top_speed_kmh": phys["top_speed_kmh"],
            "sprints": phys["sprints"],
        })
    goals = ev[(ev.type == "SHOT") & ev.subtype.str.contains("GOAL")]
    team_stats = {}
    for tm, code in (("Home", 1), ("Away", 2)):
        t_ev = ev[ev.team == tm]
        live = m.possession > 0
        team_stats[tm] = {
            "goals": int((goals.team == tm).sum()),
            "possession_pct": _r(100 * (m.possession[live] == code).mean(), 0),
            "shots": int((t_ev.type == "SHOT").sum()),
            "passes": int((t_ev.type == "PASS").sum()),
            "distance_km": _r(sum(r["distance_km"] for r in rows if r["team"] == tm), 1),
        }
    return {
        "match": m.title,
        "teams": team_stats,
        "goals": [{"clock": g.clock, "team": g.team, "scorer": g["from"], "event_id": int(g.event_id),
                   "detail": g.subtype} for _, g in goals.iterrows()],
        "players": sorted(rows, key=lambda r: (r["team"], -r["minutes"])),
        "note": "Players are anonymised in Metrica's sample data (Player1..Player28).",
    }


def find_events(m: Match, type: str | None = None, player: str | None = None, team: str | None = None,
                subtype_contains: str | None = None, from_clock: str | None = None,
                to_clock: str | None = None, limit: int = 30) -> dict:
    ev = m.events
    if type:
        ev = ev[ev.type.str.upper() == type.upper()]
    if team:
        ev = ev[ev.team.str.lower() == team.lower()]
    if player:
        p = m.players[m.pidx(player)]
        ev = ev[(ev["from"] == p) | (ev["to"] == p)]
    if subtype_contains:
        ev = ev[ev.subtype.str.contains(subtype_contains, case=False, regex=False)]
    if from_clock or to_clock:
        w = _window(m, from_clock, to_clock)
        ev = ev[(ev.start_frame >= w.start) & (ev.start_frame < w.stop)]
    total = len(ev)
    cols = ["event_id", "clock", "team", "type", "subtype", "from", "to", "start_x", "start_y", "end_x", "end_y"]
    out = ev[cols].head(limit).replace({np.nan: None})
    return {"total_matching": total, "returned": len(out), "events": out.to_dict("records"),
            "coords": "metres, centre spot = (0,0), pitch 105x68"}


# ---------------------------------------------------------------- the moment

def moment(m: Match, clock: str | None = None, event_id: int | None = None,
           focus_player: str | None = None) -> dict:
    if event_id is not None:
        e = m.events.iloc[int(event_id)]
        f = int(e.start_frame)
    elif clock:
        f = m.frame_at_clock(clock)
    else:
        raise ValueError("Give a clock (MM:SS) or an event_id")
    per = int(m.period[f])
    on = _on_pitch(m, f)
    carrier = _carrier(m, f)
    poss = {0: None, 1: "Home", 2: "Away"}[int(m.possession[f])]

    players = []
    for i in np.where(on)[0]:
        tm = m.team_of[m.players[i]]
        opp = [j for j in np.where(on)[0] if m.team_of[m.players[j]] != tm]
        d_opp = np.linalg.norm(m.pos[f, opp] - m.pos[f, i], axis=1)
        players.append({
            "player": m.players[i], "team": tm, "jersey": m.jersey[m.players[i]],
            "x": _r(m.pos[f, i, 0]), "y": _r(m.pos[f, i, 1]),
            "speed_kmh": _r(_speed(m, f, i) * 3.6),
            "nearest_opponent": m.players[opp[int(np.argmin(d_opp))]] if len(opp) else None,
            "nearest_opponent_m": _r(np.min(d_opp)) if len(opp) else None,
        })

    out = {
        "clock": m.frame_clock(f), "period": per, "frame": f,
        "in_possession": poss,
        "ball": {"x": _r(m.ball[f, 0]), "y": _r(m.ball[f, 1])},
        "ball_carrier": _label(m, carrier) if carrier is not None else None,
        "attacking_direction": {t: ("+x (right)" if m.attack(t, per) > 0 else "-x (left)") for t in ("Home", "Away")},
        "team_shape": {t: _shape(m, f, t) for t in ("Home", "Away")},
        "players": players,
    }
    if event_id is not None:
        out["event"] = {"type": e.type, "subtype": e.subtype, "from": e["from"], "to": e["to"]}

    # passing options for whoever has the ball
    if carrier is not None:
        tm = m.team_of[m.players[carrier]]
        mates = [j for j in np.where(on)[0] if m.team_of[m.players[j]] == tm and j != carrier]
        opps = [j for j in np.where(on)[0] if m.team_of[m.players[j]] != tm]
        opts = []
        for j in mates:
            nd = float(np.min(np.linalg.norm(m.pos[f, opps] - m.pos[f, j], axis=1)))
            lane = min(_seg_dist(m.pos[f, o], m.pos[f, carrier], m.pos[f, j]) for o in opps)
            opts.append({
                "player": m.players[j], "distance_m": _r(np.linalg.norm(m.pos[f, j] - m.pos[f, carrier])),
                "forward_m": _r(_norm_x(m, tm, per, m.pos[f, j, 0] - m.pos[f, carrier, 0])),
                "space_to_nearest_defender_m": _r(nd),
                "lane_clear": lane > 2.0,
                "open": nd > 5 and lane > 2.0,
            })
        out["passing_options"] = sorted(opts, key=lambda o: (-o["open"], -(o["forward_m"] or 0)))
    if focus_player:
        i = m.pidx(focus_player)
        if on[i]:
            d = np.linalg.norm(m.pos[f] - m.pos[f, i], axis=1)
            order = [j for j in np.argsort(d) if j != i and on[j]][:5]
            out["focus"] = {
                "player": _label(m, i), "speed_kmh": _r(_speed(m, f, i) * 3.6),
                "distance_to_ball_m": _r(np.linalg.norm(m.pos[f, i] - m.ball[f])),
                "closest_players": [{"player": _label(m, j), "distance_m": _r(d[j])} for j in order],
            }
        else:
            out["focus"] = {"player": _label(m, i), "note": "not on the pitch at this moment"}
    return out


# ---------------------------------------------------------------- event deep dive

def _xg(dist, angle_rad, blockers, header):
    z = -1.2 - 0.11 * dist + 1.3 * angle_rad - 0.35 * blockers - (0.8 if header else 0)
    return 1 / (1 + math.exp(-z))


def event_detail(m: Match, event_id: int) -> dict:
    e = m.events.iloc[int(event_id)]
    f0, f1 = int(e.start_frame), int(e.end_frame)
    per = int(e.period)
    tm = e.team
    out = {"event_id": int(event_id), "clock": e.clock, "team": tm, "type": e.type, "subtype": e.subtype,
           "from": e["from"], "to": e["to"],
           "start": [_r(e.start_x), _r(e.start_y)], "end": [_r(e.end_x), _r(e.end_y)]}
    if tm not in ("Home", "Away") or not e["from"]:
        return out
    i = m.players.index(e["from"]) if e["from"] in m.players else None
    on = _on_pitch(m, f0)
    opps = [j for j in np.where(on)[0] if m.team_of[m.players[j]] != tm]
    if i is not None and opps:
        d = np.linalg.norm(m.pos[f0, opps] - m.pos[f0, i], axis=1)
        out["pressure_on_player"] = {"nearest_opponent": m.players[opps[int(np.argmin(d))]],
                                     "distance_m": _r(d.min()),
                                     "opponents_within_5m": int((d < 5).sum())}
        out["player_speed_kmh"] = _r(_speed(m, f0, i) * 3.6)

    if e.type == "PASS" and not np.isnan(e.start_x):
        sx = _norm_x(m, tm, per, e.start_x); ex = _norm_x(m, tm, per, e.end_x)
        opp_x0 = _norm_x(m, tm, per, m.pos[f0, opps, 0])
        bypassed = int(((opp_x0 > sx) & (opp_x0 < ex)).sum())
        out["pass"] = {
            "length_m": _r(math.hypot(e.end_x - e.start_x, e.end_y - e.start_y)),
            "progress_towards_goal_m": _r(ex - sx),
            "opponents_bypassed": bypassed,
            "line_breaking": bypassed >= 3,
            "duration_s": _r(e.end_s - e.start_s, 2),
        }
        if e["to"] in m.players:
            j = m.players.index(e["to"])
            on1 = _on_pitch(m, f1)
            opps1 = [k for k in np.where(on1)[0] if m.team_of[m.players[k]] != tm]
            if on1[j] and opps1:
                d1 = np.linalg.norm(m.pos[f1, opps1] - m.pos[f1, j], axis=1)
                out["pass"]["receiver_space_m"] = _r(d1.min())
                out["pass"]["receiver_speed_kmh"] = _r(_speed(m, f1, j) * 3.6)
        # carry that followed the reception
        carry = _carry_after(m, int(event_id))
        if carry:
            out["receiver_carry"] = carry

    if e.type == "SHOT":
        att = m.attack(tm, per)
        goal = np.array([att * PITCH_L / 2, 0.0])
        bxy = m.ball[f0] if not np.isnan(m.ball[f0, 0]) else np.array([e.start_x, e.start_y])
        p1, p2 = goal + [0, GOAL_HALF_W], goal - [0, GOAL_HALF_W]
        a, b = p1 - bxy, p2 - bxy
        ang = abs(math.atan2(a[0] * b[1] - a[1] * b[0], a @ b))
        dist = float(np.linalg.norm(goal - bxy))
        blockers, gk = 0, None
        for j in opps:
            p = m.pos[f0, j]
            # inside the ball-post triangle?
            def s(u, v, w): return (u[0] - w[0]) * (v[1] - w[1]) - (v[0] - w[0]) * (u[1] - w[1])
            d1, d2, d3 = s(p, bxy, p1), s(p, p1, p2), s(p, p2, bxy)
            if not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0)):
                blockers += 1
            if gk is None or abs(m.pos[f0, j, 0] - goal[0]) < abs(m.pos[f0, gk, 0] - goal[0]):
                gk = j
        header = "HEAD" in e.subtype
        out["shot"] = {
            "distance_to_goal_m": _r(dist), "angle_to_goal_deg": _r(math.degrees(ang)),
            "defenders_between_ball_and_goal": blockers,
            "goalkeeper": m.players[gk] if gk is not None else None,
            "goalkeeper_off_line_m": _r(abs(m.pos[f0, gk, 0] - goal[0])) if gk is not None else None,
            "header": header,
            "xg_estimate": _r(_xg(dist, ang, blockers, header), 2),
            "outcome": e.subtype,
            "xg_note": "simple distance/angle/blockers logistic model, illustrative only",
        }
    return out


def _carry_after(m: Match, pass_event_id: int) -> dict | None:
    ev = m.events
    e = ev.iloc[pass_event_id]
    rec = e["to"]
    if not rec:
        return None
    nxt = ev[(ev.event_id > pass_event_id) & (ev.start_frame >= e.end_frame)].head(1)
    if nxt.empty or nxt.iloc[0]["from"] != rec or int(nxt.iloc[0].period) != int(e.period):
        return None
    n = nxt.iloc[0]
    fa, fb = int(e.end_frame), int(n.start_frame)
    if fb - fa < FPS * 0.4:
        return None
    path = m.ball[fa:fb + 1]
    path = path[~np.isnan(path[:, 0])]
    if len(path) < 2:
        return None
    straight = float(np.linalg.norm(path[-1] - path[0]))
    prog = float(_norm_x(m, e.team, int(e.period), path[-1, 0] - path[0, 0]))
    return {"player": rec, "start_clock": m.frame_clock(fa), "end_clock": m.frame_clock(fb),
            "distance_m": _r(straight), "progressive_m": _r(prog),
            "duration_s": _r((fb - fa) / FPS), "ended_with": f"{n.type} {n.subtype}".strip(),
            "next_event_id": int(n.event_id)}


def ball_carries(m: Match, player: str | None = None, team: str | None = None,
                 from_clock: str | None = None, to_clock: str | None = None,
                 min_distance_m: float = 5.0, sort_by: str = "distance", limit: int = 15) -> dict:
    ev = m.events
    w = _window(m, from_clock, to_clock)
    cand = ev[(ev.type == "PASS") & ev["to"].notna() & (ev.end_frame >= w.start) & (ev.end_frame < w.stop)]
    if team:
        cand = cand[cand.team.str.lower() == team.lower()]
    if player:
        p = m.players[m.pidx(player)]
        cand = cand[cand["to"] == p]
    carries = [c for c in (_carry_after(m, int(eid)) for eid in cand.event_id) if c and c["distance_m"] >= min_distance_m]
    key = "progressive_m" if sort_by.startswith("prog") else "distance_m"
    carries.sort(key=lambda c: -c[key])
    total = sum(c["distance_m"] for c in carries)
    return {"count": len(carries), "total_distance_m": _r(total), "sorted_by": key,
            "carries": carries[:limit],
            "method": "a carry = ball movement between receiving a pass and the receiver's next action"}


# ---------------------------------------------------------------- physical / runs

def _physical(m: Match, i: int, sl: slice) -> dict:
    p = m.pos[sl, i]
    v = m.vel[sl, i]
    per = m.period[sl]
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    step[(np.diff(per) != 0) | (step > 1.0)] = np.nan       # period breaks / glitches
    sp = np.linalg.norm(v, axis=1)
    fast = np.nan_to_num(sp) >= SPRINT_MS
    # sprints = runs of >= 1 s above threshold
    sprints, run = 0, 0
    for x in fast:
        run = run + 1 if x else 0
        if run == FPS:
            sprints += 1
    hsr = np.nansum(np.where(np.nan_to_num(sp[1:]) >= HSR_MS, step, 0))
    on = ~np.isnan(p[:, 0])
    # top speed must be held for 0.4 s (filters tracking jitter)
    sus = np.full_like(sp, np.nan)
    if len(sp) > 10:
        from numpy.lib.stride_tricks import sliding_window_view
        sus[:len(sp) - 9] = np.nan_to_num(sliding_window_view(sp, 10)).min(axis=1)
    top_i = int(np.nanargmax(sus)) if np.any(~np.isnan(sus)) and np.nanmax(sus) > 0 else None
    mins = on.sum() / FPS / 60
    dist = np.nansum(step)
    return {"minutes_on_pitch": _r(mins, 1), "distance_km": _r(dist / 1000, 2),
            "metres_per_minute": _r(dist / mins if mins else 0, 0),
            "top_speed_kmh": _r(sus[top_i] * 3.6) if top_i is not None else None,
            "_top_frame": (sl.start or 0) + top_i if top_i is not None else None,
            "sprints": sprints, "high_speed_running_m": _r(hsr, 0)}


def player_physical(m: Match, player: str, from_clock: str | None = None, to_clock: str | None = None) -> dict:
    i = m.pidx(player)
    sl = _window(m, from_clock, to_clock)
    out = _physical(m, i, sl)
    tf = out.pop("_top_frame")
    out["top_speed_at"] = m.frame_clock(tf) if tf is not None else None
    # in / out of possession split
    tm = 1 if m.team_of[m.players[i]] == "Home" else 2
    p = m.pos[sl, i]; poss = m.possession[sl]
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    step[step > 1.0] = np.nan
    out["distance_in_possession_km"] = _r(np.nansum(step[poss[1:] == tm]) / 1000, 2)
    out["distance_out_of_possession_km"] = _r(np.nansum(step[(poss[1:] != tm) & (poss[1:] > 0)]) / 1000, 2)
    out["player"] = _label(m, i)
    out["window"] = [m.frame_clock(sl.start), m.frame_clock(sl.stop - 1)]
    out["thresholds"] = {"sprint_kmh": SPRINT_MS * 3.6, "high_speed_kmh": HSR_MS * 3.6}
    return out


def off_ball_runs(m: Match, player: str | None = None, team: str | None = None,
                  from_clock: str | None = None, to_clock: str | None = None,
                  min_speed_kmh: float = 19.8, min_duration_s: float = 1.5, limit: int = 15) -> dict:
    sl = _window(m, from_clock, to_clock)
    if player:
        idx = [m.pidx(player)]
    else:
        idx = m.players_of(team.capitalize()) if team else list(range(len(m.players)))
    thr = min_speed_kmh / 3.6
    passes = m.events[m.events.type == "PASS"]
    runs = []
    for i in idx:
        tm = m.team_of[m.players[i]]
        code = 1 if tm == "Home" else 2
        sp = np.nan_to_num(np.linalg.norm(m.vel[sl, i], axis=1))
        d_ball = np.linalg.norm(m.pos[sl, i] - m.ball[sl], axis=1)
        ok = (sp >= thr) & (m.possession[sl] == code) & (np.nan_to_num(d_ball, nan=99) > 3)
        # contiguous segments
        edges = np.diff(np.concatenate([[0], ok.astype(int), [0]]))
        for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
            if b - a < min_duration_s * FPS:
                continue
            fa, fb = sl.start + a, sl.start + b - 1
            per = int(m.period[fa])
            d = m.pos[fb, i] - m.pos[fa, i]
            dist = float(np.linalg.norm(d))
            fwd = float(_norm_x(m, tm, per, d[0]))
            got = passes[(passes["to"] == m.players[i]) & (passes.end_frame >= fa) & (passes.end_frame <= fb + 2 * FPS)]
            kind = "forward" if fwd > 0.6 * dist else ("backward/recovery" if fwd < -0.6 * dist else "lateral/diagonal")
            runs.append({"player": m.players[i], "team": tm,
                         "start_clock": m.frame_clock(fa), "duration_s": _r((fb - fa) / FPS),
                         "distance_m": _r(dist), "forward_m": _r(fwd), "direction": kind,
                         "max_speed_kmh": _r(sp[a:b].max() * 3.6),
                         "received_ball": not got.empty,
                         "pass_event_id": int(got.iloc[0].event_id) if not got.empty else None})
    runs.sort(key=lambda r: -r["distance_m"])
    n = len(runs)
    rec = sum(r["received_ball"] for r in runs)
    by_player = {}
    for r in runs:
        by_player[r["player"]] = by_player.get(r["player"], 0) + 1
    return {"total_runs": n, "runs_found_by_a_pass": rec,
            "pct_rewarded_with_ball": _r(100 * rec / n if n else 0, 0),
            "runs_per_player": dict(sorted(by_player.items(), key=lambda kv: -kv[1])),
            "longest_runs": runs[:limit],
            "definition": f"off-ball = team in possession, player >3 m from ball, >= {min_speed_kmh} km/h for >= {min_duration_s}s"}


# ---------------------------------------------------------------- team level

def team_shape(m: Match, team: str, from_clock: str | None = None, to_clock: str | None = None) -> dict:
    team = team.capitalize()
    sl = _window(m, from_clock, to_clock)
    code = 1 if team == "Home" else 2
    res = {"with_ball": [], "without_ball": []}
    for f in range(sl.start, sl.stop, 10):
        if m.possession[f] == 0:
            continue
        s = _shape(m, f, team)
        if s:
            res["with_ball" if m.possession[f] == code else "without_ball"].append(s)
    out = {"team": team, "window": [m.frame_clock(sl.start), m.frame_clock(sl.stop - 1)]}
    for k, lst in res.items():
        if lst:
            out[k] = {key: _r(np.mean([x[key] for x in lst])) for key in lst[0]}
            out[k]["samples"] = len(lst)
    return out


def pressing(m: Match, team: str, from_clock: str | None = None, to_clock: str | None = None) -> dict:
    """PPDA + how quickly the team presses the opposition ball carrier."""
    team = team.capitalize()
    opp = "Away" if team == "Home" else "Home"
    sl = _window(m, from_clock, to_clock)
    ev = m.events[(m.events.start_frame >= sl.start) & (m.events.start_frame < sl.stop)]
    # opponent passes in their own 60% of the pitch
    def opp_zone(r):
        return _norm_x(m, opp, int(r.period), r.start_x) < 0.1 * PITCH_L
    opp_passes = ev[(ev.team == opp) & (ev.type == "PASS")]
    n_pass = int(sum(opp_zone(r) for r in opp_passes.itertuples()))
    # tackles/duels won, interceptions/thefts, and fouls committed (= opponent FAULT RECEIVED)
    won = (ev.team == team) & (ev.type == "CHALLENGE") & ev.subtype.str.contains("WON")
    intercept = (ev.team == team) & (ev.type == "RECOVERY") & ev.subtype.str.contains("INTERCEPTION|THEFT")
    fouls = (ev.team == opp) & (ev.type == "FAULT RECEIVED")
    def_actions = ev[won | intercept | fouls]
    n_def = int(sum(_norm_x(m, team, int(r.period), r.start_x) > -0.1 * PITCH_L
                    for r in def_actions.itertuples() if not np.isnan(r.start_x)))
    # pressure on opposition carrier
    code_opp = 2 if team == "Home" else 1
    dists = []
    mine = m.players_of(team)
    for f in range(sl.start, sl.stop, 5):
        if m.possession[f] != code_opp:
            continue
        c = _carrier(m, f)
        if c is None or m.team_of[m.players[c]] != opp:
            continue
        d = np.linalg.norm(m.pos[f, mine] - m.pos[f, c], axis=1)
        if np.any(~np.isnan(d)):
            dists.append(np.nanmin(d))
    dists = np.array(dists)
    return {"team": team, "window": [m.frame_clock(sl.start), m.frame_clock(sl.stop - 1)],
            "ppda": _r(n_pass / n_def if n_def else float("nan"), 1),
            "ppda_note": "opponent passes allowed per defensive action in the press zone (lower = more intense)",
            "avg_distance_to_opponent_ball_carrier_m": _r(dists.mean() if len(dists) else float("nan")),
            "pct_time_carrier_pressured_within_3m": _r(100 * (dists < 3).mean() if len(dists) else 0, 0)}


def distance_between(m: Match, player_a: str, player_b: str, clock: str | None = None,
                     from_clock: str | None = None, to_clock: str | None = None) -> dict:
    a, b = m.pidx(player_a), m.pidx(player_b)
    if clock:
        f = m.frame_at_clock(clock)
        return {"clock": m.frame_clock(f), "distance_m": _r(np.linalg.norm(m.pos[f, a] - m.pos[f, b]))}
    sl = _window(m, from_clock, to_clock)
    d = np.linalg.norm(m.pos[sl, a] - m.pos[sl, b], axis=1)
    if np.all(np.isnan(d)):
        return {"note": "the two players were never on the pitch together in this window"}
    return {"avg_m": _r(np.nanmean(d)), "min_m": _r(np.nanmin(d)),
            "closest_at": m.frame_clock(sl.start + int(np.nanargmin(d))),
            "max_m": _r(np.nanmax(d))}

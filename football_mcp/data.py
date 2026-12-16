"""Loads Metrica-format match data (event log + 25 fps tracking) into numpy arrays.

Coordinates are converted to metres on a 105 x 68 pitch, origin at the centre spot,
x to the right, y upwards.  Every frame is also stored "attack-normalised" per team so
that analysis can always assume a team attacks towards +x.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

PITCH_L, PITCH_W = 105.0, 68.0
FPS = 25
DATA_DIR = Path(os.environ.get("FOOTBALL_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
CACHE_DIR = Path(os.environ.get("FOOTBALL_CACHE_DIR", DATA_DIR / ".cache"))

# Possession-carrying event types (the team that performs them has the ball)
POSSESSION_TYPES = {"PASS", "SHOT", "SET PIECE", "RECOVERY", "BALL LOST", "BALL OUT"}


def _norm_player(p) -> str | None:
    if not isinstance(p, str) or not p.strip():
        return None
    return re.sub(r"\s+", "", p.strip())


@dataclass
class Match:
    match_id: str
    title: str
    events: pd.DataFrame                 # one row per event, metres + match clock
    players: list[str]                   # column order of `pos`
    team_of: dict[str, str]              # player -> "Home"/"Away"
    jersey: dict[str, str]
    period: np.ndarray                   # (F,)
    time_s: np.ndarray                   # (F,) seconds since kick-off of the data
    pos: np.ndarray                      # (F, P, 2) metres, NaN when off the pitch
    vel: np.ndarray                      # (F, P, 2) m/s (smoothed)
    ball: np.ndarray                     # (F, 2) metres
    possession: np.ndarray               # (F,) 0 none, 1 Home, 2 Away
    attack_dir: dict[tuple[str, int], int] = field(default_factory=dict)  # (team, period) -> +1/-1
    period_start: dict[int, float] = field(default_factory=dict)

    # ------------------------------------------------------------------ clock helpers
    def clock(self, t: float, period: int) -> str:
        base = 0 if period == 1 else 45 * 60
        s = base + max(0.0, t - self.period_start[period])
        return f"{int(s // 60):02d}:{int(s % 60):02d}"

    def frame_at_clock(self, clock: str) -> int:
        """'67:12' (match clock) -> frame index."""
        m = re.fullmatch(r"\s*(\d+)\s*[:']\s*(\d{1,2})\s*", clock) or re.fullmatch(r"\s*(\d+)\s*", clock)
        if not m:
            raise ValueError(f"Can't parse match clock '{clock}' (use MM:SS, e.g. 67:12)")
        mins = int(m.group(1)); secs = int(m.group(2)) if m.lastindex == 2 else 0
        total = mins * 60 + secs
        period = 1 if total < 45 * 60 else 2
        t = self.period_start[period] + (total - (0 if period == 1 else 45 * 60))
        idx = np.where(self.period == period)[0]
        return int(idx[np.argmin(np.abs(self.time_s[idx] - t))])

    def frame_clock(self, f: int) -> str:
        return self.clock(float(self.time_s[f]), int(self.period[f]))

    def players_of(self, team: str) -> list[int]:
        return [i for i, p in enumerate(self.players) if self.team_of[p] == team]

    def pidx(self, player: str) -> int:
        key = _norm_player(player) or ""
        for cand in (key, f"Player{key}"):
            if cand in self.players:
                return self.players.index(cand)
        # allow "Home #9" / jersey lookups
        m = re.fullmatch(r"(home|away)\s*#?(\d+)", key, re.I)
        if m:
            team = m.group(1).capitalize()
            for p in self.players:
                if self.team_of[p] == team and self.jersey[p] == m.group(2):
                    return self.players.index(p)
        raise ValueError(f"Unknown player '{player}'. Known: {', '.join(self.players)}")

    def attack(self, team: str, period: int) -> int:
        return self.attack_dir[(team, period)]


# ---------------------------------------------------------------------- loading

def _to_m(x, y):
    return x * PITCH_L - PITCH_L / 2, -(y * PITCH_W - PITCH_W / 2)


def _read_tracking(path: Path):
    with open(path) as fh:
        fh.readline()
        jerseys = fh.readline().strip().split(",")
        header = fh.readline().strip().split(",")
    names, js = [], []
    for i, h in enumerate(header):
        if h.startswith("Player"):
            names.append(h)
            js.append(jerseys[i])
    df = pd.read_csv(path, skiprows=3, header=None)
    period = df.iloc[:, 0].to_numpy(int)
    frame = df.iloc[:, 1].to_numpy(int)
    t = df.iloc[:, 2].to_numpy(float)
    xy = df.iloc[:, 3:3 + 2 * len(names)].to_numpy(float).reshape(len(df), len(names), 2)
    ball = df.iloc[:, 3 + 2 * len(names):5 + 2 * len(names)].to_numpy(float)
    return names, js, period, frame, t, xy, ball


def _smooth_velocity(pos: np.ndarray, period: np.ndarray, win: int = 11) -> np.ndarray:
    vel = np.full_like(pos, np.nan)
    k = np.ones(win) / win
    for per in np.unique(period):
        sl = np.where(period == per)[0]
        p = pos[sl]
        v = np.gradient(p, axis=0) * FPS
        # moving-average smoothing along time, NaN-aware
        flat = v.reshape(len(sl), -1)
        good = ~np.isnan(flat)
        num = np.apply_along_axis(lambda c: np.convolve(np.nan_to_num(c), k, "same"), 0, flat)
        den = np.apply_along_axis(lambda c: np.convolve(c.astype(float), k, "same"), 0, good)
        with np.errstate(invalid="ignore", divide="ignore"):
            sm = np.where(den > 0.5, num / den, np.nan)
        sm = sm.reshape(v.shape)
        speed = np.linalg.norm(sm, axis=-1)
        sm[speed > 11.0] = np.nan          # physically implausible spikes
        vel[sl] = sm
    return vel


def discover_matches() -> dict[str, Path]:
    out = {}
    for d in sorted(DATA_DIR.rglob("Sample_Game_*")):
        if d.is_dir() and list(d.glob("*RawEventsData.csv")):
            out[d.name.replace("Sample_Game_", "game")] = d
    return out


@lru_cache(maxsize=4)
def load_match(match_id: str) -> Match:
    matches = discover_matches()
    if match_id not in matches:
        raise ValueError(f"Unknown match '{match_id}'. Available: {', '.join(matches) or 'none'}")
    d = matches[match_id]
    ev_path = next(d.glob("*RawEventsData.csv"))
    home_path = next(d.glob("*Home_Team.csv"))
    away_path = next(d.glob("*Away_Team.csv"))

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"{match_id}.npz"
    if cache.exists() and cache.stat().st_mtime > max(p.stat().st_mtime for p in (home_path, away_path)):
        z = np.load(cache, allow_pickle=True)
        players, js, team = list(z["players"]), list(z["jersey"]), list(z["team"])
        period, t, pos, vel, ball = z["period"], z["time_s"], z["pos"], z["vel"], z["ball"]
    else:
        hn, hj, period, _, t, hxy, ball = _read_tracking(home_path)
        an, aj, period2, _, _, axy, _ = _read_tracking(away_path)
        n = min(len(period), len(period2))
        period, t, ball = period[:n], t[:n], ball[:n]
        xy = np.concatenate([hxy[:n], axy[:n]], axis=1)
        players = hn + an
        js = hj + aj
        team = ["Home"] * len(hn) + ["Away"] * len(an)
        X, Y = _to_m(xy[..., 0], xy[..., 1])
        pos = np.stack([X, Y], -1).astype(np.float32)
        bx, by = _to_m(ball[:, 0], ball[:, 1])
        ball = np.stack([bx, by], -1).astype(np.float32)
        vel = _smooth_velocity(pos, period).astype(np.float32)
        np.savez(cache, players=players, jersey=js, team=team, period=period, time_s=t,
                 pos=pos, vel=vel, ball=ball)

    team_of = dict(zip(players, team))
    jersey = dict(zip(players, js))

    # ---- events
    ev = pd.read_csv(ev_path)
    ev.columns = ["team", "type", "subtype", "period", "start_frame", "start_s", "end_frame", "end_s",
                  "from", "to", "start_x", "start_y", "end_x", "end_y"]
    ev["from"] = ev["from"].map(_norm_player)
    ev["to"] = ev["to"].map(_norm_player)
    for c in ("from", "to"):
        ev[c] = pd.Series([v if isinstance(v, str) else None for v in ev[c]], dtype=object)
    sx, sy = _to_m(ev.start_x, ev.start_y)
    ex, ey = _to_m(ev.end_x, ev.end_y)
    ev["start_x"], ev["start_y"], ev["end_x"], ev["end_y"] = sx.round(1), sy.round(1), ex.round(1), ey.round(1)
    ev["subtype"] = ev["subtype"].fillna("")
    ev.insert(0, "event_id", range(len(ev)))
    ev["start_frame"] = (ev.start_frame - 1).clip(lower=0, upper=len(period) - 1).astype(int)
    ev["end_frame"] = np.where(ev.end_frame > 0, ev.end_frame - 1, ev.start_frame).clip(0, len(period) - 1).astype(int)

    period_start = {p: float(t[period == p].min()) for p in np.unique(period)}

    # attacking direction: goalkeeper (most extreme mean x) sits in own half
    attack_dir = {}
    for per in np.unique(period):
        m = period == per
        for tm in ("Home", "Away"):
            idx = [i for i, p in enumerate(players) if team_of[p] == tm]
            with np.errstate(all='ignore'):
                import warnings; warnings.simplefilter('ignore')
                mean_x = np.nanmean(pos[m][:, idx, 0], axis=0)
            mean_x = np.where(np.isnan(mean_x), 0, mean_x)
            gk = idx[int(np.nanargmax(np.abs(mean_x)))]
            attack_dir[(tm, int(per))] = -1 if np.nanmean(pos[m][:, gk, 0]) > 0 else 1

    # ---- possession per frame (forward-filled from possession events)
    poss = np.zeros(len(period), np.int8)
    pe = ev[ev.type.isin(POSSESSION_TYPES)].sort_values("start_frame")
    marks = pe.start_frame.to_numpy()
    teams = np.where(pe.team.to_numpy() == "Home", 1, 2)
    if len(marks):
        idx = np.searchsorted(marks, np.arange(len(period)), side="right") - 1
        poss = np.where(idx >= 0, teams[np.clip(idx, 0, None)], 0).astype(np.int8)
        # dead ball after BALL OUT until next restart
        for _, r in ev[ev.type == "BALL OUT"].iterrows():
            nxt = marks[marks > r.end_frame]
            if len(nxt):
                poss[r.end_frame:nxt[0]] = 0

    m = Match(match_id, "", ev, players, team_of, jersey, period, t, pos, vel, ball, poss,
              attack_dir, period_start)
    ev["clock"] = [m.clock(s, int(p)) for s, p in zip(ev.start_s, ev.period)]
    goals = ev[(ev.type == "SHOT") & ev.subtype.str.contains("GOAL")]
    hg, ag = int((goals.team == "Home").sum()), int((goals.team == "Away").sum())
    m.title = f"Home {hg}-{ag} Away ({match_id}, Metrica sample data)"
    return m

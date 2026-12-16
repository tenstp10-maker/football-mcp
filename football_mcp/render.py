"""Draws a 2D tactical frame of any moment (players, ball, velocity arrows, trails)."""
from __future__ import annotations

import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, Rectangle

from .data import FPS, PITCH_L, PITCH_W, Match

BG, LINE = "#0b1a24", "#3d6b7d"
HOME, AWAY, BALL, HILITE = "#e8eef2", "#f07a32", "#ffe14d", "#35e0b0"


def _pitch(ax):
    ax.set_facecolor(BG)
    L, W = PITCH_L / 2, PITCH_W / 2
    kw = dict(color=LINE, lw=1.2, fill=False)
    ax.add_patch(Rectangle((-L, -W), PITCH_L, PITCH_W, **kw))
    ax.plot([0, 0], [-W, W], color=LINE, lw=1.2)
    ax.add_patch(Circle((0, 0), 9.15, **kw))
    for s in (-1, 1):
        ax.add_patch(Rectangle((s * L - (16.5 if s > 0 else 0), -20.16), 16.5, 40.32, **kw))
        ax.add_patch(Rectangle((s * L - (5.5 if s > 0 else 0), -9.16), 5.5, 18.32, **kw))
        ax.add_patch(Arc((s * (L - 11), 0), 18.3, 18.3, theta1=(127 if s > 0 else -53), theta2=(233 if s > 0 else 53), color=LINE, lw=1.2))
        ax.plot([s * L, s * L], [-3.66, 3.66], color="white", lw=3)
    ax.set_xlim(-L - 3, L + 3); ax.set_ylim(-W - 3, W + 3)
    ax.set_aspect("equal"); ax.axis("off")


def render_moment(m: Match, frame: int, highlight: str | None = None, trail_s: float = 3.0,
                  caption: str | None = None) -> bytes:
    fig, ax = plt.subplots(figsize=(11, 7.6), dpi=110)
    fig.patch.set_facecolor(BG)
    _pitch(ax)
    hi = m.pidx(highlight) if highlight else None
    t0 = max(0, frame - int(trail_s * FPS))
    for i, p in enumerate(m.players):
        x, y = m.pos[frame, i]
        if np.isnan(x):
            continue
        c = HOME if m.team_of[p] == "Home" else AWAY
        tr = m.pos[t0:frame + 1, i]
        ax.plot(tr[:, 0], tr[:, 1], color=c, alpha=0.35, lw=1.4)
        vx, vy = np.nan_to_num(m.vel[frame, i])
        ax.arrow(x, y, vx * 0.7, vy * 0.7, color=c, alpha=0.7, width=0.12, head_width=0.8, length_includes_head=True)
        ring = HILITE if i == hi else c
        ax.scatter([x], [y], s=230, color=c, edgecolors=ring, linewidths=3 if i == hi else 1, zorder=5)
        ax.text(x, y, m.jersey[p], ha="center", va="center", fontsize=7.5, fontweight="bold",
                color="#111" if m.team_of[p] == "Home" else "white", zorder=6)
        if i == hi:
            sp = np.linalg.norm(np.nan_to_num(m.vel[frame, i])) * 3.6
            lx = float(np.clip(x, -PITCH_L / 2 + 9, PITCH_L / 2 - 9))
            ax.text(lx, y + 2.8, f"{p}  {sp:.0f} km/h", ha="center", color=HILITE, fontsize=10, fontweight="bold", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.3", fc=BG, ec=HILITE))
    bt = m.ball[t0:frame + 1]
    ax.plot(bt[:, 0], bt[:, 1], color=BALL, lw=1.2, alpha=0.6, ls="--")
    if not np.isnan(m.ball[frame, 0]):
        ax.scatter(*m.ball[frame], s=70, color=BALL, edgecolors="black", zorder=8)
    poss = {0: "dead ball", 1: "Home in possession", 2: "Away in possession"}[int(m.possession[frame])]
    ax.text(-PITCH_L / 2, PITCH_W / 2 + 1.2, f"{m.title}", color="#9fc3d1", fontsize=10, va="bottom")
    ax.text(PITCH_L / 2, PITCH_W / 2 + 1.2, f"{m.frame_clock(frame)}  ·  {poss}", color="white",
            fontsize=12, ha="right", va="bottom", fontweight="bold")
    if caption:
        ax.text(0, -PITCH_W / 2 - 2.2, caption, color="#cfe3ea", fontsize=10, ha="center", va="top")
    ax.text(-PITCH_L / 2, -PITCH_W / 2 - 2.2, "● Home   ", color=HOME, fontsize=9, va="top")
    ax.text(-PITCH_L / 2 + 9, -PITCH_W / 2 - 2.2, "● Away", color=AWAY, fontsize=9, va="top")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()

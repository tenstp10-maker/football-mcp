"""Football MCP server: lets any MCP-capable AI 'watch' a match through synced
tracking (25 fps, every player + ball) and event data.

Run:  python -m football_mcp.server          (stdio, for Claude Desktop / Cursor / etc.)
      python -m football_mcp.server --http   (streamable HTTP on :8000/mcp)
"""
from __future__ import annotations

import os
import sys

try:                                   # MCP Python SDK v2
    from mcp.server.mcpserver import Image, MCPServer as _Server
    _V2 = True
except ImportError:                    # MCP Python SDK v1
    from mcp.server.fastmcp import FastMCP as _Server, Image
    _V2 = False

from . import analysis as A
from .data import discover_matches, load_match
from .render import render_moment

mcp = _Server(
    "football-match-data",
    instructions=(
        "Tools for answering football questions from synced tracking + event data. "
        "Start with list_matches, then match_summary to learn the score, goals and player ids. "
        "Times are match clock 'MM:SS' (second half starts at 45:00). Coordinates are metres with the "
        "centre spot at (0,0) on a 105x68 pitch; check attacking_direction before saying 'left/right'. "
        "Use find_events to locate moments, then moment / event_detail / show_moment to look at them. "
        "Players are anonymised (Player1..Player28) in the sample data."
    ),
)


@mcp.tool()
def list_matches() -> dict:
    """List the matches available to analyse."""
    out = []
    for mid in discover_matches():
        m = load_match(mid)
        out.append({"match_id": mid, "title": m.title, "frames": len(m.period), "events": len(m.events)})
    return {"matches": out}


@mcp.tool()
def match_summary(match_id: str) -> dict:
    """Score, goals (with event ids), team possession/shots/passes/distance and every player's
    minutes, passes, pass accuracy, shots, goals, distance covered, top speed and sprints."""
    return A.match_summary(load_match(match_id))


@mcp.tool()
def find_events(match_id: str, type: str | None = None, player: str | None = None, team: str | None = None,
                subtype_contains: str | None = None, from_clock: str | None = None,
                to_clock: str | None = None, limit: int = 30) -> dict:
    """Search the event log. type: PASS, SHOT, SET PIECE, RECOVERY, BALL LOST, CHALLENGE, BALL OUT,
    FAULT RECEIVED, CARD. subtype_contains e.g. 'GOAL', 'CROSS', 'CORNER', 'TACKLE', 'HEAD'.
    team: Home/Away. Clock filters are 'MM:SS'. Returns event_ids for deeper tools."""
    return A.find_events(load_match(match_id), type, player, team, subtype_contains, from_clock, to_clock, limit)


@mcp.tool()
def moment(match_id: str, clock: str | None = None, event_id: int | None = None,
           focus_player: str | None = None) -> dict:
    """Freeze a single moment (by clock 'MM:SS' or event_id): every player's position, speed and
    nearest opponent, the ball, who has it, both teams' shape (defensive line height, width, length),
    and the ball carrier's passing options (open / lane clear / forward metres).
    focus_player adds that player's distance to ball and closest players."""
    return A.moment(load_match(match_id), clock, event_id, focus_player)


@mcp.tool()
def event_detail(match_id: str, event_id: int) -> dict:
    """Deep dive on one event. Passes: length, progress, opponents bypassed, line-breaking, pressure on
    passer, receiver's space, plus the receiver's ensuing ball carry. Shots: distance, angle, defenders
    in the shooting triangle, goalkeeper position, simple xG."""
    return A.event_detail(load_match(match_id), event_id)


@mcp.tool()
def ball_carries(match_id: str, player: str | None = None, team: str | None = None,
                 from_clock: str | None = None, to_clock: str | None = None,
                 min_distance_m: float = 5.0, sort_by: str = "distance", limit: int = 15) -> dict:
    """Ball carries measured from tracking (receive -> next action). sort_by 'distance' or 'progressive'."""
    return A.ball_carries(load_match(match_id), player, team, from_clock, to_clock, min_distance_m, sort_by, limit)


@mcp.tool()
def player_physical(match_id: str, player: str, from_clock: str | None = None, to_clock: str | None = None) -> dict:
    """Distance covered, metres/minute, top speed (and when), sprints, high-speed running, and the
    in- vs out-of-possession split for a player, optionally within a clock window."""
    return A.player_physical(load_match(match_id), player, from_clock, to_clock)


@mcp.tool()
def off_ball_runs(match_id: str, player: str | None = None, team: str | None = None,
                  from_clock: str | None = None, to_clock: str | None = None,
                  min_speed_kmh: float = 19.8, min_duration_s: float = 1.5, limit: int = 15) -> dict:
    """Detect off-ball runs (team has the ball, player away from it, running fast) and whether a
    teammate actually found the runner with a pass - the stuff event data alone can't see."""
    return A.off_ball_runs(load_match(match_id), player, team, from_clock, to_clock, min_speed_kmh, min_duration_s, limit)


@mcp.tool()
def team_shape(match_id: str, team: str, from_clock: str | None = None, to_clock: str | None = None) -> dict:
    """Average defensive-line height, team length, width and area, split with/without the ball."""
    return A.team_shape(load_match(match_id), team, from_clock, to_clock)


@mcp.tool()
def pressing(match_id: str, team: str, from_clock: str | None = None, to_clock: str | None = None) -> dict:
    """Pressing intensity: PPDA and how tightly the team closes down the opposition ball carrier."""
    return A.pressing(load_match(match_id), team, from_clock, to_clock)


@mcp.tool()
def distance_between(match_id: str, player_a: str, player_b: str, clock: str | None = None,
                     from_clock: str | None = None, to_clock: str | None = None) -> dict:
    """Distance between two players at a moment, or avg/min/max over a window (e.g. marking)."""
    return A.distance_between(load_match(match_id), player_a, player_b, clock, from_clock, to_clock)


@mcp.tool()
def show_moment(match_id: str, clock: str | None = None, event_id: int | None = None,
                highlight_player: str | None = None, trail_seconds: float = 3.0) -> Image:
    """Render the moment as a tactical image: players with jersey numbers, movement trails,
    velocity arrows, the ball's path, optional highlighted player with live speed."""
    m = load_match(match_id)
    if event_id is not None:
        e = m.events.iloc[int(event_id)]
        f = int(e.start_frame)
        cap = f"{e.team} {e.type} {e.subtype} - {e['from'] or ''}{' -> ' + e['to'] if e['to'] else ''}".replace("  ", " ")
        highlight_player = highlight_player or e["from"]
    elif clock:
        f, cap = m.frame_at_clock(clock), None
    else:
        raise ValueError("Give a clock (MM:SS) or an event_id")
    return Image(data=render_moment(m, f, highlight_player, trail_seconds, cap), format="png")


def main():
    if not discover_matches():          # first run: fetch the free Metrica sample matches
        from .download import main as download
        download()
    if "--http" in sys.argv or os.environ.get("PORT"):
        # Cloud hosts (Render, Railway, Fly...) set PORT; listen publicly there.
        host = os.environ.get("HOST", "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1")
        port = int(os.environ.get("PORT", 8000))
        if _V2:
            mcp.run(transport="streamable-http", host=host, port=port, stateless_http=True)
        else:
            mcp.settings.host, mcp.settings.port, mcp.settings.stateless_http = host, port, True
            mcp.run(transport="streamable-http")
    else:
        mcp.run()


if __name__ == "__main__":
    main()

# football-mcp — let an AI "watch" a football match

An open take on the AIstats demo ("GPT-6.3 Astra can now watch football… our MCP for fans is coming soon").
This MCP server gives any MCP-capable assistant (Claude, ChatGPT, Cursor, etc.) **synced tracking + event data**:
every player and the ball at 25 frames per second, plus the full event log. So it can answer
questions a normal stats app can't, like:

- "How far did the scorer carry the ball before the second goal, and who was pressing him?"
- "Which Home runs off the ball never got a pass?"
- "Show me the moment of the 57th-minute goal. Who was open?"
- "How high was Away's defensive line with and without the ball?"
- "Who hit the highest top speed, and when?"
- "How tightly did Player22 mark Player9 between 60:00 and 65:00?"

It ships with two full matches of **Metrica Sports' free sample data** (anonymised players, ~145k frames each),
which are downloaded automatically the first time it runs.

## Matchview 3D: the 3D replay viewer

`viewer/` is a 3D replay app like the one in the tweet. It shows a virtual pitch built from the tracking data, with broadcast, tactical,
follow-player and free cameras, an event log, a timeline with event ticks, and live ball-carry and speed callouts.
You can load a match video from your device and sync it, and then the video drives the 3D world.

```bash
python -m football_mcp.export_clips     # rebuild viewer/clips.json (goals + a counterattack)
cd viewer && python -m http.server 8080 # open http://localhost:8080
```

The 3D world needs **tracking data**. A video alone has no player coordinates. For other leagues, you'd need a tracking feed
(for example from a licensed provider), or a computer-vision pipeline that pulls player positions out of video you have the rights to.

## Use it on your phone (host it online, free)

1. **Deploy to Render.** Sign in at [render.com](https://render.com) with GitHub, then tap **New → Blueprint**,
   pick this repo, and tap **Apply**. Render reads `render.yaml` and builds the `Dockerfile`; the first build takes ~5 minutes.
2. **Copy your URL.** It looks like `https://football-mcp-xxxx.onrender.com`. Your MCP endpoint is that address plus `/mcp`.
3. **Add it to Claude.** In Claude (web is easiest): Settings → Connectors → **Add custom connector**, name it
   "Football", paste `https://football-mcp-xxxx.onrender.com/mcp`, no authentication. It syncs to the mobile app.
4. **Ask away** from your phone: *"Using Football, who ran the furthest in game2 and show me the winning goal."*

Free Render services go to sleep after ~15 minutes idle, so the first question after a break can take ~1 minute.
Any Docker host works the same way (Railway, Fly.io, Google Cloud Run): it listens on `$PORT` at `/mcp`.

The server is read-only and only serves the public sample data, so it has no login. Don't put private data behind it
without adding authentication.

## Install locally

```bash
cd football-mcp
pip install -e .            # needs Python 3.10+; works with MCP SDK v1 or v2
football-mcp-download       # optional: the server fetches the data itself on first run (~120 MB)
```

## Connect it to your AI

**Claude Desktop**: Settings → Developer → Edit config, then add:

```json
{
  "mcpServers": {
    "football": {
      "command": "python",
      "args": ["-m", "football_mcp.server"],
      "cwd": "/full/path/to/football-mcp"
    }
  }
}
```

(Use the full path to your Python if `python` isn't the one you installed into.)

**Claude Code**: `claude mcp add football -- python -m football_mcp.server` (run from this folder)

**HTTP clients** (ChatGPT connectors, remote agents): `python -m football_mcp.server --http`
serves streamable HTTP at `http://127.0.0.1:8000/mcp`. Put it behind an HTTPS tunnel to reach it remotely.

## Tools

| Tool | What it answers |
|---|---|
| `list_matches` | What's loaded |
| `match_summary` | Score, goals (with event ids), possession, and per-player passes, accuracy, shots, km, top speed, sprints |
| `find_events` | Search the event log by type, subtype, player, team or clock window |
| `moment` | Freeze-frame: every position and speed, ball carrier, both teams' shape, which passing options were open |
| `event_detail` | Passes: opponents bypassed, line-breaking, pressure, receiver's space, the carry that followed. Shots: angle, blockers, GK position, simple xG |
| `ball_carries` | Carries measured from tracking (distance, progressive metres) |
| `player_physical` | Distance, m/min, top speed (and when), sprints, high-speed running, split in/out of possession |
| `off_ball_runs` | Fast runs without the ball, and whether a teammate found the runner |
| `team_shape` | Defensive-line height, length, width, area, with and without the ball |
| `pressing` | PPDA plus how tightly the opposition ball carrier was closed down |
| `distance_between` | Distance between two players at a moment or over a window |
| `show_moment` | Returns a tactical image: trails, velocity arrows, ball path, highlighted player with live speed |

Conventions: match clock `MM:SS` (second half starts at `45:00`); metres with the centre spot at (0,0) on a 105×68 pitch.

## Use your own data

Drop any folder in Metrica's CSV format (`*_RawEventsData.csv`, `*_RawTrackingData_Home_Team.csv`,
`*_RawTrackingData_Away_Team.csv`) into `data/` with a name like `Sample_Game_N`, or point `FOOTBALL_DATA_DIR` somewhere else.
To support another provider (StatsBomb 360, SkillCorner, Second Spectrum, Opta + tracking), write a loader that fills the `Match` dataclass in
`football_mcp/data.py`. All the analysis runs on those arrays.

## Notes and limits

- Speeds are smoothed, and a top speed only counts if it's held for 0.4 s, which filters out tracking jitter.
- Carries, off-ball runs, possession and xG are heuristics built from the data, not official provider metrics.
- `python test_client.py` starts the server over stdio and runs every tool once, as a smoke test.

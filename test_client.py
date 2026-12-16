"""Spins up the server over stdio and asks it the kind of questions from the tweet."""
import asyncio, base64, json, sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

QUESTIONS = [
    ("list_matches", {}),
    ("match_summary", {"match_id": "game2"}),
    ("find_events", {"match_id": "game1", "type": "SHOT", "subtype_contains": "GOAL"}),
    ("event_detail", {"match_id": "game1", "event_id": 1213}),
    ("moment", {"match_id": "game1", "event_id": 1212, "focus_player": "Player9"}),
    ("ball_carries", {"match_id": "game1", "sort_by": "progressive", "limit": 5}),
    ("player_physical", {"match_id": "game1", "player": "Player9", "from_clock": "45:00"}),
    ("off_ball_runs", {"match_id": "game1", "team": "Home", "limit": 5}),
    ("team_shape", {"match_id": "game1", "team": "Away"}),
    ("pressing", {"match_id": "game1", "team": "Home"}),
    ("distance_between", {"match_id": "game1", "player_a": "Player9", "player_b": "Player22", "from_clock": "60:00", "to_clock": "65:00"}),
    ("show_moment", {"match_id": "game1", "event_id": 1213}),
]

async def main():
    params = StdioServerParameters(command=sys.executable, args=["-W", "ignore", "-m", "football_mcp.server"])
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = await s.list_tools()
            print("TOOLS:", [t.name for t in tools.tools])
            for name, args in QUESTIONS:
                res = await s.call_tool(name, args)
                print(f"\n=== {name} {args}  error={getattr(res, "is_error", getattr(res, "isError", None))}")
                for c in res.content:
                    if c.type == "text":
                        t = c.text
                        print(t[:1500] + (" ..." if len(t) > 1500 else ""))
                    elif c.type == "image":
                        open("sample_moment.png", "wb").write(base64.b64decode(c.data))
                        print("[image saved to sample_moment.png]")

asyncio.run(main())

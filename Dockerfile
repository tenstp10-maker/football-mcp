FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 MPLBACKEND=Agg FOOTBALL_DATA_DIR=/app/data

COPY pyproject.toml README.md ./
COPY football_mcp ./football_mcp
RUN pip install --no-cache-dir .

# Download the free Metrica sample matches and pre-process them at build time,
# so the running server starts fast and stays within ~300 MB of RAM.
RUN python -m football_mcp.download && \
    python -W ignore -c "from football_mcp.data import load_match; [load_match(g) for g in ('game1', 'game2')]"

EXPOSE 8000
ENV PORT=8000
CMD ["python", "-W", "ignore", "-m", "football_mcp.server", "--http"]

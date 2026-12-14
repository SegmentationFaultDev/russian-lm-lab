FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY src ./src
RUN uv sync --locked --no-dev
COPY artifacts ./artifacts
RUN useradd --create-home app && chown -R app:app /app
USER app
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "russian_lm_lab.api:app", "--host", "0.0.0.0", "--port", "8000"]

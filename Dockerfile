FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.10 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/hf \
    NLTK_DATA=/app/nltk_data \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

COPY src/ src/
COPY data/ data/
COPY configs/ configs/
COPY scripts/ scripts/
COPY *.py *.yaml ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

RUN python -c "import nltk; nltk.download('brown'); nltk.download('words')"

ENTRYPOINT ["python"]
CMD ["main.py", "--help"]

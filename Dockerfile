# The Aldau Telegram bot. The model, data and secrets are NOT in the image:
#   docker build -t aldau-bot .
#   docker run --rm --env-file .env -v "$PWD/models:/app/models:ro" -v "$PWD/data:/app/data" aldau-bot
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Libraries first: this layer is rebuilt only when the list changes, not on every code edit.
COPY docker/requirements-bot.txt .
RUN pip install --no-cache-dir -r requirements-bot.txt

# The project itself, without pulling dependencies again.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps .

# Do not run as root. data/ (bot.db, caches) and models/ are mounted at run time.
RUN useradd --create-home aldau && mkdir -p data models && chown aldau data
USER aldau

CMD ["python", "-m", "aldau.bot"]

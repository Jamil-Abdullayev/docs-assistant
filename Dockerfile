FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

ENV ASSISTANT_DB=/data/assistant.db
VOLUME /data
EXPOSE 8000

CMD ["docs-assistant", "serve", "--host", "0.0.0.0", "--port", "8000"]

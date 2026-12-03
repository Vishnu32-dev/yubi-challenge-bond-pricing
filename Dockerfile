FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md SUBMISSION.md Makefile ./
COPY src ./src
COPY tests ./tests
COPY data ./data

EXPOSE 8000

CMD ["python", "-m", "src.cli", "run"]

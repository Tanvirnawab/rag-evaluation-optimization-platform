FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app/src:/app
WORKDIR /app

# A new named volume copies the owner of /models. DeepEval writes a folder into the working directory.
RUN useradd --create-home --uid 1000 app && chown app:app /app && install -d -o app -g app /models

COPY requirements.lock requirements-judges.lock ./
ARG INSTALL_JUDGES=0
RUN if [ "$INSTALL_JUDGES" = "1" ]; then judges="-r requirements-judges.lock"; fi; \
    pip install --no-cache-dir -r requirements.lock $judges

COPY alembic.ini ./
COPY migrations ./migrations
COPY data ./data
COPY src ./src
COPY .streamlit ./.streamlit
COPY ui ./ui

USER app
CMD ["uvicorn", "rageval.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

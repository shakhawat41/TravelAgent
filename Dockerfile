FROM python:3.11-slim

WORKDIR /app

# Install curl for health check
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY travel_planner/ ./travel_planner/
COPY tools/ ./tools/
COPY config.yaml ./
COPY data/ ./data/

EXPOSE 8000

CMD ["uvicorn", "travel_planner.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

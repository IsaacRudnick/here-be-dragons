# Build from the repository root:
#   docker build -f engine/Dockerfile -t here-be-dragons-engine .
#
# The paper files and the density indexes are not copied into the image.
# Mount them, then start the server:
#   docker run --rm -p 8000:8000 ^
#     -v "%CD%\data\artifacts:/app/data/artifacts" ^
#     -v "%CD%\engine\indexes:/app/engine/indexes" ^
#     -v "%CD%\website\data:/app/website/data" ^
#     --env-file engine/.env ^
#     here-be-dragons-engine

FROM python:3.12-slim

WORKDIR /app

COPY data/requirements.txt /tmp/data-requirements.txt
COPY engine/requirements.txt /tmp/engine-requirements.txt
RUN pip install --no-cache-dir -r /tmp/data-requirements.txt -r /tmp/engine-requirements.txt

COPY data /app/data
COPY engine /app/engine
COPY website /app/website

ENV ENGINE_HOST=0.0.0.0
ENV ENGINE_PORT=8000
EXPOSE 8000

CMD ["python", "-m", "engine.server"]

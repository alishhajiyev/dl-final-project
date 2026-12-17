# SectorPilot demo container (CPU only).   docker build -t sectorpilot . && docker run -p 8000:8000 sectorpilot
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MPLCONFIGDIR=/tmp/mpl
RUN pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY src ./src
COPY configs ./configs
COPY checkpoints ./checkpoints
COPY docs/demo_returns.csv ./docs/demo_returns.csv
# The public data is baked into the image so that the demo also works offline.
RUN python -m src.data.prepare --universes ind30
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "src.app.main:app", "--host", "0.0.0.0", "--port", "8000"]

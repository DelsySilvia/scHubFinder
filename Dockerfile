# scHubFinder web app as a container, ready for Hugging Face Spaces (Docker SDK) or any
# server that runs containers.
#   docker build -t schubfinder .
#   docker run -p 7860:7860 schubfinder          # then open http://localhost:7860
# The app starts in public-server mode (SCHUBFINDER_HOSTED=1): no access to the server's own
# files, and data sets above SCHUBFINDER_MAX_CELLS cells are refused. For a private copy on
# your own computer, add:  -e SCHUBFINDER_HOSTED=0 -e SCHUBFINDER_MAX_CELLS=0
FROM python:3.12-slim

# Hugging Face Spaces run the container as user 1000.
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/home/user/.cache/matplotlib \
    NUMBA_CACHE_DIR=/home/user/.cache/numba \
    SCHUBFINDER_HOSTED=1 \
    SCHUBFINDER_MAX_CELLS=40000 \
    PORT=7860
WORKDIR /home/user/app

COPY --chown=user pyproject.toml README.md LICENSE ./
COPY --chown=user src ./src
COPY --chown=user .streamlit ./.streamlit
RUN pip install --no-cache-dir ".[app]"

USER user
EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/_stcore/health')"
CMD ["sh", "-c", "streamlit run src/schubfinder/app.py --server.port ${PORT} --server.address 0.0.0.0 --server.headless true --server.maxUploadSize 2000 --browser.gatherUsageStats false"]

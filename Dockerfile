# Must satisfy `requires-python` in pyproject.toml; CI builds this image so the
# two cannot drift apart again.
FROM python:3.12-slim

# Avoid interactive prompts and .pyc noise; unbuffered logs for containers.
#
# PYTHONPATH pins /app ahead of site-packages. The image contains the source
# tree *and* an installed copy of the package; the knowledge-base path is
# resolved relative to the package location, so without this the faq-* console
# scripts (whose sys.path starts at the bin directory, not the working
# directory) would import the installed copy and look for data/ inside
# site-packages, where it does not exist.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

# The distribution covers both `app` and `scripts`, and declares the faq-*
# console entry points against `scripts.*`. Both packages must therefore be
# present before `pip install .`; installing earlier would publish entry points
# whose modules are missing from the wheel.
COPY pyproject.toml README.md ./
COPY app ./app
COPY scripts ./scripts
RUN pip install --upgrade pip && pip install .

# Runtime data, copied after the install so knowledge-base edits do not
# invalidate the dependency layer.
COPY data ./data

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
WORKDIR /opt/frip
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --timeout 45 --retries 6 --upgrade "pip>=25.2" \
    && python -m pip install --timeout 45 --retries 6 --resume-retries 8 --prefer-binary -r requirements.txt
COPY pyproject.toml README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install --no-deps .
COPY dashboards ./dashboards
COPY .streamlit ./.streamlit
RUN mkdir -p /opt/frip/models /opt/frip/data /opt/frip/reports \
    && chown -R 10001:10001 /opt/frip
USER 10001:10001
EXPOSE 8000 8501
CMD ["uvicorn", "frip.api:app", "--host", "0.0.0.0", "--port", "8000"]

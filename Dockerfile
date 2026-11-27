FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
WORKDIR /opt/frip
COPY pyproject.toml README.md requirements.txt ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/pip pip install --timeout 60 --retries 8 --prefer-binary .
COPY dashboards ./dashboards
COPY .streamlit ./.streamlit
RUN mkdir -p /opt/frip/models /opt/frip/data /opt/frip/reports \
    && chown -R 10001:10001 /opt/frip
USER 10001:10001
EXPOSE 8000 8501
CMD ["uvicorn", "frip.api:app", "--host", "0.0.0.0", "--port", "8000"]

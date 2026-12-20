FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY interviewmate ./interviewmate
COPY ui ./ui
COPY data ./data
COPY scripts ./scripts
EXPOSE 8000 8501
CMD ["uvicorn", "interviewmate.api:app", "--host", "0.0.0.0", "--port", "8000"]

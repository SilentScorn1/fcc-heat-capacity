FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1
CMD ["python", "-I", "-B", "worker.py"]

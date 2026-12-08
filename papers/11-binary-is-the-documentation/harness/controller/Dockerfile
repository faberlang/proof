FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY proxy.py /app/proxy.py

RUN mkdir -p /data/runs

EXPOSE 8080
CMD ["python3", "/app/proxy.py"]

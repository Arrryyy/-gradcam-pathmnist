FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY audit.py .

ENTRYPOINT ["python", "audit.py"]
CMD ["--help"]

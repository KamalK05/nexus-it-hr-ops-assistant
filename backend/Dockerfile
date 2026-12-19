FROM python:3.12-slim

WORKDIR /app

# Install dependencies
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend code and versioned KB docs
COPY backend/api ./api
COPY backend/src ./src
COPY data/kb_docs ./data/kb_docs

# Create runtime directories
RUN mkdir -p data/chroma_db data/sqlite-db logs

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
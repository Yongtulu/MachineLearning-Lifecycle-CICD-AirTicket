# Dockerfile for Hugging Face Space (Docker SDK)

FROM python:3.10-slim

# Create app directory
WORKDIR /code

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and model artifacts
COPY app.py .
COPY model.joblib .
COPY scaler.joblib .

# Expose the port used by Spaces (7860)
EXPOSE 7860

# Start FastAPI with uvicorn
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]

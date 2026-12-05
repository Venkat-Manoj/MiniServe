FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml ./
COPY miniserve ./miniserve
RUN pip install --no-cache-dir '.[test]'
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "miniserve.main:app", "--host", "0.0.0.0", "--port", "8000"]

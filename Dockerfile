FROM python:3.13-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
RUN useradd --create-home analyst && mkdir -p /app/data && chown -R analyst:analyst /app
USER analyst
EXPOSE 8000
ENTRYPOINT ["python", "-m", "runbook_qa"]
CMD ["serve", "--workspace", "/app/data/demo", "--host", "0.0.0.0"]

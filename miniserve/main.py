"""Uvicorn entrypoint. Loading the model is fail-closed at process startup."""
from miniserve.api import create_app
from miniserve.settings import Settings

settings = Settings.from_env()
app = create_app(settings)

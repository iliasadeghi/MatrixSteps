"""Vercel ASGI entry point for the same app served by the desktop launcher."""

from matrixsteps.api import app

__all__ = ["app"]

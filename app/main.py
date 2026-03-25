from __future__ import annotations

from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from app.api.routes import router
from app.runtime import get_runtime


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_runtime()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="NovaTask AI Service",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()


def run() -> None:
    uvicorn.run("app.main:app", host="0.0.0.0", port=8081, reload=False)

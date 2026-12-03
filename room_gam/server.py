"""REST interface and a small same-origin browser integration example."""
from functools import lru_cache
from pathlib import Path
import os
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, AwareDatetime

from .model import RoomGAM, InputError

ADC = Annotated[float, Field(ge=0, le=4095, allow_inf_nan=False, strict=True)]
GridRow = Annotated[list[ADC], Field(min_length=11, max_length=11)]


class Sensors(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["sensors"]
    unit: Literal["adc"] = "adc"
    K01: ADC
    K02: ADC
    K04: ADC


class LightGrid(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["grid"]
    unit: Literal["adc"] = "adc"
    values: Annotated[list[GridRow], Field(min_length=3, max_length=3)]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    light: Annotated[Sensors | LightGrid, Field(discriminator="kind")]
    timestamp: AwareDatetime | None = None
    grid: Literal["cells", "dense"] = "cells"


@lru_cache(maxsize=1)
def get_model():
    return RoomGAM()


app = FastAPI(title="GAM4CEE Room Activity API", version="0.1.0",
              description="Light + New York local time -> reconstructed PIR activity. Hourly model, 06:00–21:00.")
origins = os.environ.get("CORS_ORIGINS", "http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000,http://127.0.0.1:5173")
app.add_middleware(CORSMiddleware, allow_origins=[s.strip() for s in origins.split(",") if s.strip()],
                   allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


@app.exception_handler(RequestValidationError)
async def validation_error(_request, exc):
    # Omit raw invalid values so NaN/Infinity cannot break JSON error serialization.
    detail = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/health")
def health():
    return {"status": "ok", "model_version": get_model().metadata["model_version"]}


@app.get("/metadata")
def metadata():
    return get_model().metadata


@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        return get_model().predict(request.light.model_dump(), request.timestamp, request.grid)
    except InputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/demo/")


app.mount("/demo", StaticFiles(directory=Path(__file__).resolve().parent/"static", html=True), name="demo")


def main():
    import uvicorn
    uvicorn.run("room_gam.server:app", host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()

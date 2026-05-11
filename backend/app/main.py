from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routes import predict, explain
from .core.database import engine, Base

# Create database tables
Base.metadata.create_all(bind=engine)

app = FastAPI(title="Fraud Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],  # React dev servers
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predict.router, prefix="/api", tags=["predict"])
app.include_router(explain.router, prefix="/api", tags=["explain"])

@app.get("/")
def read_root():
    return {"message": "Fraud Detection System API"}
from fastapi import FastAPI

app = FastAPI(title="OZON Antifraud API")

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/")
def root():
    return {"message": "OZON Antifraud API is running"}
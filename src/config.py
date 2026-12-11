from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    MODEL_PATH: str = "artifacts/models/model.pkl"
    FEATURES_VERSION: str = "features-v1"
    MODEL_VERSION: str = "model-v1"

    class Config:
        env_file = ".env"

settings = Settings()
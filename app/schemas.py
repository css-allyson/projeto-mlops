from pydantic import BaseModel
from typing import Dict


class AllProbs(BaseModel):
    certainty: float
    confusion: float
    neutral_statement: float


class ModelPrediction(BaseModel):
    top_intent: str
    all_probs: Dict[str, float]


class Predictions(BaseModel):
    confusion_v1: ModelPrediction 

class APIResponse(BaseModel):
    text: str
    owner: str
    predictions: Dict[str, ModelPrediction] 
    timestamp: int
    id: str
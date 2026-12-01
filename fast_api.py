from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
import pandas as pd

from starter.starter.ml import data, model as mod

app = FastAPI()

# Load your pretrained model once
model, encoder, lb = mod.load_model()


class InferenceInput(BaseModel):
    # Using aliases to handle hyphenated names from CSV data
    age: int
    workclass: str
    fnlgt: int
    education: str
    education_num: int = Field(..., alias="education-num", examples=[5])
    marital_status: str = Field(..., alias="marital-status",
                                examples=["Never-married"])
    occupation: str
    relationship: str
    race: str
    sex: str
    capital_gain: int = Field(..., alias="capital-gain", examples=[2174])
    capital_loss: int = Field(..., alias="capital-loss", examples=[0])
    hours_per_week: int = Field(..., alias="hours-per-week", examples=[40])
    native_country: str = Field(..., alias="native-country",
                                examples=["United-States"])

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={"examples": [{
            "age": 39, "workclass": "State-gov", "fnlgt": 77516,
            "education": "Bachelors", "education-num": 13,
            "marital-status": "Never-married", "occupation": "Adm-clerical",
            "relationship": "Not-in-family", "race": "White", "sex": "Male",
            "capital-gain": 2174, "capital-loss": 0, "hours-per-week": 40,
            "native-country": "United-States",
        }]},
    )


@app.get("/")
async def root() -> dict:
    return {"message": "Welcome to the RandomForestClassifier API"}


@app.post("/predict")
async def predict(input_data: InferenceInput) -> dict:
    frame = pd.DataFrame([input_data.model_dump(by_alias=True)])
    features, _, _, _ = data.process_data(
        frame, categorical_features=mod.CAT_FEATURES, training=False,
        encoder=encoder, lb=lb)
    prediction = lb.inverse_transform(mod.inference(model, features))
    return {"prediction": str(prediction[0])}

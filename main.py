from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel
import joblib

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

diabetes_app = FastAPI()


class DiabetesSchema(BaseModel):
    Pregnancies: float
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: float


@diabetes_app.post('/predict', response_model=dict)
async def check_diabetes(data: DiabetesSchema):
    data_dict = data.model_dump()

    features = [
        data_dict['Pregnancies'],
        data_dict['Glucose'],
        data_dict['BloodPressure'],
        data_dict['SkinThickness'],
        data_dict['Insulin'],
        data_dict['BMI'],
        data_dict['DiabetesPedigreeFunction'],
        data_dict['Age'],
    ]

    scaled_data = scaler.transform([features])
    pred = model.predict(scaled_data)[0]

    final_pred = 'Yes' if pred >= 0.5 else 'No'

    return {'answer': final_pred}


if __name__ == '__main__':
    uvicorn.run(diabetes_app, host='127.0.0.1', port=8001)

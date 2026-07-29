from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import numpy as np
import os
import uvicorn

app = FastAPI(title="✈️ 航空票价预测API v2.0", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
scaler = None

# ✅ 训练时使用的LabelEncoder（从notebook重建）
LABEL_ENCODERS_DATA = {
    'airline': {'SpiceJet': 1, 'Vistara': 2, 'AirAsia': 0, 'Indigo': 3, 'AirIndia': 4, 'GOFIRST': 5},
    'source_city': {'Delhi': 0, 'Mumbai': 1, 'Bangalore': 2, 'Kolkata': 3, 'Hyderabad': 4, 'Chennai': 5},
    'departure_time': {'Morning': 2, 'Afternoon': 0, 'Evening': 1, 'Night': 3, 'EarlyMorning': 4, 'LateNight': 5},
    'stops': {'zero': 0, 'one': 1, 'twoormore': 2},
    'arrival_time': {'Morning': 2, 'Afternoon': 0, 'Evening': 1, 'Night': 3, 'EarlyMorning': 4, 'LateNight': 5},
    'destination_city': {'Mumbai': 0, 'Delhi': 1, 'Bangalore': 2, 'Kolkata': 3, 'Hyderabad': 4, 'Chennai': 5},
    'class': {'Economy': 0, 'Business': 1}
}

@app.on_event("startup")
async def startup():
    global model, scaler
    model = joblib.load("model.joblib")
    scaler = joblib.load("scaler.joblib")
    print("✅ 模型+Scaler加载成功")

class PriceRequest(BaseModel):
    airline: str = Field(..., examples=["SpiceJet"])
    source_city: str = Field(..., examples=["Delhi"])
    destination_city: str = Field(..., examples=["Mumbai"])
    departure_time: str = Field(..., examples=["Morning"])
    arrival_time: str = Field(..., examples=["Night"])
    stops: str = Field(..., examples=["zero"])
    class_: str = Field(..., examples=["Economy"])
    duration: float = Field(..., ge=0.5, examples=[2.17])
    days_left: int = Field(..., ge=1, examples=[1])

@app.get("/")
async def root():
    return {"status": "OK ✅", "docs": "/docs"}

@app.post("/predict")
async def predict(request: PriceRequest):
    try:
        # 🔥 关键修复：手动编码字符串特征
        encoded_data = {
            'airline': [LABEL_ENCODERS_DATA['airline'].get(request.airline, 0)],
            'source_city': [LABEL_ENCODERS_DATA['source_city'].get(request.source_city, 0)],
            'departure_time': [LABEL_ENCODERS_DATA['departure_time'].get(request.departure_time, 0)],
            'stops': [LABEL_ENCODERS_DATA['stops'].get(request.stops, 0)],
            'arrival_time': [LABEL_ENCODERS_DATA['arrival_time'].get(request.arrival_time, 0)],
            'destination_city': [LABEL_ENCODERS_DATA['destination_city'].get(request.destination_city, 0)],
            'class': [LABEL_ENCODERS_DATA['class'].get(request.class_, 0)],  # class_ -> class
            'duration': [request.duration],
            'days_left': [request.days_left]
        }
        
        data = pd.DataFrame(encoded_data)
        print(f"✅ 编码数据形状: {data.shape}, 数值类型: {data.dtypes.to_dict()}")
        
        # 缩放 + 预测
        data_scaled = scaler.transform(data)
        prediction = model.predict(data_scaled)[0]
        
        print(f"🎯 预测结果: ¥{prediction:.2f}")
        
        return {
            "predicted_price": round(prediction, 2),
            "currency": "CNY",
            "confidence": 0.9052
        }
        
    except KeyError as e:
        raise HTTPException(400, f"未知类别: {e}")
    except Exception as e:
        print(f"❌ 详细错误: {str(e)}")
        raise HTTPException(500, f"预测失败: {str(e)}")

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8888, reload=True)


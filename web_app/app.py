
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from model import predict_comment


app = FastAPI(
    title="CALAN-v2 Toxicity Detection API",
    description="AI-powered comment toxicity detection",
    version="1.0"
)


# Allow the frontend to communicate with the backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# Request format
class CommentRequest(BaseModel):
    comment: str


@app.get("/")
def home():
    return {
        "message": "CALAN-v2 API is running successfully!"
    }


@app.post("/predict")
def predict(request: CommentRequest):

    try:
        results = predict_comment(request.comment)

        detected_labels = [
            item["label"]
            for item in results
            if item["detected"]
        ]

        if detected_labels:
            status = "Potentially harmful"
        else:
            status = "No toxicity detected"

        return {
            "comment": request.comment,
            "status": status,
            "detected_labels": detected_labels,
            "predictions": results
        }

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

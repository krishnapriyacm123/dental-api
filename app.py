
from fastapi import FastAPI, UploadFile, File
from ultralytics import YOLO
import shutil
import uuid
import os
import uvicorn


app = FastAPI()

model = YOLO("best.pt")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
   # Inside predict function
    file_path = f"temp_{uuid.uuid4().hex}.jpg"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    results = model.predict(file_path, conf=0.6, iou=0.3)

    detections = []

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append({
                "label": cls_dict[cls],  # <-- map class number to label
                "confidence": conf,
                "box": [x1, y1, x2, y2]
            })
           

    return {"detections": detections}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)

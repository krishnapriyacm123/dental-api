from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import shutil
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = YOLO("best.pt")

@app.get("/")
def home():
    return {"message": "API running"}

@app.post("/predict_grouped/")
async def predict_grouped(file: UploadFile = File(...)):
    file_path = f"temp_{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    results = model.predict(file_path)

    grouped_teeth = []

    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()
        h, w = result.orig_shape

        normalized_boxes = []
        for box in boxes:
            x1, y1, x2, y2 = box
            normalized_boxes.append([
                x1 / w,
                y1 / h,
                x2 / w,
                y2 / h
            ])

        classes = result.boxes.cls.tolist()

        for i, box in enumerate(normalized_boxes):
            grouped_teeth.append({
                "tooth_box": box,
                "problems": [f"class_{int(classes[i])}"]
            })

    os.remove(file_path)

    return {"grouped_teeth": grouped_teeth}


PORT = int(os.environ.get("PORT", 8000))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=PORT)

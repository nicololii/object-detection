import uvicorn
import io
import os
from pathlib import Path
from datetime import datetime, timedelta
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, WebSocket, Request, Depends, HTTPException, status
from fastapi.templating import Jinja2Templates
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel

from PIL import Image
from ultralytics import YOLO
import numpy as np
import cv2

from dotenv import load_dotenv
from motor.motor_asyncio import AsyncIOMotorClient
from bson import ObjectId

from typing import Optional

load_dotenv()

db = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    
    print("Server is starting up...")
    MONGO_URI = os.getenv("MONGO_URI")
    client = AsyncIOMotorClient(MONGO_URI)
    db["client"] = client
    db["yolo_project"] = client.yolo_project
    db["detections_collection"] = db["yolo_project"].get_collection("detections")
    db["users_collection"] = db["yolo_project"].get_collection("users")
    print("Database connection established.")
    yield
    
    print("Server is shutting down...")
    db["client"].close()
    print("Database connection closed.")


app = FastAPI(title="YOLOv8 Live Detection API", lifespan=lifespan)

SECRET_KEY = os.getenv("SECRET_KEY", "a_very_secret_key")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

model = None
try:
    script_dir = Path(__file__).resolve().parent
    model_path = script_dir / 'yolo11n.pt'
    if model_path.is_file():
        model = YOLO(model_path)
        print("YOLO model loaded successfully.")
    else:
        print(f"Error: Model file not found at {model_path}")
except Exception as e:
    print(f"Critical error loading model: {e}")


class User(BaseModel):
    username: str

class UserInDB(User):
    hashed_password: str

class Token(BaseModel):
    access_token: str
    token_type: str

class TokenData(BaseModel):
    username: Optional[str] = None


def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password):
    return pwd_context.hash(password)

async def get_user(username: str):
    user = await db["users_collection"].find_one({"username": username})
    if user:
        return UserInDB(**user)

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=15)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

async def get_current_user(token: str = Depends(oauth2_scheme)):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
        token_data = TokenData(username=username)
    except JWTError:
        raise credentials_exception
    user = await get_user(username=token_data.username)
    if user is None:
        raise credentials_exception
    return user

templates = Jinja2Templates(directory="templates")


@app.post("/token", response_model=Token)
async def login_for_access_token(form_data: OAuth2PasswordRequestForm = Depends()):
    user = await get_user(form_data.username)
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user.username}, expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer"}


@app.post("/register/")
async def register_user(form_data: OAuth2PasswordRequestForm = Depends()):
    existing_user = await get_user(form_data.username)
    if existing_user:
        raise HTTPException(status_code=400, detail="Username already registered")
    
    hashed_password = get_password_hash(form_data.password)
    new_user = {"username": form_data.username, "hashed_password": hashed_password}
    
    try:
        
        await db["users_collection"].insert_one(new_user)
        return {"message": "User created successfully"}
    except Exception as e:
        
        print(f"Error inserting user into database: {e}")
        raise HTTPException(status_code=500, detail="Could not create user account.")


@app.get("/")
async def get_login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request})

@app.get("/register_page/")
async def get_register_page(request: Request):
    return templates.TemplateResponse("register.html", {"request": request})

@app.get("/scanner")
async def get_scanner_page(request: Request):
    return templates.TemplateResponse("scanner.html", {"request": request})


@app.websocket("/ws/detect")
async def websocket_endpoint(websocket: WebSocket, token: str | None = None):
    if token is None:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Missing token")
        return

    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Invalid token")
            return
        user = await get_user(username=username)
        if user is None:
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="User not found")
            return
    except JWTError:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Token could not be validated")
        return

    await websocket.accept()
    if not model:
        await websocket.close(code=1011, reason="Model not loaded on server.")
        return
        
    last_save_time = time.time()
    SAVE_INTERVAL = 5
    try:
        while True:
            image_bytes = await websocket.receive_bytes()
            nparr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            results = model(img, verbose=False)
            result = results[0]
            detection_data = {"total_objects": len(result.boxes), "detections": [{"class_name": result.names[int(box.cls[0])],"confidence": round(float(box.conf[0]), 2),"bounding_box": box.xyxy[0].tolist()} for box in result.boxes]}
            await websocket.send_json(detection_data)
            current_time = time.time()
            if (current_time - last_save_time > SAVE_INTERVAL) and detection_data["total_objects"] > 0:
                db_payload = detection_data.copy()
                db_payload["source"] = "live_scanner"
                db_payload["user_id"] = user.username
                db_payload["created_at"] = datetime.utcnow()
                await db["detections_collection"].insert_one(db_payload)
                last_save_time = current_time
    except Exception as e:
        print(f"WebSocket Error: {e}")
    finally:
        print(f"WebSocket connection closed for user: {user.username}")


@app.post("/detect/", status_code=201)
async def detect_and_save(file: UploadFile = File(...), current_user: User = Depends(get_current_user)):
    if not model: return {"error": "Model could not be loaded."}
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes))
    results = model(image, verbose=False)
    result = results[0]
    detection_data = {"filename": file.filename, "user_id": current_user.username, "total_objects": len(result.boxes), "detections": [{"class_name": result.names[int(box.cls[0])], "confidence": round(float(box.conf[0]), 2), "bounding_box": box.xyxy[0].tolist()} for box in result.boxes], "created_at": datetime.utcnow()}
    insert_result = await db["detections_collection"].insert_one(detection_data.copy())
    detection_data["_id"] = str(insert_result.inserted_id)
    detection_data["created_at"] = detection_data["created_at"].isoformat()
    return detection_data

@app.get("/history/")
async def get_detection_history(current_user: User = Depends(get_current_user)):
    history = []
    cursor = db["detections_collection"].find({"user_id": current_user.username})
    async for document in cursor:
        document["_id"] = str(document["_id"])
        if 'created_at' in document and isinstance(document['created_at'], datetime):
            document['created_at'] = document['created_at'].isoformat()
        history.append(document)
    return history

if __name__ == '__main__':
    uvicorn.run('main:app', host='0.0.0.0', port=8000, reload=True)
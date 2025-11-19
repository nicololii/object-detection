# Real-Time Object Detection with FastAPI and YOLO

A full-stack web application that performs real-time object detection using YOLOv8. The backend is built with FastAPI, streaming results via WebSockets, and the system includes secure user authentication and a MongoDB database to save detection history.

## Key Features

* **Real-Time Detection:** Uses your webcam for live object detection.
* **Secure Authentication:** JWT-based login and registration system with password hashing (bcrypt).
* **Detection History:** Saves all detection results to a MongoDB database, linked to your user account.
* **Asynchronous Backend:** Built with FastAPI and `motor` for non-blocking database operations.



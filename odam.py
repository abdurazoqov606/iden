import cv2
import numpy as np
from PIL import Image
import os

# Yuzni aniqlash uchun Haar Cascade yuklash
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Rasmni yuklash va yuzni aniqlash
def extract_face(image_path, output_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    for (x, y, w, h) in faces:
        roi_color = img[y:y+h, x:x+w]
        cv2.imwrite(output_path, roi_color)
    return len(faces) > 0

# Videoni yaratish funksiyasi
def create_face_video(image_path, output_video_path, duration=5, fps=30):
    if not extract_face(image_path, "temp_face.jpg"):
        raise ValueError("Rasmdan yuz topilmadi!")
    
    face_img = cv2.imread("temp_face.jpg")
    height, width, layers = face_img.shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    for _ in range(duration * fps):
        video.write(face_img)
    
    video.release()
    os.remove("temp_face.jpg")

# Foydalanish
create_face_video("odam_rasmi.jpg", "yuz_identifikatsiya.mp4")
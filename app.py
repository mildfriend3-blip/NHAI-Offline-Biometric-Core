import cv2
import numpy as np
import os
import base64
from IPython.display import display, HTML
from google.colab import files
DB_DIR = 'offline_biometric_db'
os.makedirs(DB_DIR, exist_ok=True)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
def get_face_embedding_from_file(image_path):
    try:
        img = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        if len(faces) == 0: return None
        (x, y, w, h) = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
        face_crop = gray[y:y+h, x:x+w]
        face_resized = cv2.resize(face_crop, (64, 64))
        vector = face_resized.flatten().astype(np.float32)
        norm = np.linalg.norm(vector)
        if norm > 0: vector /= norm
        return vector
    except Exception as e:
        print('Error processing image:', e)
        return None
def register_user_by_upload(username):
    print('\\n[System] Please click Choose Files to capture or upload a selfie for: ' + str(username))
    uploaded = files.upload()
    if not uploaded:
        print('❌ Cancelled.')
        return
    filename = list(uploaded.keys())[0]
    vector = get_face_embedding_from_file(filename)
    os.remove(filename)
    if vector is None:
        print('❌ FAILED: Face not detected in uploaded image. Please try a clear, well-lit portrait!')
        return
    np.save(os.path.join(DB_DIR, f"{username}.npy"), vector)
    print('✅ SUCCESS: ' + str(username) + ' registered successfully!')
def verify_user_by_upload():
    print('\\n[System] Please click Choose Files to capture or upload your verification photo...')
    uploaded = files.upload()
    if not uploaded:
        print('❌ Cancelled.')
        return
    filename = list(uploaded.keys())[0]
    vector = get_face_embedding_from_file(filename)
    os.remove(filename)
    if vector is None:
        print('❌ FAILED: Face not detected in uploaded verification photo.')
        return
    profiles = [f for f in os.listdir(DB_DIR) if f.endswith('.npy')]
    if not profiles:
        print('❌ FAILED: Database is empty! Register a face first.')
        return
    best_match, max_score = 'Unknown', 0.0
    for profile in profiles:
        saved_vector = np.load(os.path.join(DB_DIR, profile))
        similarity = np.dot(vector, saved_vector)
        if similarity > max_score:
            max_score = similarity
            best_match = profile.replace('.npy', '')
    print('\\n' + '='*40)
    print('        BIOMETRIC SCAN RESULT')
    print('='*40)
    if max_score >= 0.75:
        print('🟢 ACCESS GRANTED!')
        print('   Identified: ' + str(best_match))
        print(f'   Match Confidence: {max_score:.4f} (Threshold: 0.75)')
    else:
        print('🔴 ACCESS DENIED: Identity Verification Failed.')
        print('   Closest match: ' + str(best_match) + f' (Confidence: {max_score:.4f})')
    print('='*40)
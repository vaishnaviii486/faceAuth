import mysql.connector
import numpy as np

def connect_db():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="vaishnavi", 
        database="face_auth"
    )

def save_face(name, face_encoding):
    db = connect_db()
    cursor = db.cursor()
    cursor.execute("INSERT INTO users (name, face_encoding) VALUES (%s,%s)", 
                   (name, face_encoding.tobytes()))
    db.commit()
    cursor.close()
    db.close()

def load_faces():
    db = connect_db()
    cursor = db.cursor()
    cursor.execute("SELECT name, face_encoding FROM users")
    results = cursor.fetchall()
    
    known_names = []
    known_encodings = []
    
    for name, encoding_blob in results:
        known_names.append(name)
        known_encodings.append(np.frombuffer(encoding_blob, dtype=np.float64))
    
    cursor.close()
    db.close()
    return known_names,known_encodings
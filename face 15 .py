import cv2

# Use the built-in haarcascade file from OpenCV
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
webcam = cv2.VideoCapture(0)

while True:
    _, img = webcam.read()
    if img is None:
        break
        
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.5, 4)
    
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 3)
        
    cv2.imshow("face detection", img)
    
    key = cv2.waitKey(10)
    if key == 27: # ESC key to exit
        break

webcam.release()
cv2.destroyAllWindows()
import cv2
import numpy as np
import mediapipe as mp
import winsound

myfacemesh = mp.solutions.face_mesh
facemesh = myfacemesh.FaceMesh(max_num_faces = 1)

def computeEAR(facelndm,eyei):
    p = []
    for i in eyei:
        x = facelndm[i].x
        y = facelndm[i].y
        temp = np.array([x,y])
        p.append(temp)
    a = np.linalg.norm(p[2]-p[4])
    b = np.linalg.norm(p[1]-p[5])
    c = np.linalg.norm(p[0]-p[3])
    ear = (b+a)/(2.0 *c)
    return ear
    
ct = 0
reye = [33, 160, 158, 133, 153, 144]
leye = [362, 385, 387, 263, 373, 380]

cap = cv2.VideoCapture(0)
while True:
    success,img = cap.read()
    if not success:
        break
    
    imgrgb = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    results = facemesh.process(imgrgb)
    
    if not results.multi_face_landmarks:
        continue
        
    face_landmarks = results.multi_face_landmarks[0]
    all_landmarks = face_landmarks.landmark
    rightEAR = computeEAR(all_landmarks,reye)
    leftEAR = computeEAR(all_landmarks,leye)
    avgEAR = (rightEAR + leftEAR)/2
    
    #cv2.putText(img,str(avgEAR),(0,100),cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
    if avgEAR < 0.29:
        ct += 1
    else:
        ct = 0
    if ct >= 25:
         winsound.Beep(frequency = 1500,duration = 1500)
         print("DROWSINESS DETECTED !!!!!!")
         cv2.putText(img,"DROWSY",(50,100),cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
         ct = 0
        
    cv2.imshow("Frame",img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()



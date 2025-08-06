from ultralytics import YOLO
import cv2
import cvzone
import  math


Model = YOLO('best.pt')

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

ClassName = [' Paper','Rock','Scissors']

while True:
    ret, frame = cap.read()
    if not ret :
        break

    results= Model(frame)

    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1,y1,x2,y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            w, h = x2 - x1, y2 - y1

            conf = math.ceil((box.conf[0]*100))/100
            cls = int(box.cls[0])
            CurruntClass = ClassName[cls]

            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
            cvzone.putTextRect(frame,f'{CurruntClass} {conf}',(x1, y1 - 10), scale=1, thickness=1, colorR=(0, 0, 255))


    cv2.imshow('frame',frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

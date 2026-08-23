from ultralytics import YOLO
import cv2

# # Load the YOLO model
# model = YOLO('yolo-weights/yolov8n.pt')

# # Run detection WITHOUT auto-display
# results = model('images/3.png')

# # Get the annotated image (with boxes drawn) as a numpy array
# annotated_img = results[0].plot()

# Show it ourselves, and control when it closes
# cv2.imshow('YOLO Detection', annotated_img)
# cv2.waitKey(0)
# cv2.destroyAllWindows()



# cap=cv2.VideoCapture(0)
# # cap.set(3,1480)
# # cap.set(4,780)
# while True:
#     ret, frame=cap.read()
#     cv2.imshow("webcam",frame)
#     if cv2.waitKey(1) & 0xFF==ord('x'):
#         break

# cv2.destroyAllWindows()

model=YOLO('yolo-weights/yolov8n.pt')
cap=cv2.VideoCapture(0)
while True:
    ret, frame=cap.read()
    results=model(frame,stream=True)
    for r in results:
        boxes=r.boxes

    for box in boxes:
        x1,y1,x2,y2=box.xyxy[0]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cv2.rectangle(frame,pt1=(x1,y1),pt2=(x2,y2),color=(255,0,0),thickness=2)

    cv2.imshow("Image", frame)
    if cv2.waitKey(1) & 0xFF == ord('x'):
        break

# Release webcam
cap.release()
cv2.destroyAllWindows()

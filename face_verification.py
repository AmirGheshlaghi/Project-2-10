import face_recognition
import cv2
import os
import pickle


with open('face_registration.pickle', 'rb') as f:
	encodings = pickle.load(f)

cap = cv2.VideoCapture(0)

while True:
	ret, frame = cap.read()

	if ret:

		frame = cv2.flip(frame, 1)
		frame_r=cv2.resize(frame, (640, 510))
		rgb = cv2.cvtColor(frame_r, cv2.COLOR_BGR2RGB)
		locs = face_recognition.face_locations(rgb, model='hog') 		# cnn
		encods = face_recognition.face_encodings(rgb, locs)

		for (loc, encod) in zip(locs, encods):
			
			top_left = loc[3], loc[0]
			bottom_right = loc[1], loc[2]
			results = face_recognition.compare_faces(encodings, encod, 0.5)	

			for res in results:
				if res:
					cv2.putText(frame_r, 'Messi', top_left,
						cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 1)
					break

			cv2.rectangle(frame_r, top_left, bottom_right, (0, 0, 255), 2)		
		cv2.imshow("webcam", frame_r)

		q = cv2.waitKey(1)
		if (q == ord('q')) or (q == ord('Q')):
			break

cv2.destroyAllWindows()
cap.release()
import face_recognition
import cv2
import os
import pickle
import numpy as np


KNOWN_DIR = 'Images/'

file_names = os.listdir(KNOWN_DIR)

encodings = []

for fn in file_names:
	img = cv2.imread(KNOWN_DIR+'/'+fn)
	rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

	locs = face_recognition.face_locations(rgb, model='hog') 		# cnn
	encods = face_recognition.face_encodings(rgb, locs)

	encodings.append(encods[0])

	top_left = locs[0][3], locs[0][0]
	bottom_right = locs[0][1], locs[0][2]

	cv2.rectangle(img, top_left, bottom_right, (0, 0, 255), 2)

	cv2.imshow("Image", img)

	q = cv2.waitKey(0)
	if (q == ord('q')) or (q == ord('Q')):
		break

mean_encodings = np.mean(encodings, axis=0)
result = [mean_encodings]

with open('face_registration.pickle', 'wb') as f:
	pickle.dump(result, f)

cv2.destroyAllWindows()
import cv2
aruco = cv2.aruco
DICT = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

for i in [0,1,2,3]:
    img = aruco.generateImageMarker(DICT, i, 600)
    img = 255 - img  # white background
    cv2.imwrite(f"aruco_{i}.png", img)

print("Saved aruco_0.png ... aruco_3.png")

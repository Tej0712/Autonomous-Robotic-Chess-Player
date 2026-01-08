import cv2
import numpy as np

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def four_point_transform(image, pts, size=640):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    dst = np.array([
        [0, 0],
        [size - 1, 0],
        [size - 1, size - 1],
        [0, size - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (size, size))
    return warped

if __name__ == "__main__":
    img = cv2.imread("board.jpg")
    pts = np.array([[50, 50], [550, 40], [560, 560], [40, 570]])
    warped = four_point_transform(img, pts)
    cv2.imwrite("warped.jpg", warped)

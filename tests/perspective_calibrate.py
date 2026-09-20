import cv2
import numpy as np


points = []


def mouse_callback(event, x, y, flags, param):
    global points

    if event == cv2.EVENT_LBUTTONDOWN:

        if len(points) < 4:
            points.append([x, y])
            print("点击:", x, y)



cap = cv2.VideoCapture(0)


cv2.namedWindow("camera")
cv2.setMouseCallback("camera", mouse_callback)


while True:

    ret, frame = cap.read()

    if not ret:
        break


    show = frame.copy()


    # 显示已经点击的点
    for p in points:
        cv2.circle(
            show,
            tuple(p),
            5,
            (0,255,0),
            -1
        )


    cv2.imshow(
        "camera",
        show
    )


    key=cv2.waitKey(1)


    # 按s保存
    if key==ord('s'):

        if len(points)!=4:
            print("需要4个点")
            continue


        src=np.float32(points)


        dst=np.float32([
            [220,250],
            [420,250],
            [220,480],
            [420,480]
        ])


        M=cv2.getPerspectiveTransform(
            src,
            dst
        )


        np.save(
            "perspective_M.npy",
            M
        )


        print("保存完成")


    # q退出
    if key==ord('q'):
        break



cap.release()
cv2.destroyAllWindows()
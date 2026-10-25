from bike_order.config.state import State
import cv2


def arrow_detect_task(self):
    """旧赛制Task 2：分别计算左右箭头模板的匹配结果。"""
    if self.task != 2 or self.state != State.center or self.change_index != 0:
        return
    if self.img_left_small is None or self.img_right_small is None:
        return

    arrow_detect_img = self.warp_img[
        self.arrow_detect_upy:self.arrow_detect_downy,
        int(self.leftx_mean + self.arrow_detect_deltax):int(
            self.rightx_mean - self.arrow_detect_deltax
        ),
    ]
    if (
        arrow_detect_img.size == 0
        or arrow_detect_img.shape[0] < self.img_left_small.shape[0]
        or arrow_detect_img.shape[1] < self.img_left_small.shape[1]
    ):
        return

    # TM_SQDIFF_NORMED的最小值越小，模板匹配程度越高。
    results_left = cv2.matchTemplate(
        arrow_detect_img,
        self.img_left_small,
        cv2.TM_SQDIFF_NORMED,
    )
    cv2.minMaxLoc(results_left)
    results_right = cv2.matchTemplate(
        arrow_detect_img,
        self.img_right_small,
        cv2.TM_SQDIFF_NORMED,
    )
    cv2.minMaxLoc(results_right)

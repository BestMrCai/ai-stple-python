"""离线演示用检测器。

不加载任何模型：按一张"标准正脸"的解剖比例生成锚点，再叠加由
图片内容决定的确定性微扰。目的是让整条流水线（测量→分档→渲染→PDF）
在无模型、无网络的环境下也能完整跑通，且数值落在合理区间。

锚点先在"人脸像素框"里定义，再换算成 0~1 归一化坐标，
这样横向/纵向比例不会因为图片宽高比而失真。
"""
from __future__ import annotations

import hashlib
import math

from PIL import Image

from .base import FacePoints

# ---- 目标形态（以人脸框为单位）----
FACE_LEN_RATIO = 0.62     # 脸长占画面高度
FACE_WH = 1.216           # 脸长 / 脸宽
FOREHEAD_W = 0.850        # 额宽 / 颧宽
JAW_W = 0.778             # 下颌宽 / 颧宽
CHIN_W = 0.415            # 下巴宽 / 颧宽
EYE_W = 0.192             # 单眼宽 / 脸宽
EYE_ASPECT = 0.325        # 眼高 / 眼宽
EYE_GAP = 1.380           # 眼间距 / 眼宽
BROW_GAP = 1.130          # 眉间距 / 眼宽
NOSE_W = 0.236            # 鼻翼宽 / 脸宽
NOSE_LEN = 0.278          # 鼻长 / 脸长
MOUTH_W = 0.328           # 嘴宽 / 脸宽
LIP_THICK = 0.318         # 唇高 / 嘴宽
CHIN_LEN = 0.143          # 下巴长（下唇缘→下巴底）/ 脸长
CHIN_ANGLE = 155.8        # 下巴夹角，越接近 180 越圆宽

# ---- 纵向基准（以脸长为单位，0 = 发际线，1 = 下巴底）----
Y_HAIRLINE = 0.000
Y_BROW = 0.315
Y_EYE = 0.380
Y_NOSE_BOTTOM = 0.650
Y_CHIN = 1.000


def _jitter(seed: bytes, key: str, amp: float) -> float:
    h = hashlib.sha256(seed + key.encode()).digest()
    return (int.from_bytes(h[:4], "big") / 0xFFFFFFFF - 0.5) * 2 * amp


class Detector:
    name = "mock"

    def detect(self, image, size):
        W, H = size
        # 种子取自固定尺寸的缩略图：同一张脸在不同分辨率下得到同一组锚点，
        # 直接用原始字节会随分辨率变化，导致测量结果漂移。
        thumb = image.convert("L").resize((32, 32), Image.BILINEAR)
        seed = hashlib.sha256(thumb.tobytes()).digest()

        face_len = FACE_LEN_RATIO * H          # 像素
        face_w = face_len / FACE_WH            # 像素
        cx = W * (0.5 + _jitter(seed, "cx", 0.012))
        top = H * (0.5 - FACE_LEN_RATIO / 2) + H * _jitter(seed, "top", 0.006)
        left = cx - face_w / 2

        # 扰动量以「人脸尺寸的千分比」为单位，保证同一张脸在不同分辨率
        # 的画布上得到一致的测量结果（像素级扰动会随分辨率漂移）。
        AMP_X = face_w * 0.0025
        AMP_Y = face_len * 0.0025

        def P(nx: float, ny: float, key: str, amp: float = 1.0):
            """nx: 以脸宽为单位（相对脸左缘）；ny: 以脸长为单位（相对发际线）。"""
            x = left + nx * face_w + _jitter(seed, key + "x", AMP_X * amp)
            y = top + ny * face_len + _jitter(seed, key + "y", AMP_Y * amp)
            return (min(max(x / W, 0.0), 1.0), min(max(y / H, 0.0), 1.0))

        eye_w = EYE_W
        eye_h = EYE_ASPECT * EYE_W * face_w / face_len
        gap = EYE_GAP * eye_w / 2
        brow_gap = BROW_GAP * eye_w / 2
        brow_len = eye_w * 1.05
        nose_w = NOSE_W
        mouth_w = MOUTH_W
        lip_h = LIP_THICK * MOUTH_W * face_w / face_len
        chin_w = CHIN_W

        y_nose_root = Y_NOSE_BOTTOM - NOSE_LEN
        y_lip_bottom = Y_CHIN - CHIN_LEN
        y_lip_top = y_lip_bottom - lip_h
        y_lip_center = (y_lip_top + y_lip_bottom) / 2

        # 下巴两侧点的高度由目标夹角反推
        half = math.radians(CHIN_ANGLE / 2)
        chin_dy = (CHIN_W / 2) / math.tan(half) * face_w / face_len

        pts = {
            "forehead_top": P(0.5, -0.055, "fh"),
            "hairline": P(0.5, Y_HAIRLINE, "hl"),

            "forehead_left": P(0.5 - FOREHEAD_W / 2, 0.150, "fhl"),
            "forehead_right": P(0.5 + FOREHEAD_W / 2, 0.150, "fhr"),
            "head_left": P(0.0, 0.300, "hdl"),
            "head_right": P(1.0, 0.300, "hdr"),
            "cheek_left": P(0.0, 0.330, "cl"),
            "cheek_right": P(1.0, 0.330, "cr"),
            "face_axis": P(0.5, 0.500, "fa"),
            "nose_tip": P(0.5, Y_NOSE_BOTTOM - 0.040, "nt"),

            "brow_center": P(0.5, Y_BROW, "bc"),
            "brow_l_inner": P(0.5 - brow_gap, Y_BROW + 0.004, "bli"),
            "brow_r_inner": P(0.5 + brow_gap, Y_BROW + 0.004, "bri"),

            "eye_l_inner": P(0.5 - gap, Y_EYE, "eli"),
            "eye_l_outer": P(0.5 - gap - eye_w, Y_EYE - eye_h * 0.18, "elo"),
            "eye_r_inner": P(0.5 + gap, Y_EYE, "eri"),
            "eye_r_outer": P(0.5 + gap + eye_w, Y_EYE - eye_h * 0.18, "ero"),
            "eye_l_top": P(0.5 - gap - eye_w / 2, Y_EYE - eye_h / 2, "elt"),
            "eye_l_bottom": P(0.5 - gap - eye_w / 2, Y_EYE + eye_h / 2, "elb"),
            "eye_r_top": P(0.5 + gap + eye_w / 2, Y_EYE - eye_h / 2, "ert"),
            "eye_r_bottom": P(0.5 + gap + eye_w / 2, Y_EYE + eye_h / 2, "erb"),

            "nose_root": P(0.5, y_nose_root, "nr"),
            "nose_bottom": P(0.5, Y_NOSE_BOTTOM, "nb"),
            "nose_left": P(0.5 - nose_w / 2, Y_NOSE_BOTTOM - 0.014, "nl"),
            "nose_right": P(0.5 + nose_w / 2, Y_NOSE_BOTTOM - 0.014, "nrr"),

            "mouth_left": P(0.5 - mouth_w / 2, y_lip_center, "ml"),
            "mouth_right": P(0.5 + mouth_w / 2, y_lip_center, "mr"),
            "lip_center": P(0.5, y_lip_center, "lc"),
            "lip_top": P(0.5, y_lip_top, "lt"),
            "lip_bottom": P(0.5, y_lip_bottom, "lb"),

            # 发色采样点放在发际线之上，落在头发区域而不是脸上
            "hair_sample": P(0.5, -0.045, "hs"),
            "skin_forehead": P(0.5, 0.115, "skf"),
            "skin_cheek_left": P(0.255, 0.470, "skcl"),
            "skin_cheek_right": P(0.745, 0.470, "skcr"),

            "jaw_left": P(0.5 - JAW_W / 2, 0.735, "jl"),
            "jaw_right": P(0.5 + JAW_W / 2, 0.735, "jr"),
            "chin_left": P(0.5 - chin_w / 2, Y_CHIN - chin_dy, "chl"),
            "chin_right": P(0.5 + chin_w / 2, Y_CHIN - chin_dy, "chr"),
            "chin_bottom": P(0.5, Y_CHIN, "chb"),
        }

        # 眉峰与眉尾：眉峰靠内略高，眉尾向外并下压
        pts["brow_l_peak"] = P(0.5 - brow_gap - brow_len * 0.42, Y_BROW - 0.012, "blp")
        pts["brow_r_peak"] = P(0.5 + brow_gap + brow_len * 0.42, Y_BROW - 0.012, "brp")
        pts["brow_l_tail"] = P(0.5 - brow_gap - brow_len, Y_BROW + 0.030, "blt")
        pts["brow_r_tail"] = P(0.5 + brow_gap + brow_len, Y_BROW + 0.030, "brt")
        pts["brow_left"] = pts["brow_l_peak"]
        pts["brow_right"] = pts["brow_r_peak"]

        return FacePoints(
            pts=pts, source=self.name, size=size,
            meta={"confidence": 0.55,
                  "note": "离线演示检测器：锚点按标准正脸比例生成，不代表真实测量"},
        )

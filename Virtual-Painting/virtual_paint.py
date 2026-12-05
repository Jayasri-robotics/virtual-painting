import math
import os
import time

import cv2
import mediapipe as mp
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont

    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

# ---------------- MODEL PATH ----------------

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

# ---------------- CAMERA ----------------

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

# ---------------- MEDIAPIPE ----------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6,
)

# ---------------- COLORS ----------------

COLORS = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (0, 255, 255),
    (255, 0, 255),
    (0, 100, 255),
    (255, 255, 0),
    (100, 65, 230),
    (255, 255, 255),
    (0, 0, 0),
]

COLOR_NAMES = [
    "BLUE",
    "GREEN",
    "RED",
    "YELLOW",
    "PURPLE",
    "ORANGE",
    "CYAN",
    "PINK",
    "WHITE",
    "BLACK",
]

DRAW_COLORS = COLORS.copy()
DRAW_COLORS[9] = (70, 70, 70)

# ---------------- PALETTE ----------------

PALETTE_START_X = 12
PALETTE_START_Y = 20
PALETTE_WIDTH = 117
PALETTE_HEIGHT = 60
PALETTE_SPACING = 125

# ---------------- TOOL BUTTONS ----------------

BRUSH_BUTTON = (20, 140, 145, 180)
ERASER_BUTTON = (155, 140, 280, 180)
EMOJI_BUTTON = (290, 140, 415, 180)
SHAPES_BUTTON = (425, 140, 555, 180)
UNDO_BUTTON = (565, 140, 685, 180)

# ---------------- DRAW SETTINGS ----------------

BRUSH_THICKNESS = 10
ERASER_THICKNESS = 40
emoji_size = 64

MIN_BRUSH_SIZE = 2
MAX_BRUSH_SIZE = 40

MIN_ERASER_SIZE = 10
MAX_ERASER_SIZE = 100

MIN_EMOJI_SIZE = 24
MAX_EMOJI_SIZE = 120

SIZE_STEP = 2

PINCH_THRESHOLD = 40
THUMB_OPEN_THRESHOLD = 100
SIZE_GESTURE_COOLDOWN = 0.45

MAX_JUMP_DISTANCE = 80
SMOOTHING_ALPHA = 0.40

canvas = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)

# ---------------- UNDO HISTORY ----------------

MAX_UNDO_STEPS = 20
undo_stack = []
stroke_snapshot_saved = False
undo_feedback_until = 0
last_undo_gesture_time = 0
UNDO_GESTURE_COOLDOWN = 0.65


def save_undo_state():
    if undo_stack and np.array_equal(undo_stack[-1], canvas):
        return
    undo_stack.append(canvas.copy())
    if len(undo_stack) > MAX_UNDO_STEPS:
        undo_stack.pop(0)


def perform_undo():
    global canvas
    global previous_point
    global smoothed_point
    global shape_start_point
    global shape_current_point
    global shape_hold_progress
    global stroke_snapshot_saved
    global undo_feedback_until

    if not undo_stack:
        return False

    canvas = undo_stack.pop()
    previous_point = None
    smoothed_point = None
    shape_start_point = None
    shape_current_point = None
    shape_hold_progress = 0.0
    stroke_snapshot_saved = False
    undo_feedback_until = time.time() + 0.8
    return True


selected_color = 0
active_tool = "BRUSH"
previous_active_tool = "BRUSH"
previous_emoji_mode = False

previous_point = None
smoothed_point = None

last_size_change_time = 0
tool_button_latched = False

fps = 0
prev_time = time.time()

# ---------------- SAVE FOLDER ----------------

SAVE_FOLDER = "saved_artwork"
os.makedirs(SAVE_FOLDER, exist_ok=True)

# ---------------- SHAPES ----------------

SHAPE_NAMES = [
    "LINE",
    "RECT",
    "SQUARE",
    "CIRCLE",
    "ELLIPSE",
    "TRIANGLE",
    "RIGHT_TRI",
    "DIAMOND",
    "STAR",
    "ARROW",
    "PENTAGON",
    "HEXAGON",
    "OCTAGON",
    "HEART",
    "CROSS",
    "PARALLELOGRAM",
    "ROUND_RECT",
    "ARC",
    "BUBBLE",
]

CLOSED_SHAPES = {
    "RECT",
    "SQUARE",
    "CIRCLE",
    "ELLIPSE",
    "TRIANGLE",
    "RIGHT_TRI",
    "DIAMOND",
    "STAR",
    "PENTAGON",
    "HEXAGON",
    "OCTAGON",
    "HEART",
    "CROSS",
    "PARALLELOGRAM",
    "ROUND_RECT",
    "BUBBLE",
}

selected_shape = "LINE"
pending_shape = None
shape_picker_open = False
shape_filled = False

shape_start_point = None
shape_current_point = None
shape_hold_start = 0
shape_hold_progress = 0.0
shape_cooldown_until = 0
SHAPE_COMMIT_HOLD_DELAY = 0.90
SHAPE_SHAKE_TOLERANCE = 30
SHAPE_POST_COMMIT_COOLDOWN = 0.40
SHAPE_MIN_SIZE_DIST = 18

SHAPE_PANEL_X = 690
SHAPE_PANEL_Y = 128
SHAPE_PANEL_WIDTH = 550
SHAPE_PANEL_HEIGHT = 492

SHAPE_GRID_X = 702
SHAPE_GRID_Y = 140
SHAPE_CELL_WIDTH = 132
SHAPE_CELL_HEIGHT = 64
SHAPE_COLS = 4

SHAPE_CANCEL_BUTTON = (845, 485, 1025, 519)
SHAPE_CONFIRM_BUTTON = (1045, 485, 1225, 519)

shape_hover_key = None
shape_hover_start = 0
shape_action_cooldown_until = 0
PICKER_SELECT_DELAY = 0.45
PICKER_REARM_DELAY = 0.20

# ---------------- EMOJI CATEGORIES ----------------

EMOJI_CATEGORIES = {
    "FACE": [
        "ðŸ˜€", "ðŸ˜Ž", "ðŸ˜‚", "ðŸ¥°", "ðŸ¤”", "ðŸ˜­", "ðŸ˜´", "ðŸ¤©",
        "ðŸ˜Š", "ðŸ˜", "ðŸ˜‡", "ðŸ™ƒ", "ðŸ˜‰", "ðŸ˜‹", "ðŸ˜œ", "ðŸ¤—",
        "ðŸ˜Œ", "ðŸ˜", "ðŸ˜ƒ", "ðŸ˜†", "ðŸ¥³", "ðŸ¤“", "ðŸ˜º", "ðŸ˜¸",
    ],
    "HEART": [
        "â¤ï¸", "ðŸ§¡", "ðŸ’›", "ðŸ’š", "ðŸ’™", "ðŸ’œ", "ðŸ–¤", "ðŸ’–",
        "ðŸ’•", "ðŸ’ž", "ðŸ’“", "ðŸ’—", "ðŸ’˜", "ðŸ’", "ðŸ’Ÿ", "ðŸ¤",
        "ðŸ¤Ž", "ðŸ’”", "â¤ï¸â€ðŸ”¥", "â¤ï¸â€ðŸ©¹", "â£ï¸", "ðŸ’Œ", "ðŸ’‹", "ðŸ’",
    ],
    "ANIMAL": [
        "ðŸ¶", "ðŸ±", "ðŸ¼", "ðŸ¦Š", "ðŸ¸", "ðŸµ", "ðŸ¦‹", "ðŸ§",
        "ðŸ°", "ðŸ»", "ðŸ¨", "ðŸ¯", "ðŸ¦", "ðŸ®", "ðŸ·", "ðŸ™",
        "ðŸ¢", "ðŸ¬", "ðŸ³", "ðŸ¦„", "ðŸ", "ðŸ¦‰", "ðŸ¦œ", "ðŸ¥",
    ],
    "FOOD": [
        "ðŸŽ", "ðŸ•", "ðŸ”", "ðŸŸ", "ðŸ©", "ðŸ“", "ðŸ‰", "ðŸ¦",
        "ðŸŒ", "ðŸ‡", "ðŸ’", "ðŸ", "ðŸ¥­", "ðŸ‘", "ðŸª", "ðŸŽ‚",
        "ðŸ«", "ðŸ¿", "ðŸ¥¨", "ðŸ§", "ðŸ°", "ðŸ¥‘", "ðŸŒ®", "ðŸœ",
    ],
    "NATURE": [
        "ðŸŒ¸", "ðŸŒ»", "ðŸŒ¹", "ðŸŒˆ", "â­", "ðŸŒ™", "â˜€ï¸", "ðŸ€",
        "ðŸŒº", "ðŸŒ·", "ðŸŒ¼", "ðŸŒ³", "ðŸŒ´", "ðŸŒµ", "ðŸŒŠ", "ðŸ”¥",
        "â„ï¸", "â˜ï¸", "ðŸŒ¤ï¸", "ðŸŒ", "ðŸŒŽ", "ðŸŒŸ", "ðŸŒ±", "ðŸ",
    ],
    "SPORT": [
        "âš½", "ðŸ€", "ðŸ", "ðŸŽ¾", "ðŸ†", "ðŸ¥‡", "ðŸ¸", "ðŸš´",
        "ðŸ", "ðŸˆ", "âš¾", "ðŸ¥Ž", "ðŸ“", "ðŸ¥Š", "ðŸ¥‹", "â›³",
        "ðŸŠ", "ðŸš£", "ðŸ„", "ðŸ›¹", "ðŸŽ¯", "ðŸŽ³", "ðŸ‹ï¸", "ðŸ¤¸",
    ],
    "TRAVEL": [
        "ðŸš—", "ðŸš²", "âœˆï¸", "ðŸš€", "ðŸš†", "ðŸš¢", "ðŸ–ï¸", "ðŸ•ï¸",
        "ðŸš•", "ðŸšŒ", "ðŸšŽ", "ðŸï¸", "ðŸš", "ðŸš‚", "ðŸš¤", "â›µ",
        "ðŸ—½", "ðŸ—¼", "ðŸ°", "ðŸï¸", "ðŸŒ‹", "ðŸ›«", "ðŸ›¸", "ðŸš‰",
    ],
    "OBJECT": [
        "ðŸŽ§", "ðŸ“±", "ðŸ’»", "ðŸ“·", "ðŸŽ", "ðŸŽˆ", "ðŸ’¡", "âŒš",
        "ðŸ“š", "âœï¸", "ðŸ–Šï¸", "ðŸŽ¨", "ðŸŽ¸", "ðŸŽ®", "ðŸ§¸", "ðŸ”‘",
        "ðŸ’Ž", "ðŸ””", "ðŸ“Œ", "âœ‚ï¸", "ðŸ–¥ï¸", "ðŸ•¹ï¸", "ðŸª„", "ðŸŽ€",
    ],
}

EMOJI_CATEGORY_NAMES = list(EMOJI_CATEGORIES.keys())

selected_emoji_category = 0
selected_emoji = "ðŸ˜€"
pending_emoji = None

emoji_mode = False
emoji_picker_open = False

last_emoji_stamp_time = 0

# ---------------- EMOJI PICKER LAYOUT ----------------

EMOJI_PANEL_X = 730
EMOJI_PANEL_Y = 135
EMOJI_PANEL_WIDTH = 520
EMOJI_PANEL_HEIGHT = 465

EMOJI_CATEGORY_X = 740
EMOJI_CATEGORY_Y = 148
EMOJI_CATEGORY_WIDTH = 62
EMOJI_CATEGORY_HEIGHT = 38

EMOJI_GRID_X = 746
EMOJI_GRID_Y = 196

EMOJI_CELL_WIDTH = 120
EMOJI_CELL_HEIGHT = 64

EMOJI_VISIBLE_ROWS = 4
EMOJI_DISPLAY_SIZE = 32

emoji_scroll_row = 0

picker_hover_key = None
picker_hover_start = 0
picker_action_cooldown_until = 0

EMOJI_PREV_BUTTON = (688, 300, 726, 360)
EMOJI_NEXT_BUTTON = (1216, 300, 1254, 360)
EMOJI_CANCEL_BUTTON = (895, 472, 1055, 510)
EMOJI_CONFIRM_BUTTON = (1075, 472, 1235, 510)

_emoji_font_cache = {}


# ---------------- EMOJI FONT ----------------

def load_emoji_font(size):
    if not PIL_AVAILABLE:
        return None

    if size in _emoji_font_cache:
        return _emoji_font_cache[size]

    font_path = r"C:\Windows\Fonts\seguiemj.ttf"

    try:
        font = ImageFont.truetype(font_path, size)
    except OSError:
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default()

    _emoji_font_cache[size] = font
    return font


def draw_emoji_on_image(image_bgr, emoji, center, size):
    if not PIL_AVAILABLE:
        return

    x, y = center
    half = max(24, size)

    x1 = max(0, x - half)
    y1 = max(0, y - half)
    x2 = min(image_bgr.shape[1], x + half)
    y2 = min(image_bgr.shape[0], y + half)

    if x1 >= x2 or y1 >= y2:
        return

    roi = image_bgr[y1:y2, x1:x2]
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)

    pil_image = Image.fromarray(roi_rgb)
    draw = ImageDraw.Draw(pil_image)
    font = load_emoji_font(size)

    try:
        draw.text(
            (pil_image.width // 2, pil_image.height // 2),
            emoji,
            font=font,
            anchor="mm",
            embedded_color=True,
        )
    except TypeError:
        draw.text(
            (pil_image.width // 2, pil_image.height // 2),
            emoji,
            font=font,
            anchor="mm",
        )

    image_bgr[y1:y2, x1:x2] = cv2.cvtColor(
        np.array(pil_image),
        cv2.COLOR_RGB2BGR,
    )


# ---------------- SHAPE DRAWING ----------------

def get_star_points(cx, cy, rx, ry, num_points=5):
    pts = []
    inner_rx = rx * 0.45
    inner_ry = ry * 0.45
    total_vertices = num_points * 2
    start_angle = -math.pi / 2

    for i in range(total_vertices):
        angle = start_angle + (2 * math.pi * i / total_vertices)
        use_rx = rx if i % 2 == 0 else inner_rx
        use_ry = ry if i % 2 == 0 else inner_ry
        px = int(cx + use_rx * math.cos(angle))
        py = int(cy + use_ry * math.sin(angle))
        pts.append([px, py])

    return np.array(pts, dtype=np.int32).reshape((-1, 1, 2))


def get_regular_polygon_points(cx, cy, rx, ry, sides, start_angle=-math.pi / 2):
    pts = []
    for i in range(sides):
        angle = start_angle + (2 * math.pi * i / sides)
        px = int(cx + rx * math.cos(angle))
        py = int(cy + ry * math.sin(angle))
        pts.append([px, py])
    return np.array(pts, dtype=np.int32).reshape((-1, 1, 2))


def get_heart_points(cx, cy, rx, ry, steps=48):
    pts = []
    for i in range(steps):
        t = 2 * math.pi * i / steps
        hx = 16 * (math.sin(t) ** 3)
        hy = -(
            13 * math.cos(t)
            - 5 * math.cos(2 * t)
            - 2 * math.cos(3 * t)
            - math.cos(4 * t)
        )
        px = int(cx + (hx / 16.0) * rx)
        py = int(cy + (hy / 16.0) * ry)
        pts.append([px, py])
    return np.array(pts, dtype=np.int32).reshape((-1, 1, 2))


def get_cross_points(x1, y1, x2, y2, arm_ratio=0.34):
    left = min(x1, x2)
    right = max(x1, x2)
    top = min(y1, y2)
    bottom = max(y1, y2)

    w = max(6, right - left)
    h = max(6, bottom - top)

    arm_w = max(2, int(w * arm_ratio))
    arm_h = max(2, int(h * arm_ratio))

    lx = left + (w - arm_w) // 2
    rx = lx + arm_w
    ty = top + (h - arm_h) // 2
    by = ty + arm_h

    pts = [
        [lx, top],
        [rx, top],
        [rx, ty],
        [right, ty],
        [right, by],
        [rx, by],
        [rx, bottom],
        [lx, bottom],
        [lx, by],
        [left, by],
        [left, ty],
        [lx, ty],
    ]
    return np.array(pts, dtype=np.int32).reshape((-1, 1, 2))


def get_rounded_rect_points(x1, y1, x2, y2, radius_ratio=0.22, corner_steps=8):
    left = min(x1, x2)
    right = max(x1, x2)
    top = min(y1, y2)
    bottom = max(y1, y2)

    w = max(4, right - left)
    h = max(4, bottom - top)
    r = max(2, min(int(min(w, h) * radius_ratio), w // 2, h // 2))

    corners = [
        (right - r, bottom - r, 0.0, math.pi / 2),
        (left + r, bottom - r, math.pi / 2, math.pi),
        (left + r, top + r, math.pi, 1.5 * math.pi),
        (right - r, top + r, 1.5 * math.pi, 2.0 * math.pi),
    ]

    pts = []
    for cx, cy, start_a, end_a in corners:
        for step in range(corner_steps + 1):
            ang = start_a + (end_a - start_a) * (step / corner_steps)
            px = int(cx + r * math.cos(ang))
            py = int(cy + r * math.sin(ang))
            pts.append([px, py])

    return np.array(pts, dtype=np.int32).reshape((-1, 1, 2))


def get_speech_bubble_points(x1, y1, x2, y2, radius_ratio=0.18, corner_steps=6):
    left = min(x1, x2)
    right = max(x1, x2)
    top = min(y1, y2)
    bottom = max(y1, y2)

    w = max(10, right - left)
    h = max(10, bottom - top)

    tail_h = max(4, int(h * 0.22))
    box_bottom = max(top + 4, bottom - tail_h)
    box_h = max(4, box_bottom - top)

    r = max(2, min(int(min(w, box_h) * radius_ratio), w // 3, box_h // 3))

    tail_x1 = left + int(w * 0.22)
    tail_x2 = left + int(w * 0.38)
    tail_tip_x = left + int(w * 0.16)
    tail_tip_y = bottom

    pts = []

    for step in range(corner_steps + 1):
        ang = -math.pi / 2 + (math.pi / 2) * (step / corner_steps)
        pts.append([
            int((right - r) + r * math.cos(ang)),
            int((top + r) + r * math.sin(ang)),
        ])

    for step in range(corner_steps + 1):
        ang = 0.0 + (math.pi / 2) * (step / corner_steps)
        pts.append([
            int((right - r) + r * math.cos(ang)),
            int((box_bottom - r) + r * math.sin(ang)),
        ])

    pts.append([max(tail_x2, left + r), box_bottom])
    pts.append([tail_tip_x, tail_tip_y])
    pts.append([min(tail_x1, right - r), box_bottom])

    for step in range(corner_steps + 1):
        ang = math.pi / 2 + (math.pi / 2) * (step / corner_steps)
        pts.append([
            int((left + r) + r * math.cos(ang)),
            int((box_bottom - r) + r * math.sin(ang)),
        ])

    for step in range(corner_steps + 1):
        ang = math.pi + (math.pi / 2) * (step / corner_steps)
        pts.append([
            int((left + r) + r * math.cos(ang)),
            int((top + r) + r * math.sin(ang)),
        ])

    return np.array(pts, dtype=np.int32).reshape((-1, 1, 2))


def get_arc_points(x1, y1, x2, y2, start_deg=200.0, end_deg=340.0, steps=36):
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    rx = max(4.0, abs(x2 - x1) / 2.0)
    ry = max(4.0, abs(y2 - y1) / 2.0)

    start_rad = math.radians(start_deg)
    end_rad = math.radians(end_deg)

    pts = []
    for i in range(steps + 1):
        ang = start_rad + (end_rad - start_rad) * (i / steps)
        px = int(cx + rx * math.cos(ang))
        py = int(cy + ry * math.sin(ang))
        pts.append([px, py])

    return np.array(pts, dtype=np.int32).reshape((-1, 1, 2))


def draw_shape_on_image(
    image_bgr,
    shape_name,
    start_pt,
    end_pt,
    color,
    thickness,
    filled=False,
):
    x1, y1 = start_pt
    x2, y2 = end_pt
    use_fill = bool(filled and shape_name in CLOSED_SHAPES)
    thick = -1 if use_fill else max(1, int(thickness))

    if shape_name == "LINE":
        cv2.line(image_bgr, (x1, y1), (x2, y2), color, max(1, int(thickness)))

    elif shape_name == "RECT":
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, thick)

    elif shape_name == "SQUARE":
        dx = x2 - x1
        dy = y2 - y1
        side = max(abs(dx), abs(dy))
        sx = x1 + (side if dx >= 0 else -side)
        sy = y1 + (side if dy >= 0 else -side)
        cv2.rectangle(image_bgr, (x1, y1), (sx, sy), color, thick)

    elif shape_name == "CIRCLE":
        radius = max(1, int(math.hypot(x2 - x1, y2 - y1)))
        cv2.circle(image_bgr, (x1, y1), radius, color, thick)

    elif shape_name == "ELLIPSE":
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        ax = max(1, abs(x2 - x1) // 2)
        ay = max(1, abs(y2 - y1) // 2)
        cv2.ellipse(image_bgr, (cx, cy), (ax, ay), 0, 0, 360, color, thick)

    elif shape_name == "TRIANGLE":
        top_x = (x1 + x2) // 2
        pts = np.array(
            [[top_x, y1], [x1, y2], [x2, y2]], dtype=np.int32
        ).reshape((-1, 1, 2))
        if use_fill:
            cv2.fillPoly(image_bgr, [pts], color=color)
        else:
            cv2.polylines(
                image_bgr, [pts], isClosed=True, color=color, thickness=thick
            )

    elif shape_name == "RIGHT_TRI":
        pts = np.array(
            [[x1, y1], [x1, y2], [x2, y2]], dtype=np.int32
        ).reshape((-1, 1, 2))
        if use_fill:
            cv2.fillPoly(image_bgr, [pts], color=color)
        else:
            cv2.polylines(
                image_bgr, [pts], isClosed=True, color=color, thickness=thick
            )

    elif shape_name == "DIAMOND":
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        pts = np.array(
            [[cx, y1], [x2, cy], [cx, y2], [x1, cy]], dtype=np.int32
        ).reshape((-1, 1, 2))
        if use_fill:
            cv2.fillPoly(image_bgr, [pts], color=color)
        else:
            cv2.polylines(
                image_bgr, [pts], isClosed=True, color=color, thickness=thick
            )

    elif shape_name == "STAR":
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        rx = max(6, abs(x2 - x1) // 2)
        ry = max(6, abs(y2 - y1) // 2)
        star_pts = get_star_points(cx, cy, rx, ry, num_points=5)
        if use_fill:
            cv2.fillPoly(image_bgr, [star_pts], color=color)
        else:
            cv2.polylines(
                image_bgr, [star_pts], isClosed=True, color=color, thickness=thick
            )

    elif shape_name == "ARROW":
        cv2.arrowedLine(
            image_bgr,
            (x1, y1),
            (x2, y2),
            color,
            max(1, int(thickness)),
            tipLength=0.28,
        )

    elif shape_name == "PENTAGON":
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        rx = max(6, abs(x2 - x1) // 2)
        ry = max(6, abs(y2 - y1) // 2)
        pts = get_regular_polygon_points(cx, cy, rx, ry, 5)
        if use_fill:
            cv2.fillPoly(image_bgr, [pts], color=color)
        else:
            cv2.polylines(
                image_bgr, [pts], isClosed=True, color=color, thickness=thick
            )

    elif shape_name == "HEXAGON":
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        rx = max(6, abs(x2 - x1) // 2)
        ry = max(6, abs(y2 - y1) // 2)
        pts = get_regular_polygon_points(cx, cy, rx, ry, 6, start_angle=0.0)
        if use_fill:
            cv2.fillPoly(image_bgr, [pts], color=color)
        else:
            cv2.polylines(
                image_bgr, [pts], isClosed=True, color=color, thickness=thick
            )

    elif shape_name == "OCTAGON":
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        rx = max(6, abs(x2 - x1) // 2)
        ry = max(6, abs(y2 - y1) // 2)
        pts = get_regular_polygon_points(
            cx, cy, rx, ry, 8, start_angle=math.pi / 8
        )
        if use_fill:
            cv2.fillPoly(image_bgr, [pts], color=color)
        else:
            cv2.polylines(
                image_bgr, [pts], isClosed=True, color=color, thickness=thick
            )

    elif shape_name == "HEART":
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        rx = max(6, abs(x2 - x1) // 2)
        ry = max(6, abs(y2 - y1) // 2)
        pts = get_heart_points(cx, cy, rx, ry)
        if use_fill:
            cv2.fillPoly(image_bgr, [pts], color=color)
        else:
            cv2.polylines(
                image_bgr, [pts], isClosed=True, color=color, thickness=thick
            )

    elif shape_name == "CROSS":
        pts = get_cross_points(x1, y1, x2, y2)
        if use_fill:
            cv2.fillPoly(image_bgr, [pts], color=color)
        else:
            cv2.polylines(
                image_bgr, [pts], isClosed=True, color=color, thickness=thick
            )

    elif shape_name == "PARALLELOGRAM":
        left = min(x1, x2)
        right = max(x1, x2)
        top = min(y1, y2)
        bottom = max(y1, y2)
        shift = max(4, int((right - left) * 0.22))
        pts = np.array(
            [
                [left + shift, top],
                [right, top],
                [right - shift, bottom],
                [left, bottom],
            ],
            dtype=np.int32,
        ).reshape((-1, 1, 2))
        if use_fill:
            cv2.fillPoly(image_bgr, [pts], color=color)
        else:
            cv2.polylines(
                image_bgr, [pts], isClosed=True, color=color, thickness=thick
            )

    elif shape_name == "ROUND_RECT":
        pts = get_rounded_rect_points(x1, y1, x2, y2)
        if use_fill:
            cv2.fillPoly(image_bgr, [pts], color=color)
        else:
            cv2.polylines(
                image_bgr, [pts], isClosed=True, color=color, thickness=thick
            )

    elif shape_name == "ARC":
        pts = get_arc_points(x1, y1, x2, y2)
        cv2.polylines(
            image_bgr,
            [pts],
            isClosed=False,
            color=color,
            thickness=max(1, int(thickness)),
        )

    elif shape_name == "BUBBLE":
        pts = get_speech_bubble_points(x1, y1, x2, y2)
        if use_fill:
            cv2.fillPoly(image_bgr, [pts], color=color)
        else:
            cv2.polylines(
                image_bgr, [pts], isClosed=True, color=color, thickness=thick
            )


def draw_shape_card_icon(
    frame, shape_name, cx1, cy1, cx2, cy2, color, filled=False
):
    icon_top = cy1 + 4
    icon_bottom = cy2 - 16
    icon_height = max(12, icon_bottom - icon_top)
    center_x = (cx1 + cx2) // 2
    center_y = icon_top + icon_height // 2

    if shape_name == "CIRCLE":
        radius = max(5, min(18, icon_height // 2))
        thick = -1 if filled else 2
        cv2.circle(frame, (center_x, center_y), radius, color, thick)
        return

    if shape_name == "SQUARE":
        side = max(10, min(32, icon_height))
        sx1 = center_x - side // 2
        sy1 = center_y - side // 2
        sx2 = sx1 + side
        sy2 = sy1 + side
        thick = -1 if filled else 2
        cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), color, thick)
        return

    box_x1 = cx1 + 20
    box_x2 = cx2 - 20
    draw_shape_on_image(
        frame,
        shape_name,
        (box_x1, icon_top),
        (box_x2, icon_bottom),
        color,
        2,
        filled=filled,
    )


# ---------------- SHAPE PICKER UI ----------------

def draw_shape_picker(frame):
    if not shape_picker_open:
        return

    px1 = SHAPE_PANEL_X
    py1 = SHAPE_PANEL_Y
    px2 = px1 + SHAPE_PANEL_WIDTH
    py2 = py1 + SHAPE_PANEL_HEIGHT

    overlay = frame.copy()
    cv2.rectangle(overlay, (px1, py1), (px2, py2), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.94, frame, 0.06, 0, frame)
    cv2.rectangle(frame, (px1, py1), (px2, py2), (255, 255, 255), 2)

    fill_mode_label = "FILLED" if shape_filled else "OUTLINE"
    cv2.putText(
        frame,
        f"SHAPE PICKER [{fill_mode_label}]",
        (px1 + 10, py1 - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
    )

    for idx, s_name in enumerate(SHAPE_NAMES):
        row = idx // SHAPE_COLS
        col = idx % SHAPE_COLS

        cx1 = SHAPE_GRID_X + col * SHAPE_CELL_WIDTH
        cy1 = SHAPE_GRID_Y + row * SHAPE_CELL_HEIGHT
        cx2 = cx1 + SHAPE_CELL_WIDTH - 6
        cy2 = cy1 + SHAPE_CELL_HEIGHT - 5

        is_staged = s_name == pending_shape
        is_hovered = shape_hover_key == ("SHAPE", idx)

        fill_color = (
            (0, 120, 90)
            if is_staged
            else ((95, 95, 95) if is_hovered else (65, 65, 65))
        )
        border_color = (
            (0, 255, 0)
            if is_staged
            else ((0, 255, 255) if is_hovered else (180, 180, 180))
        )
        border_thick = 3 if (is_staged or is_hovered) else 1

        cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), fill_color, -1)
        cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), border_color, border_thick)

        draw_shape_card_icon(
            frame,
            s_name,
            cx1,
            cy1,
            cx2,
            cy2,
            (255, 255, 0),
            filled=shape_filled,
        )

        label_text = "PARALLELO" if s_name == "PARALLELOGRAM" else s_name
        cv2.putText(
            frame,
            label_text,
            (cx1 + 6, cy2 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (255, 255, 255),
            1,
        )

    staged_text = (
        f"READY: {pending_shape} | F: {fill_mode_label}"
        if pending_shape is not None
        else f"Hold shape, SELECT or CANCEL | F: {fill_mode_label}"
    )
    cv2.putText(
        frame,
        staged_text,
        (px1 + 12, py2 - 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (255, 255, 255),
        1,
    )

    cx1_b, cy1_b, cx2_b, cy2_b = SHAPE_CANCEL_BUTTON
    cancel_border = (
        (0, 255, 255)
        if shape_hover_key == ("CANCEL", 0)
        else (255, 255, 255)
    )
    cv2.rectangle(frame, (cx1_b, cy1_b), (cx2_b, cy2_b), (165, 45, 45), -1)
    cv2.rectangle(frame, (cx1_b, cy1_b), (cx2_b, cy2_b), cancel_border, 2)
    cv2.putText(
        frame,
        "CANCEL",
        (cx1_b + 48, cy1_b + 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        2,
    )

    bx1, by1, bx2, by2 = SHAPE_CONFIRM_BUTTON
    confirm_fill = (0, 175, 0) if pending_shape is not None else (65, 95, 65)
    confirm_border = (
        (0, 255, 255)
        if shape_hover_key == ("CONFIRM", 0)
        else (255, 255, 255)
    )

    cv2.rectangle(frame, (bx1, by1), (bx2, by2), confirm_fill, -1)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), confirm_border, 2)
    cv2.putText(
        frame,
        "SELECT SHAPE",
        (bx1 + 12, by1 + 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        2,
    )


def handle_shape_picker_selection(index_x, index_y):
    global selected_shape
    global pending_shape
    global shape_picker_open
    global active_tool
    global emoji_mode
    global shape_hover_key
    global shape_hover_start
    global shape_action_cooldown_until

    current_time = time.time()
    hover_key = None

    cx1_b, cy1_b, cx2_b, cy2_b = SHAPE_CANCEL_BUTTON
    if cx1_b <= index_x <= cx2_b and cy1_b <= index_y <= cy2_b:
        hover_key = ("CANCEL", 0)

    bx1, by1, bx2, by2 = SHAPE_CONFIRM_BUTTON
    if hover_key is None and bx1 <= index_x <= bx2 and by1 <= index_y <= by2:
        hover_key = ("CONFIRM", 0)

    elif (
        hover_key is None
        and SHAPE_GRID_X <= index_x < SHAPE_GRID_X + SHAPE_COLS * SHAPE_CELL_WIDTH
        and SHAPE_GRID_Y <= index_y < SHAPE_GRID_Y + 5 * SHAPE_CELL_HEIGHT
    ):
        col = int((index_x - SHAPE_GRID_X) // SHAPE_CELL_WIDTH)
        row = int((index_y - SHAPE_GRID_Y) // SHAPE_CELL_HEIGHT)
        idx = row * SHAPE_COLS + col
        if 0 <= col < SHAPE_COLS and 0 <= idx < len(SHAPE_NAMES):
            hover_key = ("SHAPE", idx)

    if hover_key is None:
        shape_hover_key = None
        return "HOLD SHAPE, SELECT OR CANCEL"

    if hover_key != shape_hover_key:
        shape_hover_key = hover_key
        shape_hover_start = current_time
        return "HOLD TO SELECT"

    if current_time < shape_action_cooldown_until:
        return "HOLD AGAIN TO SELECT"

    if current_time - shape_hover_start >= PICKER_SELECT_DELAY:
        if hover_key[0] == "SHAPE":
            pending_shape = SHAPE_NAMES[hover_key[1]]
            shape_hover_start = current_time
            shape_action_cooldown_until = current_time + PICKER_REARM_DELAY
            return f"READY: {pending_shape}"

        if hover_key[0] == "CANCEL":
            pending_shape = None
            shape_picker_open = False
            active_tool = previous_active_tool
            emoji_mode = previous_emoji_mode
            shape_hover_key = None
            shape_hover_start = 0
            shape_action_cooldown_until = 0
            return "SHAPE PICKER CANCELLED"

        if hover_key[0] == "CONFIRM":
            if pending_shape is None:
                shape_hover_start = current_time
                shape_action_cooldown_until = current_time + PICKER_REARM_DELAY
                return "CHOOSE A SHAPE FIRST"

            selected_shape = pending_shape
            active_tool = "SHAPES"
            emoji_mode = False
            shape_picker_open = False

            pending_shape = None
            shape_hover_key = None
            shape_hover_start = 0
            shape_action_cooldown_until = 0
            return "SHAPE SELECTED"

    return "HOLD TO SELECT"


# ---------------- HAND CONNECTIONS ----------------

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


# ---------------- DRAW HAND ----------------

def draw_hand_landmarks(frame, hand):
    h, w, _ = frame.shape
    points = []

    for landmark in hand:
        points.append((int(landmark.x * w), int(landmark.y * h)))

    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)

    for point in points:
        cv2.circle(frame, point, 4, (255, 0, 255), -1)


# ---------------- FINGER DETECTION ----------------

def fingers_up(hand):
    fingers = []
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]

    for tip, pip in zip(tips, pips):
        fingers.append(hand[tip].y < hand[pip].y)

    return fingers


# ---------------- TOOL SIZE CONTROL ----------------

def change_active_tool_size(direction):
    global BRUSH_THICKNESS
    global ERASER_THICKNESS
    global emoji_size

    if active_tool in ("BRUSH", "SHAPES"):
        BRUSH_THICKNESS = int(
            np.clip(
                BRUSH_THICKNESS + direction * SIZE_STEP,
                MIN_BRUSH_SIZE,
                MAX_BRUSH_SIZE,
            )
        )

    elif active_tool == "ERASER":
        ERASER_THICKNESS = int(
            np.clip(
                ERASER_THICKNESS + direction * SIZE_STEP,
                MIN_ERASER_SIZE,
                MAX_ERASER_SIZE,
            )
        )

    elif active_tool == "EMOJI":
        emoji_size = int(
            np.clip(
                emoji_size + direction * 4,
                MIN_EMOJI_SIZE,
                MAX_EMOJI_SIZE,
            )
        )


# ---------------- EMOJI PICKER DISPLAY ----------------

def draw_emoji_picker(frame):
    if not emoji_picker_open:
        return

    x1 = EMOJI_PANEL_X
    y1 = EMOJI_PANEL_Y
    x2 = x1 + EMOJI_PANEL_WIDTH
    y2 = y1 + EMOJI_PANEL_HEIGHT

    overlay = frame.copy()

    cv2.rectangle(overlay, (x1, y1), (x2, y2), (25, 25, 25), -1)

    cv2.addWeighted(overlay, 0.94, frame, 0.06, 0, frame)

    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

    emojis = EMOJI_CATEGORIES[EMOJI_CATEGORY_NAMES[selected_emoji_category]]
    total_rows = (len(emojis) + 3) // 4
    total_pages = max(
        1, (total_rows + EMOJI_VISIBLE_ROWS - 1) // EMOJI_VISIBLE_ROWS
    )
    current_page = (emoji_scroll_row // EMOJI_VISIBLE_ROWS) + 1

    cv2.putText(
        frame,
        f"EMOJI PICKER (PAGE {current_page}/{total_pages})",
        (x1 + 10, y1 - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
    )

    for i, category in enumerate(EMOJI_CATEGORY_NAMES):
        tx1 = EMOJI_CATEGORY_X + i * EMOJI_CATEGORY_WIDTH
        ty1 = EMOJI_CATEGORY_Y
        tx2 = tx1 + EMOJI_CATEGORY_WIDTH - 2
        ty2 = ty1 + EMOJI_CATEGORY_HEIGHT

        tab_color = (
            (0, 145, 220) if i == selected_emoji_category else (75, 75, 75)
        )

        cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), tab_color, -1)

        border_color = (
            (0, 255, 255)
            if picker_hover_key == ("CATEGORY", i)
            else (220, 220, 220)
        )
        border_thick = 2 if picker_hover_key == ("CATEGORY", i) else 1

        cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), border_color, border_thick)

        cv2.putText(
            frame,
            category,
            (tx1 + 3, ty1 + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.31,
            (255, 255, 255),
            1,
        )

    for i, emoji in enumerate(emojis):
        row = i // 4
        col = i % 4

        visible_row = row - emoji_scroll_row

        if visible_row < 0 or visible_row >= EMOJI_VISIBLE_ROWS:
            continue

        cell_x = EMOJI_GRID_X + col * EMOJI_CELL_WIDTH
        cell_y = EMOJI_GRID_Y + visible_row * EMOJI_CELL_HEIGHT

        is_staged = emoji == pending_emoji
        is_hovered = picker_hover_key == ("EMOJI", i)

        fill_color = (
            (0, 120, 90)
            if is_staged
            else ((95, 95, 95) if is_hovered else (65, 65, 65))
        )

        cv2.rectangle(
            frame,
            (cell_x, cell_y),
            (
                cell_x + EMOJI_CELL_WIDTH - 6,
                cell_y + EMOJI_CELL_HEIGHT - 5,
            ),
            fill_color,
            -1,
        )

        cell_border = (
            (0, 255, 0)
            if is_staged
            else ((0, 255, 255) if is_hovered else (180, 180, 180))
        )
        cell_thick = 3 if (is_staged or is_hovered) else 1

        cv2.rectangle(
            frame,
            (cell_x, cell_y),
            (
                cell_x + EMOJI_CELL_WIDTH - 6,
                cell_y + EMOJI_CELL_HEIGHT - 5,
            ),
            cell_border,
            cell_thick,
        )

        draw_emoji_on_image(
            frame,
            emoji,
            (
                cell_x + (EMOJI_CELL_WIDTH - 6) // 2,
                cell_y + (EMOJI_CELL_HEIGHT - 5) // 2,
            ),
            EMOJI_DISPLAY_SIZE,
        )

    pending_label = (
        f"READY: {pending_emoji}"
        if pending_emoji is not None
        else "Hold emoji, SELECT or CANCEL"
    )
    cv2.putText(
        frame,
        pending_label,
        (EMOJI_PANEL_X + 12, EMOJI_PANEL_Y + 432),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (255, 255, 255),
        1,
    )

    px1, py1, px2, py2 = EMOJI_PREV_BUTTON
    can_prev = emoji_scroll_row > 0
    prev_fill = (110, 110, 110) if can_prev else (50, 50, 50)
    prev_border = (
        (0, 255, 255) if picker_hover_key == ("PAGE", -1) else (255, 255, 255)
    )
    cv2.rectangle(frame, (px1, py1), (px2, py2), prev_fill, -1)
    cv2.rectangle(frame, (px1, py1), (px2, py2), prev_border, 2)
    cv2.putText(
        frame,
        "<",
        (px1 + 10, py1 + 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
    )

    nx1, ny1, nx2, ny2 = EMOJI_NEXT_BUTTON
    max_scroll_row = max(0, total_rows - EMOJI_VISIBLE_ROWS)
    can_next = emoji_scroll_row < max_scroll_row
    next_fill = (110, 110, 110) if can_next else (50, 50, 50)
    next_border = (
        (0, 255, 255) if picker_hover_key == ("PAGE", 1) else (255, 255, 255)
    )
    cv2.rectangle(frame, (nx1, ny1), (nx2, ny2), next_fill, -1)
    cv2.rectangle(frame, (nx1, ny1), (nx2, ny2), next_border, 2)
    cv2.putText(
        frame,
        ">",
        (nx1 + 10, ny1 + 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
    )

    cx1_b, cy1_b, cx2_b, cy2_b = EMOJI_CANCEL_BUTTON
    cancel_border = (
        (0, 255, 255)
        if picker_hover_key == ("CANCEL", 0)
        else (255, 255, 255)
    )
    cv2.rectangle(frame, (cx1_b, cy1_b), (cx2_b, cy2_b), (165, 45, 45), -1)
    cv2.rectangle(frame, (cx1_b, cy1_b), (cx2_b, cy2_b), cancel_border, 2)
    cv2.putText(
        frame,
        "CANCEL",
        (cx1_b + 38, cy1_b + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
    )

    bx1, by1, bx2, by2 = EMOJI_CONFIRM_BUTTON
    confirm_fill = (0, 175, 0) if pending_emoji is not None else (65, 95, 65)
    confirm_border = (
        (0, 255, 255)
        if picker_hover_key == ("CONFIRM", 0)
        else (255, 255, 255)
    )

    cv2.rectangle(frame, (bx1, by1), (bx2, by2), confirm_fill, -1)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), confirm_border, 2)
    cv2.putText(
        frame,
        "SELECT EMOJI",
        (bx1 + 12, by1 + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
    )


# ---------------- PICKER GESTURE ----------------

def handle_emoji_picker_selection(index_x, index_y):
    global selected_emoji_category
    global selected_emoji
    global pending_emoji
    global emoji_mode
    global emoji_picker_open
    global active_tool
    global emoji_scroll_row
    global picker_hover_key
    global picker_hover_start
    global picker_action_cooldown_until

    current_time = time.time()
    hover_key = None

    if (
        EMOJI_CATEGORY_Y
        <= index_y
        <= EMOJI_CATEGORY_Y + EMOJI_CATEGORY_HEIGHT
    ):
        for category_index in range(len(EMOJI_CATEGORY_NAMES)):
            tab_x1 = EMOJI_CATEGORY_X + category_index * EMOJI_CATEGORY_WIDTH
            tab_x2 = tab_x1 + EMOJI_CATEGORY_WIDTH - 2

            if tab_x1 <= index_x <= tab_x2:
                hover_key = ("CATEGORY", category_index)
                break

    px1, py1, px2, py2 = EMOJI_PREV_BUTTON
    if hover_key is None and px1 <= index_x <= px2 and py1 <= index_y <= py2:
        hover_key = ("PAGE", -1)

    nx1, ny1, nx2, ny2 = EMOJI_NEXT_BUTTON
    if hover_key is None and nx1 <= index_x <= nx2 and ny1 <= index_y <= ny2:
        hover_key = ("PAGE", 1)

    cx1_b, cy1_b, cx2_b, cy2_b = EMOJI_CANCEL_BUTTON
    if hover_key is None and cx1_b <= index_x <= cx2_b and cy1_b <= index_y <= cy2_b:
        hover_key = ("CANCEL", 0)

    bx1, by1, bx2, by2 = EMOJI_CONFIRM_BUTTON
    if hover_key is None and bx1 <= index_x <= bx2 and by1 <= index_y <= by2:
        hover_key = ("CONFIRM", 0)

    elif (
        hover_key is None
        and EMOJI_GRID_Y
        <= index_y
        < EMOJI_GRID_Y + EMOJI_VISIBLE_ROWS * EMOJI_CELL_HEIGHT
    ):
        col = (index_x - EMOJI_GRID_X) // EMOJI_CELL_WIDTH
        visible_row = (index_y - EMOJI_GRID_Y) // EMOJI_CELL_HEIGHT

        actual_row = int(visible_row + emoji_scroll_row)
        emoji_index = int(actual_row * 4 + col)

        emojis = EMOJI_CATEGORIES[
            EMOJI_CATEGORY_NAMES[selected_emoji_category]
        ]

        if 0 <= col < 4 and 0 <= emoji_index < len(emojis):
            hover_key = ("EMOJI", emoji_index)

    if hover_key is None:
        picker_hover_key = None
        return "HOLD EMOJI, SELECT OR CANCEL"

    if hover_key != picker_hover_key:
        picker_hover_key = hover_key
        picker_hover_start = current_time
        return "HOLD TO SELECT"

    if current_time < picker_action_cooldown_until:
        return "HOLD AGAIN TO SELECT"

    if current_time - picker_hover_start >= PICKER_SELECT_DELAY:
        if hover_key[0] == "PAGE":
            emojis = EMOJI_CATEGORIES[
                EMOJI_CATEGORY_NAMES[selected_emoji_category]
            ]
            total_rows = (len(emojis) + 3) // 4
            max_scroll_row = max(0, total_rows - EMOJI_VISIBLE_ROWS)

            emoji_scroll_row = int(
                np.clip(
                    emoji_scroll_row + hover_key[1] * EMOJI_VISIBLE_ROWS,
                    0,
                    max_scroll_row,
                )
            )

            picker_hover_start = current_time
            picker_action_cooldown_until = current_time + PICKER_REARM_DELAY
            return "PREVIOUS PAGE" if hover_key[1] < 0 else "NEXT PAGE"

        if hover_key[0] == "CATEGORY":
            selected_emoji_category = hover_key[1]
            emoji_scroll_row = 0

            picker_hover_start = current_time
            picker_action_cooldown_until = current_time + PICKER_REARM_DELAY
            return "CATEGORY SELECTED"

        if hover_key[0] == "EMOJI":
            emojis = EMOJI_CATEGORIES[
                EMOJI_CATEGORY_NAMES[selected_emoji_category]
            ]
            pending_emoji = emojis[hover_key[1]]

            picker_hover_start = current_time
            picker_action_cooldown_until = current_time + PICKER_REARM_DELAY
            return f"READY TO SELECT: {pending_emoji}"

        if hover_key[0] == "CANCEL":
            pending_emoji = None
            emoji_picker_open = False
            active_tool = previous_active_tool
            emoji_mode = previous_emoji_mode
            picker_hover_key = None
            picker_hover_start = 0
            picker_action_cooldown_until = 0
            return "EMOJI PICKER CANCELLED"

        if hover_key[0] == "CONFIRM":
            if pending_emoji is None:
                picker_hover_start = current_time
                picker_action_cooldown_until = current_time + PICKER_REARM_DELAY
                return "CHOOSE AN EMOJI FIRST"

            selected_emoji = pending_emoji
            emoji_mode = True
            active_tool = "EMOJI"
            emoji_picker_open = False

            pending_emoji = None
            picker_hover_key = None
            picker_hover_start = 0
            picker_action_cooldown_until = 0

            return "EMOJI SELECTED"

    return "HOLD TO SELECT"


# ---------------- MAIN ----------------

if not PIL_AVAILABLE:
    print("Emoji feature needs Pillow.")
    print(r".\handTrackingEnv\Scripts\python.exe -m pip install pillow")

if not cap.isOpened():
    print("Warning: Could not open camera index 0.")

try:
    with HandLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            success, frame = cap.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (CAMERA_WIDTH, CAMERA_HEIGHT))

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb,
            )

            timestamp = int(time.monotonic() * 1000)

            result = landmarker.detect_for_video(mp_image, timestamp)

            gesture_text = "NO HAND"
            mode_text = "IDLE"

            # ---------------- HAND DETECTED ----------------

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                draw_hand_landmarks(frame, hand)

                h, w, _ = frame.shape

                index_tip = hand[8]
                thumb_tip = hand[4]

                index_x = int(index_tip.x * w)
                index_y = int(index_tip.y * h)

                thumb_x = int(thumb_tip.x * w)
                thumb_y = int(thumb_tip.y * h)

                current_point = (index_x, index_y)

                finger_states = fingers_up(hand)

                index_up = finger_states[0]
                middle_up = finger_states[1]
                ring_up = finger_states[2]
                pinky_up = finger_states[3]

                pinch_distance = np.sqrt(
                    (index_x - thumb_x) ** 2 + (index_y - thumb_y) ** 2
                )

                is_pinching = pinch_distance < PINCH_THRESHOLD

                thumb_open_distance = np.sqrt(
                    ((hand[4].x - hand[5].x) * w) ** 2
                    + ((hand[4].y - hand[5].y) * h) ** 2
                )

                thumb_up = thumb_open_distance > THUMB_OPEN_THRESHOLD

                index_only = (
                    index_up
                    and not middle_up
                    and not ring_up
                    and not pinky_up
                )

                two_finger_select = (
                    index_up
                    and middle_up
                    and not ring_up
                    and not pinky_up
                )

                size_gesture_ready = (
                    time.time() - last_size_change_time
                    >= SIZE_GESTURE_COOLDOWN
                )

                on_brush_button = (
                    BRUSH_BUTTON[0] <= index_x <= BRUSH_BUTTON[2]
                    and BRUSH_BUTTON[1] <= index_y <= BRUSH_BUTTON[3]
                )

                on_eraser_button = (
                    ERASER_BUTTON[0] <= index_x <= ERASER_BUTTON[2]
                    and ERASER_BUTTON[1] <= index_y <= ERASER_BUTTON[3]
                )

                on_emoji_button = (
                    EMOJI_BUTTON[0] <= index_x <= EMOJI_BUTTON[2]
                    and EMOJI_BUTTON[1] <= index_y <= EMOJI_BUTTON[3]
                )

                on_shapes_button = (
                    SHAPES_BUTTON[0] <= index_x <= SHAPES_BUTTON[2]
                    and SHAPES_BUTTON[1] <= index_y <= SHAPES_BUTTON[3]
                )

                on_undo_button = (
                    UNDO_BUTTON[0] <= index_x <= UNDO_BUTTON[2]
                    and UNDO_BUTTON[1] <= index_y <= UNDO_BUTTON[3]
                )

                on_any_tool_button = (
                    on_brush_button
                    or on_eraser_button
                    or on_emoji_button
                    or on_shapes_button
                    or on_undo_button
                )

                # ---------------- SHAPE PICKER ----------------

                if shape_picker_open:
                    previous_point = None
                    smoothed_point = None
                    shape_start_point = None
                    shape_current_point = None
                    shape_hold_progress = 0.0
                    stroke_snapshot_saved = False

                    if index_only:
                        gesture_text = handle_shape_picker_selection(
                            index_x, index_y
                        )
                        mode_text = "SHAPE PICKER"
                    else:
                        gesture_text = "INDEX FINGER ONLY IN PICKER"
                        mode_text = "SHAPE PICKER"
                        shape_hover_key = None
                        shape_action_cooldown_until = 0

                # ---------------- EMOJI PICKER ----------------

                elif emoji_picker_open:
                    previous_point = None
                    smoothed_point = None
                    shape_start_point = None
                    shape_current_point = None
                    shape_hold_progress = 0.0
                    stroke_snapshot_saved = False

                    if index_only:
                        gesture_text = handle_emoji_picker_selection(
                            index_x, index_y
                        )
                        mode_text = "EMOJI PICKER"
                    else:
                        gesture_text = "INDEX FINGER ONLY IN PICKER"
                        mode_text = "EMOJI PICKER"
                        picker_hover_key = None
                        picker_action_cooldown_until = 0

                # ---------------- TOOL SELECTION ----------------

                elif two_finger_select and on_any_tool_button:
                    now_btn = time.time()
                    if on_undo_button:
                        if (
                            not tool_button_latched
                            or now_btn - last_undo_gesture_time
                            >= UNDO_GESTURE_COOLDOWN
                        ):
                            if perform_undo():
                                gesture_text = f"UNDO DONE ({len(undo_stack)} LEFT)"
                                mode_text = "UNDO APPLIED"
                            else:
                                gesture_text = "NOTHING TO UNDO"
                                mode_text = "UNDO EMPTY"
                            last_undo_gesture_time = now_btn
                            tool_button_latched = True
                    elif not tool_button_latched:
                        if on_brush_button:
                            active_tool = "BRUSH"
                            emoji_mode = False
                            emoji_picker_open = False
                            shape_picker_open = False
                            gesture_text = "BRUSH SELECTED"
                            mode_text = "BRUSH SELECTED"

                        elif on_eraser_button:
                            active_tool = "ERASER"
                            emoji_mode = False
                            emoji_picker_open = False
                            shape_picker_open = False
                            gesture_text = "ERASER SELECTED"
                            mode_text = "ERASER SELECTED"

                        elif on_emoji_button:
                            if PIL_AVAILABLE:
                                if active_tool != "EMOJI":
                                    previous_active_tool = active_tool
                                    previous_emoji_mode = emoji_mode
                                active_tool = "EMOJI"
                                emoji_mode = False
                                emoji_picker_open = True
                                shape_picker_open = False
                                pending_emoji = None
                                emoji_scroll_row = 0
                                picker_hover_key = None
                                picker_hover_start = 0
                                picker_action_cooldown_until = 0
                                gesture_text = "EMOJI PICKER OPEN"
                                mode_text = "EMOJI SELECTED"
                            else:
                                gesture_text = "INSTALL PILLOW"
                                mode_text = "EMOJI SELECTED"

                        elif on_shapes_button:
                            if active_tool != "SHAPES":
                                previous_active_tool = active_tool
                                previous_emoji_mode = emoji_mode
                            active_tool = "SHAPES"
                            emoji_mode = False
                            emoji_picker_open = False
                            shape_picker_open = True
                            pending_shape = None
                            shape_hover_key = None
                            shape_hover_start = 0
                            shape_action_cooldown_until = 0
                            gesture_text = "SHAPE PICKER OPEN"
                            mode_text = "SHAPES SELECTED"

                        tool_button_latched = True

                    previous_point = None
                    smoothed_point = None
                    shape_start_point = None
                    shape_current_point = None
                    shape_hold_progress = 0.0
                    stroke_snapshot_saved = False

                else:
                    if not on_any_tool_button:
                        tool_button_latched = False

                    # ---------------- INCREASE SIZE ----------------

                    if (
                        index_up
                        and thumb_up
                        and not middle_up
                        and not ring_up
                        and not pinky_up
                        and pinch_distance > THUMB_OPEN_THRESHOLD
                    ):
                        gesture_text = "INDEX + THUMB OPEN"
                        mode_text = f"{active_tool} SIZE +"

                        if size_gesture_ready:
                            change_active_tool_size(+1)
                            last_size_change_time = time.time()

                        previous_point = None
                        smoothed_point = None
                        shape_start_point = None
                        shape_current_point = None
                        shape_hold_progress = 0.0
                        stroke_snapshot_saved = False

                    # ---------------- DECREASE SIZE ----------------

                    elif (
                        is_pinching
                        and not middle_up
                        and not ring_up
                        and not pinky_up
                    ):
                        gesture_text = "INDEX + THUMB CLOSE"
                        mode_text = f"{active_tool} SIZE -"

                        if size_gesture_ready:
                            change_active_tool_size(-1)
                            last_size_change_time = time.time()

                        previous_point = None
                        smoothed_point = None
                        shape_start_point = None
                        shape_current_point = None
                        shape_hold_progress = 0.0
                        stroke_snapshot_saved = False

                    # ---------------- COLOR SELECTION ----------------

                    elif two_finger_select:
                        gesture_text = "TWO FINGERS"
                        mode_text = "COLOR SELECT"

                        previous_point = None
                        smoothed_point = None
                        shape_start_point = None
                        shape_current_point = None
                        shape_hold_progress = 0.0
                        stroke_snapshot_saved = False

                        if (
                            PALETTE_START_Y
                            <= index_y
                            <= PALETTE_START_Y + PALETTE_HEIGHT
                        ):
                            for i in range(len(COLORS)):
                                x1 = PALETTE_START_X + i * PALETTE_SPACING
                                x2 = x1 + PALETTE_WIDTH

                                if x1 <= index_x <= x2:
                                    selected_color = i
                                    break

                    # ---------------- DRAW / ERASE / EMOJI / SHAPES ----------------

                    elif index_only:
                        if smoothed_point is None:
                            smoothed_point = np.array(
                                current_point, dtype=float
                            )
                        else:
                            smoothed_point = (
                                SMOOTHING_ALPHA * np.array(current_point)
                                + (1 - SMOOTHING_ALPHA) * smoothed_point
                            )

                        point = tuple(np.array(smoothed_point, dtype=int))

                        if active_tool == "SHAPES":
                            stroke_snapshot_saved = False
                            now_ts = time.time()
                            if now_ts < shape_cooldown_until:
                                gesture_text = "SHAPE COOLDOWN"
                                mode_text = f"SHAPE ({selected_shape})"
                                shape_start_point = None
                                shape_current_point = None
                                shape_hold_progress = 0.0
                            else:
                                gesture_text = f"SHAPE: {selected_shape}"
                                mode_text = f"SHAPE ({selected_shape})"

                                if shape_start_point is None:
                                    shape_start_point = point
                                    shape_current_point = point
                                    shape_hold_start = now_ts
                                    shape_hold_progress = 0.0
                                else:
                                    moved = np.linalg.norm(
                                        np.array(point)
                                        - np.array(shape_current_point)
                                    )
                                    shape_current_point = point
                                    span_dist = np.linalg.norm(
                                        np.array(shape_current_point)
                                        - np.array(shape_start_point)
                                    )
                                    if moved > SHAPE_SHAKE_TOLERANCE:
                                        shape_hold_start = now_ts
                                        shape_hold_progress = 0.0
                                    elif span_dist >= SHAPE_MIN_SIZE_DIST:
                                        held_elapsed = (
                                            now_ts - shape_hold_start
                                        )
                                        shape_hold_progress = min(
                                            1.0,
                                            held_elapsed
                                            / SHAPE_COMMIT_HOLD_DELAY,
                                        )
                                        if shape_hold_progress >= 1.0:
                                            save_undo_state()
                                            draw_shape_on_image(
                                                canvas,
                                                selected_shape,
                                                shape_start_point,
                                                shape_current_point,
                                                DRAW_COLORS[selected_color],
                                                BRUSH_THICKNESS,
                                                filled=shape_filled,
                                            )
                                            gesture_text = (
                                                f"SHAPE: {selected_shape} FIXED"
                                            )
                                            shape_start_point = None
                                            shape_current_point = None
                                            shape_hold_progress = 0.0
                                            shape_cooldown_until = (
                                                now_ts
                                                + SHAPE_POST_COMMIT_COOLDOWN
                                            )
                                    else:
                                        shape_hold_start = now_ts
                                        shape_hold_progress = 0.0

                            previous_point = None

                        elif active_tool == "EMOJI" and emoji_mode:
                            stroke_snapshot_saved = False
                            gesture_text = "INDEX: STAMP EMOJI"
                            mode_text = f"EMOJI SIZE: {emoji_size}"

                            if time.time() - last_emoji_stamp_time >= 0.45:
                                save_undo_state()
                                draw_emoji_on_image(
                                    canvas,
                                    selected_emoji,
                                    point,
                                    emoji_size,
                                )
                                last_emoji_stamp_time = time.time()

                            previous_point = None
                            smoothed_point = None
                            shape_start_point = None
                            shape_current_point = None
                            shape_hold_progress = 0.0

                        else:
                            gesture_text = "INDEX DRAW"
                            mode_text = active_tool
                            shape_start_point = None
                            shape_current_point = None
                            shape_hold_progress = 0.0

                            if not stroke_snapshot_saved:
                                save_undo_state()
                                stroke_snapshot_saved = True

                            if active_tool == "BRUSH":
                                thickness = BRUSH_THICKNESS
                                draw_color = DRAW_COLORS[selected_color]
                            else:
                                thickness = ERASER_THICKNESS
                                draw_color = (0, 0, 0)

                            if previous_point is not None:
                                jump_distance = np.linalg.norm(
                                    np.array(point) - np.array(previous_point)
                                )

                                if jump_distance < MAX_JUMP_DISTANCE:
                                    cv2.line(
                                        canvas,
                                        previous_point,
                                        point,
                                        draw_color,
                                        thickness,
                                    )

                            cv2.circle(
                                canvas,
                                point,
                                max(1, thickness // 2),
                                draw_color,
                                -1,
                            )

                            previous_point = point

                    # ---------------- CLOSED FIST ----------------

                    elif (
                        not index_up
                        and not middle_up
                        and not ring_up
                        and not pinky_up
                    ):
                        gesture_text = "CLOSED FIST"
                        mode_text = "PAUSE"

                        previous_point = None
                        smoothed_point = None
                        shape_start_point = None
                        shape_current_point = None
                        shape_hold_progress = 0.0
                        stroke_snapshot_saved = False

                    # ---------------- IDLE ----------------

                    else:
                        gesture_text = "IDLE"
                        mode_text = "IDLE"

                        previous_point = None
                        smoothed_point = None
                        shape_start_point = None
                        shape_current_point = None
                        shape_hold_progress = 0.0
                        stroke_snapshot_saved = False

            else:
                previous_point = None
                smoothed_point = None
                shape_start_point = None
                shape_current_point = None
                shape_hold_progress = 0.0
                stroke_snapshot_saved = False
                tool_button_latched = False

                picker_hover_key = None
                picker_action_cooldown_until = 0
                shape_hover_key = None
                shape_action_cooldown_until = 0

            # ---------------- CANVAS OVERLAY ----------------

            frame = cv2.add(frame, canvas)

            # Live shape rubber-band preview while dragging + hold progress ring
            if (
                active_tool == "SHAPES"
                and shape_start_point is not None
                and shape_current_point is not None
            ):
                cv2.circle(frame, shape_start_point, 5, (0, 255, 255), -1)
                draw_shape_on_image(
                    frame,
                    selected_shape,
                    shape_start_point,
                    shape_current_point,
                    DRAW_COLORS[selected_color],
                    BRUSH_THICKNESS,
                    filled=shape_filled,
                )

                cv2.circle(
                    frame, shape_current_point, 18, (120, 120, 120), 2
                )
                if shape_hold_progress > 0.0:
                    end_angle = int(-90 + 360 * shape_hold_progress)
                    cv2.ellipse(
                        frame,
                        shape_current_point,
                        (18, 18),
                        0,
                        -90,
                        end_angle,
                        (0, 255, 0),
                        3,
                    )

            # ---------------- PALETTE DISPLAY ----------------

            for i, color in enumerate(COLORS):
                x1 = PALETTE_START_X + i * PALETTE_SPACING
                y1 = PALETTE_START_Y

                x2 = x1 + PALETTE_WIDTH
                y2 = y1 + PALETTE_HEIGHT

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
                border_color = (180, 180, 180) if i == 9 else (0, 0, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 2)

                if i == selected_color:
                    cv2.rectangle(
                        frame,
                        (x1 - 4, y1 - 4),
                        (x2 + 4, y2 + 4),
                        (255, 255, 255),
                        4,
                    )

                cv2.putText(
                    frame,
                    COLOR_NAMES[i],
                    (x1 + 3, y2 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 255, 255),
                    1,
                )

            # ---------------- FIVE TOOL BUTTONS ----------------

            brush_color = (
                (0, 180, 0) if active_tool == "BRUSH" else (65, 65, 65)
            )
            eraser_color = (
                (0, 140, 255) if active_tool == "ERASER" else (65, 65, 65)
            )
            emoji_button_color = (
                (180, 0, 180) if active_tool == "EMOJI" else (65, 65, 65)
            )
            shapes_button_color = (
                (210, 130, 0) if active_tool == "SHAPES" else (65, 65, 65)
            )
            undo_button_color = (
                (0, 165, 220)
                if time.time() < undo_feedback_until
                else ((95, 95, 130) if undo_stack else (50, 50, 50))
            )

            buttons = [
                (BRUSH_BUTTON, brush_color, "BRUSH"),
                (ERASER_BUTTON, eraser_color, "ERASER"),
                (EMOJI_BUTTON, emoji_button_color, "EMOJI"),
                (SHAPES_BUTTON, shapes_button_color, "SHAPES"),
                (UNDO_BUTTON, undo_button_color, "UNDO"),
            ]

            for button, color, label in buttons:
                cv2.rectangle(
                    frame,
                    (button[0], button[1]),
                    (button[2], button[3]),
                    color,
                    -1,
                )
                cv2.rectangle(
                    frame,
                    (button[0], button[1]),
                    (button[2], button[3]),
                    (255, 255, 255),
                    2,
                )

                text_size = cv2.getTextSize(
                    label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    2,
                )[0]

                text_x = (
                    button[0] + (button[2] - button[0] - text_size[0]) // 2
                )

                cv2.putText(
                    frame,
                    label,
                    (text_x, button[1] + 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (255, 255, 255),
                    2,
                )

            # ---------------- STATUS PANEL ----------------

            cv2.rectangle(
                frame,
                (10, 190),
                (455, 390),
                (30, 30, 30),
                -1,
            )

            cv2.putText(
                frame,
                "ADVANCED VIRTUAL PAINT",
                (20, 220),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                f"GESTURE: {gesture_text}",
                (20, 255),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                frame,
                f"MODE: {mode_text}",
                (20, 285),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2,
            )

            cv2.putText(
                frame,
                f"BRUSH: {BRUSH_THICKNESS}",
                (20, 315),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                f"ERASER: {ERASER_THICKNESS}",
                (20, 340),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                f"EMOJI: {emoji_size} | UNDO: {len(undo_stack)}",
                (215, 340),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 255),
                2,
            )

            fill_status = "FILLED" if shape_filled else "OUTLINE"
            cv2.putText(
                frame,
                f"ACTIVE: {active_tool} ({selected_shape} | {fill_status})",
                (20, 370),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 200, 255),
                2,
            )

            # ---------------- PICKERS ----------------

            if shape_picker_open:
                draw_shape_picker(frame)

            elif emoji_picker_open:
                draw_emoji_picker(frame)

            if emoji_mode and not emoji_picker_open:
                cv2.putText(
                    frame,
                    f"EMOJI SIZE: {emoji_size}",
                    (860, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60,
                    (0, 255, 255),
                    2,
                )

            elif active_tool == "SHAPES" and not shape_picker_open:
                cv2.putText(
                    frame,
                    f"SHAPE: {selected_shape} ({fill_status}) | THICK: {BRUSH_THICKNESS}",
                    (700, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (0, 255, 255),
                    2,
                )

            # ---------------- FPS ----------------

            current_time = time.time()
            elapsed = current_time - prev_time

            if elapsed > 0:
                fps = 1 / elapsed

            prev_time = current_time

            cv2.putText(
                frame,
                f"FPS: {int(fps)}",
                (1130, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            # ---------------- CONTROLS ----------------

            cv2.putText(
                frame,
                "2 FINGERS: TOOL/COLOR/UNDO | 1 FINGER: DRAW/SHAPE | F: FILL",
                (215, 650),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                "Z: UNDO | C: CLEAR | S: SAVE | E: EMOJI | B: BRUSH | Q: QUIT",
                (240, 680),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                2,
            )

            # ---------------- DISPLAY ----------------

            cv2.imshow("ADVANCED VIRTUAL PAINT", frame)

            key = cv2.waitKey(1) & 0xFF

            # UNDO

            if key in (ord("z"), ord("Z")):
                perform_undo()

            # TOGGLE SHAPE FILL (OUTLINE / FILLED)

            elif key in (ord("f"), ord("F")):
                shape_filled = not shape_filled

            # BRUSH SIZE

            elif key in (ord("+"), ord("=")):
                BRUSH_THICKNESS = min(
                    MAX_BRUSH_SIZE,
                    BRUSH_THICKNESS + SIZE_STEP,
                )

            elif key in (ord("-"), ord("_")):
                BRUSH_THICKNESS = max(
                    MIN_BRUSH_SIZE,
                    BRUSH_THICKNESS - SIZE_STEP,
                )

            # ERASER SIZE

            elif key == ord("]"):
                ERASER_THICKNESS = min(
                    MAX_ERASER_SIZE,
                    ERASER_THICKNESS + SIZE_STEP,
                )

            elif key == ord("["):
                ERASER_THICKNESS = max(
                    MIN_ERASER_SIZE,
                    ERASER_THICKNESS - SIZE_STEP,
                )

            # OPEN / CLOSE EMOJI PICKER

            elif key == ord("e"):
                if PIL_AVAILABLE:
                    if not emoji_picker_open:
                        if active_tool != "EMOJI":
                            previous_active_tool = active_tool
                            previous_emoji_mode = emoji_mode
                        emoji_picker_open = True
                        shape_picker_open = False
                        pending_emoji = None
                        picker_hover_key = None
                        picker_hover_start = 0
                        picker_action_cooldown_until = 0
                        previous_point = None
                        smoothed_point = None
                        active_tool = "EMOJI"
                        emoji_mode = False
                        emoji_scroll_row = 0
                    else:
                        emoji_picker_open = False
                        pending_emoji = None
                        picker_hover_key = None
                        picker_hover_start = 0
                        picker_action_cooldown_until = 0
                        previous_point = None
                        smoothed_point = None
                        active_tool = previous_active_tool
                        emoji_mode = previous_emoji_mode

            # RETURN TO BRUSH

            elif key == ord("b"):
                active_tool = "BRUSH"
                previous_active_tool = "BRUSH"
                emoji_mode = False
                previous_emoji_mode = False
                emoji_picker_open = False
                shape_picker_open = False
                pending_emoji = None
                pending_shape = None

                previous_point = None
                smoothed_point = None

            # EMOJI SIZE

            elif key == ord("."):
                emoji_size = min(
                    MAX_EMOJI_SIZE,
                    emoji_size + 8,
                )

            elif key == ord(","):
                emoji_size = max(
                    MIN_EMOJI_SIZE,
                    emoji_size - 8,
                )

            # CLEAR

            elif key == ord("c"):
                if np.any(canvas):
                    save_undo_state()
                canvas[:] = 0
                previous_point = None
                smoothed_point = None
                shape_start_point = None
                shape_current_point = None
                shape_hold_progress = 0.0
                stroke_snapshot_saved = False

            # SAVE

            elif key == ord("s"):
                stamp_ms = int(time.time() * 1000)
                filename = os.path.join(
                    SAVE_FOLDER,
                    f"artwork_{stamp_ms}.png",
                )

                if cv2.imwrite(filename, canvas):
                    print("Artwork saved:", filename)
                else:
                    print("Failed to save artwork:", filename)

            # QUIT

            elif key == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

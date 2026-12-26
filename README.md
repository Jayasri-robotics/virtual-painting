# Virtual Painting System

A real-time, gesture-controlled virtual painting system built with Python, OpenCV, and MediaPipe. The application uses webcam-based hand tracking to let users draw, select colors, adjust brush and eraser sizes, create shapes, and stamp emojis on a digital canvas.

## Project Overview

The system explores touchless human-computer interaction (HCI) using computer vision and hand landmark detection. It processes webcam frames, tracks finger positions, and maps recognized gestures to drawing and tool-selection commands.

The interactive interface combines a color palette, brush and eraser tools, shape previews, emoji selection, undo, and PNG artwork saving in a single application. Users can interact with the canvas without a physical mouse or touchscreen.

## Key Features

- Real-time hand landmark detection and tracking
- Gesture-controlled drawing and color selection
- Adjustable brush and eraser sizes
- Interactive shape drawing with preview
- Shape fill toggle
- Emoji selection and stamping
- Undo and clear canvas operations
- PNG artwork saving
- Gesture-based tool selection
- Drawing pause using a closed fist
- Real-time webcam interface

## Technologies Used

- Python
- OpenCV
- MediaPipe
- NumPy
- Pillow

## Gesture Controls

| Gesture | Function |
| --- | --- |
| Index finger raised | Draw on the canvas |
| Index and middle fingers raised | Select colors and tools |
| Closed fist | Pause drawing |
| Index finger and thumb movement | Adjust active tool size |

## Keyboard Controls

| Key | Function |
| --- | --- |
| `c` | Clear canvas |
| `z` | Undo |
| `s` | Save artwork |
| `q` | Quit application |
| `+` / `-` | Adjust brush size |
| `]` / `[` | Adjust eraser size |
| `e` | Open emoji picker |
| `b` | Select brush |
| `f` | Toggle shape fill |
| `.` / `,` | Adjust emoji size |

## Project Structure

```text
virtual-painting/
├── README.md
├── requirements.txt
└── Virtual-Painting/
    ├── virtual_paint.py
    ├── README.md
    └── docs/
        └── screenshots/
            ├── image-13.webp
            ├── image-21.webp
            ├── image-27.webp
            ├── sample-artwork.png
            └── handwriting-artwork.png
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Jayasri-robotics/virtual-painting.git
cd virtual-painting
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Navigate to the application folder

```bash
cd Virtual-Painting
```

### 4. Download the hand tracking model

Download [hand_landmarker.task](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) and place it alongside `virtual_paint.py` in the `Virtual-Painting` folder.

### 5. Run the application

```bash
python virtual_paint.py
```

## Requirements

- Python 3
- A webcam
- A computer with a supported operating system
- MediaPipe Hand Landmarker model (`hand_landmarker.task`)
- Python dependencies listed in `requirements.txt`

Install the Python dependencies using:

```bash
pip install -r requirements.txt
```

## 📸 Application Screenshots

### Application Dashboard

![Application Dashboard](Virtual-Painting/docs/screenshots/image-13.webp)

### Emoji Picker

![Emoji Picker](Virtual-Painting/docs/screenshots/image-21.webp)

### Shape Picker

![Shape Picker](Virtual-Painting/docs/screenshots/image-27.webp)

## 🎨 Sample Artwork

### Shape and Emoji Composition

![Sample Artwork](Virtual-Painting/docs/screenshots/sample-artwork.png)

### Handwriting and Emoji Stamping

![Handwriting Artwork](Virtual-Painting/docs/screenshots/handwriting-artwork.png)

## Project Status

Functional prototype with real-time gesture recognition and interactive drawing tools.

## Future Improvements

- Additional gesture customization
- Improved tracking under varying lighting conditions
- More drawing and annotation tools
- Quantitative evaluation of gesture recognition accuracy

## Author

**Jayasri**  
Robotics and Automation Engineering Student

[GitHub Profile](https://github.com/Jayasri-robotics)
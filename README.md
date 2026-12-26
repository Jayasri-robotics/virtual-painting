# Virtual Painting System

A real-time, gesture-controlled virtual painting application built using Python, OpenCV and MediaPipe. The system allows users to draw, select colors, adjust tools and create shapes using hand gestures captured through a webcam.

## Project Overview

This project explores human-computer interaction through computer vision and hand landmark tracking. It translates hand gestures into drawing commands, enabling users to interact with a digital canvas without a physical mouse or touchscreen.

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
Virtual-Painting/
├── virtual_paint.py
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Jayasri-robotics/virtual-painting.git
```

### 2. Navigate to the project folder

```bash
cd virtual-painting
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the hand tracking model

Download [hand_landmarker.task](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) and place it in the project folder alongside `virtual_paint.py`.

### 5. Run the application

```bash
python virtual_paint.py
```

## Requirements

- Python
- Webcam
- OpenCV
- MediaPipe
- NumPy
- Pillow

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

Jayasri  
Robotics and Automation Engineering Student
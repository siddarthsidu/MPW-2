# AI-Based Driver Monitoring System

This project implements a comprehensive real-time driver monitoring system using computer vision and artificial intelligence techniques. The system monitors the driver's facial features, seat belt status, and head position via a webcam to detect signs of fatigue or unsafe conditions and alerts the driver to prevent accidents.

## Features

- Real-time monitoring of eye closure and blinking patterns (drowsiness detection)
- Seat belt detection using pre-trained object detection models
- Head position monitoring for safe driving posture
- Uses MediaPipe for facial landmark detection
- Convolutional Neural Network (CNN) for eye state classification (optional advanced feature)
- Visual and audio alerts when issues are detected
- Email notifications for emergency situations
- Cost-effective and non-intrusive solution

## Data Flow

The system follows this data flow:
1. Camera Capture: Continuously capture video from webcam.
2. Parallel Checks:
   - Seat Belt: Detect if seat belt is fastened.
   - Head Position: Monitor driver's head posture.
   - Eyes: Analyze eye aspect ratio for drowsiness.
3. Decision: If any check fails (seat belt off, head not in position, eyes closed), trigger alert.
4. Alert Sound: Play audio alert.
5. Mobile Notification: Send notification to driver's mobile.

## Requirements

- Python 3.8+
- Webcam
- Dependencies listed in `requirements.txt`

## Installation

1. Clone or download the project files.
2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```
   Note: TensorFlow and MediaPipe may require additional setup for full functionality.

## Dataset Preparation

To train the CNN model (optional advanced feature), you need a dataset of eye images. Create a `dataset` folder with subfolders `open_eyes` and `closed_eyes` containing labeled images.

## Training the Model (Optional)

Run the training script (requires TensorFlow):
```
python train_model.py
```
This will train the CNN model and save it as `eye_model.h5`.

## Running the System

1. Run the main script:
   ```
   python main.py
   ```

## Usage

- The system will start capturing video from your webcam.
- It displays real-time EAR (Eye Aspect Ratio) values, seat belt status, and head position.
- If any issue is detected, an alert sound plays and a mobile notification is simulated.
- Press 'q' to quit the application.

## Current Implementation Notes

- Seat belt detection uses cvlib's pre-trained model (simplified assumption).
- Head position is placeholder; can be enhanced with pose estimation.
- Mobile notification is simulated with a print statement.
- Audio alerts require `alert.wav` file.
- Email notifications require configuration of sender and receiver email addresses in the `send_email` function.

## References

- Sengar, S. S., et al. (2024). Artificial Intelligence-based Real-time Driver Drowsiness Detection. arXiv.
- Albadawi, Y., Takruri, M., & Awad, M. (2022). A Review of Recent Developments in Driver Drowsiness Detection Systems. Sensors, 22(5), 2069.
- Rahman, A. (2022). Computer Vision-based Approach to Detect Fatigue Driving. ScienceDirect.
- Hassan, O. F., et al. (2025). Real-time Driver Drowsiness Detection Using Transformer Architectures: A Novel Deep Learning Approach. Scientific Reports.
- Bhanja, A., et al. (2025). A Real-time Driver Drowsiness Detection System. ROBOMECH Journal.

## Authors

- Nishchitha N R
- Pallavi H S
- Parinith C M
- Hemanth J

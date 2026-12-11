# GoalHighlighter.AI

Automated Football Goal Highlight Detection using Multi-Modal AI
GoalHighlighter.AI is a cutting-edge system designed to automatically detect goal events from full-length football broadcast videos. Leveraging computer vision, audio analysis, and OCR, the platform identifies goal highlights with high precision—enabling scalable highlight generation without manual labeling.

## Features

- **End-to-End Video Analytics Pipeline**  
  Processes raw match footage into frame sequences, synchronizes audio and visual streams, and outputs temporally segmented goal highlight clips.  
- **Deep Learning-Based Object Detection**  
  Utilizes a YOLOv5 architecture to track the ball, players, and key field elements in real time, handling motion blur, occlusions, camera cuts, and diverse broadcast angles.  
- **Scoreboard Detection & OCR**  
  Locks onto the broadcast scoreboard, reads both scores, and ignores the match clock. A goal is a repeated reading that goes up by exactly one. The reader runs on CPU and only looks again when the score digits change.
- **Audio Event Analysis**  
  Detects crowd cheer spikes using short-time Fourier transforms (STFTs) and energy envelope analysis. Audio cues are fused with visual signals to reduce false positives.  
- **Multi-Signal Fusion**  
  Combines visual detections, OCR score changes, and audio peaks to robustly infer goal events under noisy, real-world conditions.  

- **CPU scoreboard pass**  
  No CUDA and no EasyOCR. The video is sampled a couple of times a second, the scoreboard crop is locked, and unchanged score digits are skipped. A full match stays on the CPU.
  
## How It Works

1. Input full match video → Extract frames and audio  
2. Detect players, ball, and field elements using YOLOv5  
3. Track scoreboard changes with the CPU reader (`python sports_highlights.py --video match.mp4`)
4. Analyze audio for crowd excitement peaks  
5. Fuse signals to detect and timestamp goal events  
6. Output goal highlight clips  


## Application Screenshots

<p align="center">
  <img src="images/goalsie1.png" width="450"/>
  <img src="images/goalsie1 (2).png" width="450"/>
  <img src="images/goalsie2(2).png" width="450"/>
</p>

## Technical Highlights

- **Object Detection:** YOLOv5, motion blur & occlusion handling  
- **OCR:** CPU scoreboard tracker. Home and away scores, clock rejected, goals only on a confirmed +1
- **Audio Analysis:** STFT, energy envelope detection, crowd cheer identification  
- **Fusion Logic:** Multi-modal integration for high precision  
- **Performance:** Scoreboard OCR stays on CPU. Unchanged score digits are not read again.

## Future Enhancements

- GPU acceleration for real-time processing  
- Integration with streaming platforms for live highlight generation  
- Enhanced deep learning models for multi-camera broadcast scenarios  
- Integration with VR/AR for better visualization techniques and analysis


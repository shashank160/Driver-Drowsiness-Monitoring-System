# Driver Drowsiness Monitoring System

A real-time safety application designed to detect driver drowsiness and monitor alertness levels using computer vision and machine learning.

##  Project Overview

This system utilizes your webcam to analyze facial landmarks in real-time. It calculates the **Eye Aspect Ratio (EAR)** and **Mouth Aspect Ratio (MAR)**, alongside head movement analysis, to proactively detect signs of fatigue and provide visual alerts.

##  Features

* 
**Real-time Monitoring:** Tracks eye, mouth, and head movements via webcam.


* 
**ML-Powered Detection:** Uses a **K-Nearest Neighbors (KNN)** classifier to distinguish between "Awake" and "Drowsy" states.


* 
**Automated Logging:** Saves session metrics (EAR, MAR, Head Movement) to an Excel file (`drowsiness_monitoring_data.xlsx`) for post-session analysis.


* 
**Performance Visuals:** View Model Accuracy, Confusion Matrix, and ROC curves through the GUI.



## 🛠 Tech Stack

* **Language:** Python
* **Computer Vision:** OpenCV, dlib, imutils
* **Machine Learning:** scikit-learn (KNeighborsClassifier)
* **Data Handling:** pandas, NumPy, SciPy, seaborn
* **Interface:** Tkinter
* **Visualization:** Matplotlib

## ⚙️ Setup & Installation

### 1. Prerequisites

Ensure you have the following installed on your system:

* Python 3.x
* [CMake](https://cmake.org/) (must be added to your system PATH)
* [Visual Studio](https://visualstudio.microsoft.com/) (with "Desktop development with C++" workload)

### 2. Installation

Clone this repository and install the required dependencies:

# Navigate to directory
cd Driver-Drowsiness-Monitoring-System

# Install dependencies
pip install numpy opencv-python dlib imutils matplotlib scipy scikit-learn seaborn pandas openpyxl

```

*Note: The `dlib` library requires the C++ environment mentioned above to compile correctly.*

## 💡 How to Use

1. 
**Model Data:** Ensure `shape_predictor_68_face_landmarks.dat` is in your root directory.


2. **Run the App:** Execute the script:
```bash
python new.py

```


3. **Monitoring:** Click **Start Monitoring** to begin. Press `q` to stop.


4. 
**Analysis:** Click **Show Model Metrics** to visualize the classifier's performance.
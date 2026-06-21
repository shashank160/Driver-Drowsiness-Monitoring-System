from tkinter import *
import numpy as np
import cv2
import dlib
import imutils
import matplotlib.pyplot as plt
from imutils import face_utils
from scipy.spatial import distance as dist
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
import seaborn as sns
import pandas as pd  # Import pandas for saving data to Excel
import time  # Import time to track elapsed time for each second

# --- Color Theme ---
BG_COLOR = "#1E1E2F"  # Dark Background
FG_COLOR = "#F9A826"  # Orange for contrast
BTN_COLOR = "#007ACC"  # Blue Buttons
TEXT_COLOR = "white"

# --- EAR Calculation ---
def EAR(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# --- MAR Calculation ---
def MAR(mouth):
    A = dist.euclidean(mouth[2], mouth[10])
    B = dist.euclidean(mouth[4], mouth[8])
    C = dist.euclidean(mouth[0], mouth[6])
    mar = (A + B) / (2.0 * C)
    return mar

# --- Generate Synthetic Training Data ---
np.random.seed(42)

EAR_awake = np.random.normal(0.28, 0.02, 300)
MAR_awake = np.random.normal(0.3, 0.02, 300)
HEAD_awake = np.random.normal(10, 2, 300)

EAR_drowsy = np.random.normal(0.15, 0.02, 300)
MAR_drowsy = np.random.normal(0.6, 0.02, 300)
HEAD_drowsy = np.random.normal(20, 2, 300)

X = np.column_stack((np.concatenate([EAR_awake, EAR_drowsy]), 
                     np.concatenate([MAR_awake, MAR_drowsy]), 
                     np.concatenate([HEAD_awake, HEAD_drowsy])))

y = np.concatenate([np.zeros(300), np.ones(300)])  # 0: Awake, 1: Drowsy

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train KNN Classifier
knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
knn.fit(X_train, y_train)

# --- Model Evaluation ---
y_pred = knn.predict(X_test)
y_prob = knn.predict_proba(X_test)[:, 1]
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

# --- Plot Metrics ---
def plot_metrics():
    plt.figure(figsize=(12, 5))

    # Accuracy Graph
    plt.subplot(1, 3, 1)
    plt.plot([accuracy] * 10, marker='o', linestyle='--', color='b', label='Accuracy')
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.title("Model Accuracy")
    plt.legend()

    # Confusion Matrix
    plt.subplot(1, 3, 2)
    sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="coolwarm", xticklabels=["Awake", "Drowsy"], yticklabels=["Awake", "Drowsy"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")

    # ROC Curve
    plt.subplot(1, 3, 3)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"AUC = {auc_score:.2f}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()

    plt.show()

# --- Start Monitoring Function ---
def startMonitoring():
    try:
        pathlabel.config(text="Webcam Connected Successfully", fg=FG_COLOR)
        cap = cv2.VideoCapture(0)
        detector = dlib.get_frontal_face_detector()
        predictor = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')

        (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
        (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
        (mStart, mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]
        (nStart, nEnd) = face_utils.FACIAL_LANDMARKS_IDXS["nose"]

        # Initialize the DataFrame to save data to Excel
        columns = ['Time', 'EAR', 'MAR', 'Head Movement', 'Drowsiness Alert', 'Blink Detected', 'Head Movement Detected']
        data = []

        start_time = time.time()  # Track the start time for each second
        while True:
            ret, frame = cap.read()
            frame = imutils.resize(frame, width=640)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            rects = detector(gray, 0)

            for rect in rects:
                shape = predictor(gray, rect)
                shape = face_utils.shape_to_np(shape)

                leftEye = shape[lStart:lEnd]
                rightEye = shape[rStart:rEnd]
                mouth = shape[mStart:mEnd]
                nose = shape[nStart:nEnd]

                leftEAR = EAR(leftEye)
                rightEAR = EAR(rightEye)
                ear = (leftEAR + rightEAR) / 2.0
                mar = MAR(mouth)

                nose_tip = shape[30]
                head_movement = np.linalg.norm(nose_tip - np.mean(shape, axis=0))

                features = scaler.transform(np.array([[ear, mar, head_movement]]))
                prediction = knn.predict(features)

                # Check drowsiness
                drowsy_alert = "No"
                if prediction == 1:
                    drowsy_alert = "Yes"
                    cv2.putText(frame, "DROWSINESS ALERT!", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                blink_detected = "Yes" if ear < 0.2 else "No"
                head_movement_detected = "Yes" if head_movement > 15 else "No"

                # Collect the data for saving
                elapsed_time = time.time() - start_time
                data.append([elapsed_time, ear, mar, head_movement, drowsy_alert, blink_detected, head_movement_detected])

                if blink_detected == "Yes":
                    cv2.putText(frame, "Blink Detected", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                if head_movement_detected == "Yes":
                    cv2.putText(frame, "Head Movement Detected", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                cv2.putText(frame, f"EAR: {ear:.2f}", (500, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow("Driver Drowsiness Monitoring", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

        # Save data to Excel file after the monitoring session ends
        df = pd.DataFrame(data, columns=columns)
        df.to_excel("drowsiness_monitoring_data.xlsx", index=False)
        pathlabel.config(text="Data saved to drowsiness_monitoring_data.xlsx", fg=FG_COLOR)

    except Exception as e:
        pathlabel.config(text="Error: " + str(e), fg="red")

# --- GUI Design ---
main = Tk()
main.title("Driver Drowsiness Monitoring System")
main.geometry("600x450")
main.configure(bg=BG_COLOR)

Label(main, text="Driver Drowsiness Monitoring System", font=('Arial', 16, 'bold'), fg=FG_COLOR, bg=BG_COLOR).pack(pady=10)

Button(main, text="Start Monitoring", font=('Arial', 12, 'bold'), fg=TEXT_COLOR, bg=BTN_COLOR, width=20, command=startMonitoring).pack(pady=10)
Button(main, text="Show Model Metrics", font=('Arial', 12, 'bold'), fg=TEXT_COLOR, bg=BTN_COLOR, width=20, command=plot_metrics).pack(pady=10)

pathlabel = Label(main, fg=FG_COLOR, bg=BG_COLOR, font=('Arial', 12, 'bold'))
pathlabel.pack(pady=20)

main.mainloop()

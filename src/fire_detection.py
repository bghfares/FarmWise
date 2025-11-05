import threading
import time
import os
from datetime import datetime
import cv2
import numpy as np
from ultralytics import YOLO
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.application import MIMEApplication
import requests
import pywhatkit as pwk
from playsound import playsound

# Configuration
EMAIL_SENDER = "zakraouiwiem@gmail.com"
EMAIL_PASSWORD = "kzzi jekt nymj rlhk"
EMAIL_RECEIVER = "zakraouiwiem@gmail.com"
EMAIL_SUBJECT = "🚨 Fire Detection Alert!"
RECORD_DURATION = 10  # seconds to record after fire detection
VIDEO_OUTPUT_DIR = "fire_recordings"
if not os.path.exists(VIDEO_OUTPUT_DIR):
    os.makedirs(VIDEO_OUTPUT_DIR)
WHATSAPP_NUMBER = "+21650852180"
TELEGRAM_BOT_TOKEN = "7840954461:AAGI8i4X5MljPmTbuuIniApFcWD4fE05jZc"
TELEGRAM_CHAT_ID = "910266840"
ALARM_PATH = "FarmWise-wiem/alarm.wav"

# Load YOLO model
model = YOLO("src/best.pt")

class FireDetection:
    def __init__(self):
        self.thread = None
        self.running = False
        self.fire_detected = False
        self.frame_queue = []
        self.recording = False
        self.recording_start_time = None
        self.last_email_time = 0
        self.EMAIL_COOLDOWN = 60  # seconds
        self.latest_frame = None  # store latest processed frame for streaming
        self.frame_lock = threading.Lock()

    def start(self, video_source=0):
        if self.running:
            return False  # Already running
        self.running = True
        self.thread = threading.Thread(target=self._run_detection, args=(video_source,))
        self.thread.start()
        return True

    def stop(self):
        if not self.running:
            return False
        self.running = False
        if self.thread:
            self.thread.join()
        return True

    def status(self):
        return {
            "running": self.running,
            "fire_detected": self.fire_detected
        }

    def _run_detection(self, video_source):
        # Try alternative backends to avoid MSMF issues on Windows
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        cap = None
        for backend in backends:
            cap = cv2.VideoCapture(video_source, backend)
            if cap.isOpened():
                print(f"✅ Video source opened with backend {backend}")
                break
            else:
                print(f"⚠️ Failed to open video source with backend {backend}")
                cap.release()
                cap = None
        if cap is None or not cap.isOpened():
            print("❌ Failed to open video source with all backends")
            self.running = False
            return

        print("✅ Fire detection started")
        while self.running:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to grab frame")
                # Additional debug info: check if capture is still opened
                if not cap.isOpened():
                    print("❌ Video capture is no longer opened")
                    self.running = False
                    break
                time.sleep(1)
                continue

            try:
                results = model.predict(source=frame, conf=0.6, verbose=False)
                fire_found = False
                for result in results:
                    if result.boxes is not None and result.boxes.cls.numel() > 0:
                        classes = result.boxes.cls.cpu().numpy().astype(int)
                        if 0 in classes:
                            fire_found = True
                            break

                # Annotate frame with detection results
                annotated_frame = results[0].plot() if results else frame

                # Store latest frame safely for streaming
                with self.frame_lock:
                    self.latest_frame = cv2.imencode('.jpg', annotated_frame)[1].tobytes()

                current_time = time.time()
                self.frame_queue.append(frame.copy())
                if len(self.frame_queue) > 20:
                    self.frame_queue.pop(0)

                if fire_found:
                    if not self.fire_detected:
                        print("🔥 Fire detected! Starting recording and alerts...")
                        self.fire_detected = True
                        self.recording = True
                        self.recording_start_time = current_time
                        threading.Thread(target=self._play_alarm).start()
                        threading.Thread(target=self._send_telegram_alert).start()

                    if self.recording and self.recording_start_time and (current_time - self.recording_start_time) >= RECORD_DURATION:
                        print(f"📹 Recording complete after {RECORD_DURATION} seconds")
                        self.recording = False

                    if current_time - self.last_email_time >= self.EMAIL_COOLDOWN:
                        print(f"💾 Saving video and sending email...")
                        video_path = self._record_video(self.frame_queue)
                        if video_path:
                            self._send_email_alert(video_path)
                            self.last_email_time = current_time
                        else:
                            print("❌ Failed to save video, email not sent")
                    else:
                        print("⏳ Email cooldown active, skipping email alert")

                    self.frame_queue = []

                elif not fire_found and self.fire_detected:
                    print("✅ Fire no longer detected")
                    self.fire_detected = False
                    self.recording = False
                    self.recording_start_time = None

                # Optional: show frame with annotations
                # annotated_frame = results[0].plot()
                # cv2.imshow("Live Fire Detection", annotated_frame)
                # if cv2.waitKey(1) & 0xFF == ord('q'):
                #     break

            except Exception as e:
                print(f"❌ Error processing frame: {str(e)}")
                continue

        cap.release()
        cv2.destroyAllWindows()
        print("🛑 Fire detection stopped")

    def _record_video(self, frame_queue):
        try:
            if not frame_queue:
                print("❌ Frame queue empty")
                return None
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(VIDEO_OUTPUT_DIR, f"fire_detection_{timestamp}.mp4")
            first_frame = frame_queue[0]
            height, width = first_frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, 20.0, (width, height))
            if not out.isOpened():
                print("❌ Failed to create video writer")
                return None
            for frame in frame_queue:
                if frame is not None:
                    out.write(frame)
            out.release()
            if not os.path.exists(output_path):
                print("❌ Video file not created")
                return None
            return output_path
        except Exception as e:
            print(f"❌ Error recording video: {str(e)}")
            return None

    def _send_email_alert(self, video_path):
        try:
            msg = MIMEMultipart()
            msg['From'] = EMAIL_SENDER
            msg['To'] = EMAIL_RECEIVER
            msg['Subject'] = EMAIL_SUBJECT
            body = f"""
            🚨 FIRE DETECTION ALERT! 🔥

            A fire has been detected by the monitoring system.
            Please check the attached video recording immediately.

            Time of detection: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
            """
            msg.attach(MIMEText(body, 'plain'))
            with open(video_path, 'rb') as f:
                video_attachment = MIMEApplication(f.read(), _subtype="mp4")
                video_attachment.add_header('Content-Disposition', 'attachment', filename=os.path.basename(video_path))
                msg.attach(video_attachment)
            with smtplib.SMTP('smtp.gmail.com', 587) as server:
                server.starttls()
                server.login(EMAIL_SENDER, EMAIL_PASSWORD)
                server.send_message(msg)
            print("✅ Email alert sent successfully")
        except Exception as e:
            print(f"❌ Error sending email: {str(e)}")

    def _send_telegram_alert(self):
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        message = {"chat_id": TELEGRAM_CHAT_ID, "text": "🚨🔥 Fire detected! Immediate action required!"}
        try:
            response = requests.post(url, data=message)
            if response.status_code == 200:
                print("✅ Telegram alert sent.")
            else:
                print("❌ Telegram failed:", response.text)
        except Exception as e:
            print("❌ Telegram exception:", e)

    def _play_alarm(self):
        try:
            playsound(ALARM_PATH)
            print("✅ Alarm played successfully")
        except Exception as e:
            print("🔇 Alarm error:", str(e))

# Singleton instance
fire_detection_instance = FireDetection()

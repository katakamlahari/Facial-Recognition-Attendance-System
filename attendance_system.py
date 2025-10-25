# app.py
import os
import sys
import json
import threading
import time
import platform
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import face_recognition
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import (
    messagebox,
    filedialog,
    simpledialog,
    scrolledtext,
    ttk,
)

# Optional beep on Windows only
if platform.system() == "Windows":
    import winsound
else:
    winsound = None


# -------------------------
# Helper / Config functions
# -------------------------
CONFIG_FILE = "config.json"
DEFAULT_CONFIG = {"admin_username": "admin", "admin_password": "1234"}


def ensure_config():
    if not os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "w") as f:
            json.dump(DEFAULT_CONFIG, f, indent=4)
    with open(CONFIG_FILE, "r") as f:
        data = json.load(f)
    return data.get("admin_username", DEFAULT_CONFIG["admin_username"]), data.get(
        "admin_password", DEFAULT_CONFIG["admin_password"]
    )


def save_config(username: str, password: str):
    with open(CONFIG_FILE, "w") as f:
        json.dump({"admin_username": username, "admin_password": password}, f, indent=4)


# -------------------------
# Login Window
# -------------------------
class LoginWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("Login - Face Recognition Attendance System")
        self.root.geometry("420x320")
        self.root.configure(bg="#f0f4ff")
        self.root.resizable(False, False)

        self.admin_user, self.admin_pass = ensure_config()

        tk.Label(
            root,
            text="🔐 Admin Login",
            font=("Segoe UI", 18, "bold"),
            bg="#f0f4ff",
            fg="#0b3d91",
        ).pack(pady=(18, 8))

        frame = tk.Frame(root, bg="#f0f4ff")
        frame.pack(pady=6)

        tk.Label(frame, text="Username:", bg="#f0f4ff").grid(row=0, column=0, sticky="w", padx=6, pady=6)
        self.username_entry = tk.Entry(frame, width=30)
        self.username_entry.grid(row=0, column=1, padx=6, pady=6)

        tk.Label(frame, text="Password:", bg="#f0f4ff").grid(row=1, column=0, sticky="w", padx=6, pady=6)
        self.password_entry = tk.Entry(frame, width=30, show="*")
        self.password_entry.grid(row=1, column=1, padx=6, pady=6)

        btn_frame = tk.Frame(root, bg="#f0f4ff")
        btn_frame.pack(pady=12)

        tk.Button(btn_frame, text="Login", width=12, bg="#0b5ed7", fg="white", command=self.check_login).grid(
            row=0, column=0, padx=8
        )
        tk.Button(btn_frame, text="Exit", width=12, bg="#d9534f", fg="white", command=self.root.quit).grid(
            row=0, column=1, padx=8
        )
        tk.Button(btn_frame, text="Change Password", width=26, bg="#6f42c1", fg="white", command=self.change_password).grid(
            row=1, column=0, columnspan=2, pady=(8, 0)
        )

        self.status_label = tk.Label(root, text="", fg="red", bg="#f0f4ff")
        self.status_label.pack(pady=(8, 0))

        self.username_entry.focus()
        self.root.bind("<Return>", lambda ev: self.check_login())

    def check_login(self):
        user = self.username_entry.get().strip()
        pwd = self.password_entry.get().strip()
        if user == self.admin_user and pwd == self.admin_pass:
            self.root.destroy()
            open_main_window()
        else:
            self.status_label.config(text="❌ Invalid username or password")

    def change_password(self):
        # allow changing credentials (requires current password)
        cur = simpledialog.askstring("Current Password", "Enter current admin password:", show="*")
        if cur is None:
            return
        if cur != self.admin_pass:
            messagebox.showerror("Error", "Current password is incorrect.")
            return

        new_user = simpledialog.askstring("New Username", "Enter new username:", initialvalue=self.admin_user)
        if not new_user:
            messagebox.showinfo("Cancelled", "Username change cancelled.")
            return
        new_pass = simpledialog.askstring("New Password", "Enter new password:", show="*")
        if not new_pass:
            messagebox.showinfo("Cancelled", "Password change cancelled.")
            return

        save_config(new_user, new_pass)
        self.admin_user, self.admin_pass = new_user, new_pass
        messagebox.showinfo("Success", "Credentials updated. Use new credentials next login.")


# -------------------------
# Main Application
# -------------------------
class FaceRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Recognition Attendance System")
        self.root.geometry("980x760")
        self.root.configure(bg="#f7fbff")
        self.root.minsize(900, 600)

        # Directories & files
        self.known_faces_dir = "faces"
        self.attendance_dir = "attendance_records"
        os.makedirs(self.known_faces_dir, exist_ok=True)
        os.makedirs(self.attendance_dir, exist_ok=True)

        # internal state
        self.known_face_encodings = []
        self.known_face_names = []
        self.marked_today = set()  # to avoid duplicate marking in-memory
        self.video_capture = None
        self.running = False
        self.thread = None

        # Today's attendance filename
        self.attendance_file = os.path.join(self.attendance_dir, f"attendance_{datetime.now().strftime('%Y-%m-%d')}.csv")

        # UI Layout
        self.create_ui()

        # Load faces if present
        self.load_known_faces()

        # update clock every second
        self.update_clock()

    def create_ui(self):
        topbar = tk.Frame(self.root, bg="#0b5ed7")
        topbar.pack(fill="x")

        tk.Label(topbar, text=" 🎓 Face Recognition Attendance System ", bg="#0b5ed7", fg="white", font=("Segoe UI", 16, "bold")).pack(
            padx=10, pady=8, anchor="w"
        )

        # Main content - left: video & controls; right: attendance table + log
        main = tk.Frame(self.root, bg="#f7fbff")
        main.pack(fill="both", expand=True, padx=12, pady=10)

        # LEFT: video + control buttons
        left = tk.Frame(main, bg="#f7fbff")
        left.pack(side="left", fill="both", expand=False)

        # Smaller canvas so buttons always fit
        self.canvas_w = 640
        self.canvas_h = 360
        self.canvas = tk.Canvas(left, width=self.canvas_w, height=self.canvas_h, bg="black")
        self.canvas.pack(padx=6, pady=(6, 12))

        btn_frame = tk.Frame(left, bg="#f7fbff")
        btn_frame.pack(pady=6)

        btn_specs = {"width": 20, "height": 2, "font": ("Segoe UI", 10, "bold")}

        tk.Button(btn_frame, text="📁 Load Faces Directory", bg="#0b5ed7", fg="white", command=self.choose_faces_dir, **btn_specs).grid(
            row=0, column=0, padx=6, pady=6
        )
        tk.Button(btn_frame, text="➕ Add New Face", bg="#6f42c1", fg="white", command=self.add_new_face, **btn_specs).grid(
            row=0, column=1, padx=6, pady=6
        )
        tk.Button(btn_frame, text="▶ Start Recognition", bg="#2e7d32", fg="white", command=self.start_recognition, **btn_specs).grid(
            row=1, column=0, padx=6, pady=6
        )
        tk.Button(btn_frame, text="⏹ Stop Recognition", bg="#c62828", fg="white", command=self.stop_recognition, **btn_specs).grid(
            row=1, column=1, padx=6, pady=6
        )
        tk.Button(btn_frame, text="📄 View Today's Attendance", bg="#00838f", fg="white", command=self.show_attendance_table, **btn_specs).grid(
            row=2, column=0, padx=6, pady=6
        )
        tk.Button(btn_frame, text="📂 Open Attendance CSV", bg="#1976d2", fg="white", command=self.open_attendance_csv, **btn_specs).grid(
            row=2, column=1, padx=6, pady=6
        )
        tk.Button(btn_frame, text="🔐 Logout", bg="#f57c00", fg="white", command=self.logout, **btn_specs).grid(
            row=3, column=0, padx=6, pady=6
        )
        tk.Button(btn_frame, text="❌ Quit", bg="#b00020", fg="white", command=self.quit_app, **btn_specs).grid(
            row=3, column=1, padx=6, pady=6
        )

        # RIGHT: attendance table + log + status
        right = tk.Frame(main, bg="#f7fbff")
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))

        info_bar = tk.Frame(right, bg="#f7fbff")
        info_bar.pack(fill="x", pady=(0, 6))

        self.clock_label = tk.Label(info_bar, text="", bg="#f7fbff", font=("Segoe UI", 11, "bold"))
        self.clock_label.pack(side="left", padx=6)

        self.status_var = tk.StringVar(value="Status: Idle")
        self.status_label = tk.Label(info_bar, textvariable=self.status_var, bg="#f7fbff", font=("Segoe UI", 11))
        self.status_label.pack(side="left", padx=12)

        self.count_label = tk.Label(info_bar, text="Today's Count: 0", bg="#f7fbff", font=("Segoe UI", 11, "bold"))
        self.count_label.pack(side="right", padx=6)

        # Attendance Treeview
        tv_frame = tk.LabelFrame(right, text="Today's Attendance", bg="#f7fbff", font=("Segoe UI", 10, "bold"))
        tv_frame.pack(fill="both", expand=True, padx=4, pady=6)

        cols = ("Name", "Date", "Time")
        self.tree = ttk.Treeview(tv_frame, columns=cols, show="headings", height=12)
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, anchor="center")
        self.tree.pack(fill="both", expand=True, padx=6, pady=6)

        # Log box
        log_frame = tk.LabelFrame(right, text="Log", bg="#f7fbff")
        log_frame.pack(fill="x", padx=4, pady=(0, 6))

        self.log = scrolledtext.ScrolledText(log_frame, height=6, state="disabled", font=("Consolas", 10))
        self.log.pack(fill="both", expand=True, padx=6, pady=6)

    # -------------------------
    # Utility / UI helpers
    # -------------------------
    def update_clock(self):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.clock_label.config(text=f"🕒 {now}")
        # update attendance file name at midnight change (not necessary to rename file in-memory)
        self.root.after(1000, self.update_clock)

    def log_message(self, msg: str):
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log.config(state="normal")
        self.log.insert("end", f"[{timestamp}] {msg}\n")
        self.log.config(state="disabled")
        self.log.yview("end")
        self.status_var.set(f"Status: {msg}")

    # -------------------------
    # Faces loading / management
    # -------------------------
    def choose_faces_dir(self):
        d = filedialog.askdirectory(title="Select Faces Directory")
        if d:
            self.known_faces_dir = d
            self.log_message(f"Faces directory set to: {d}")
            self.load_known_faces()

    def load_known_faces(self):
        self.known_face_encodings = []
        self.known_face_names = []

        if not os.path.exists(self.known_faces_dir):
            os.makedirs(self.known_faces_dir, exist_ok=True)

        files = [f for f in os.listdir(self.known_faces_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        for filename in files:
            try:
                path = os.path.join(self.known_faces_dir, filename)
                # Convert problematic palette images to RGBA to avoid warnings
                pil_img = Image.open(path)
                if pil_img.mode in ("P", "LA"):
                    pil_img = pil_img.convert("RGBA")
                image = np.array(pil_img)
                encodings = face_recognition.face_encodings(image)
                if encodings:
                    self.known_face_encodings.append(encodings[0])
                    self.known_face_names.append(os.path.splitext(filename)[0])
            except Exception as e:
                self.log_message(f"Failed to load {filename}: {e}")

        self.log_message(f"Loaded {len(self.known_face_names)} known faces.")
        # refresh attendance list (in case names changed)
        self.refresh_attendance_table()

    def add_new_face(self):
        name = simpledialog.askstring("Add New Face", "Enter full name (no extension):")
        if not name:
            return
        cam = cv2.VideoCapture(0)
        if not cam.isOpened():
            messagebox.showerror("Error", "Cannot open webcam.")
            return

        messagebox.showinfo("Capture", "Press SPACE to capture face. Press ESC to cancel.")
        saved = False
        while True:
            ret, frame = cam.read()
            if not ret:
                break
            cv2.imshow("Add New Face - Press SPACE to capture", frame)
            key = cv2.waitKey(1)
            if key % 256 == 27:  # ESC
                break
            elif key % 256 == 32:  # SPACE
                os.makedirs(self.known_faces_dir, exist_ok=True)
                path = os.path.join(self.known_faces_dir, f"{name}.jpg")
                cv2.imwrite(path, frame)
                saved = True
                break
        cam.release()
        cv2.destroyAllWindows()
        if saved:
            self.log_message(f"Saved new face: {name}")
            # Immediately load newly added face
            self.load_known_faces()

    # -------------------------
    # Attendance handling
    # -------------------------
    def ensure_attendance_file(self):
        # ensure today's csv exists
        self.attendance_file = os.path.join(self.attendance_dir, f"attendance_{datetime.now().strftime('%Y-%m-%d')}.csv")
        if not os.path.exists(self.attendance_file):
            df = pd.DataFrame(columns=["Name", "Date", "Time"])
            df.to_csv(self.attendance_file, index=False)

    def mark_attendance(self, name: str):
        self.ensure_attendance_file()
        today = datetime.now().strftime("%Y-%m-%d")
        now_time = datetime.now().strftime("%H:%M:%S")

        try:
            df = pd.read_csv(self.attendance_file)
        except Exception:
            df = pd.DataFrame(columns=["Name", "Date", "Time"])

        # Avoid re-marking same person for today
        if name in self.marked_today or ((df["Name"] == name) & (df["Date"] == today)).any():
            self.log_message(f"{name} already marked for today.")
            return

        new_row = {"Name": name, "Date": today, "Time": now_time}
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(self.attendance_file, index=False)
        self.marked_today.add(name)
        self.log_message(f"Attendance marked: {name} at {now_time}")
        if winsound:
            winsound.Beep(1000, 150)
        self.refresh_attendance_table()

    def refresh_attendance_table(self):
        # load today's attendance into treeview
        self.ensure_attendance_file()
        try:
            df = pd.read_csv(self.attendance_file)
        except Exception:
            df = pd.DataFrame(columns=["Name", "Date", "Time"])

        # Clear tree
        for i in self.tree.get_children():
            self.tree.delete(i)
        for _, row in df.iterrows():
            self.tree.insert("", "end", values=(row["Name"], row["Date"], row["Time"]))
        self.count_label.config(text=f"Today's Count: {len(df)}")

    def open_attendance_csv(self):
        self.ensure_attendance_file()
        path = os.path.abspath(self.attendance_file)
        try:
            if platform.system() == "Windows":
                os.startfile(path)
            elif platform.system() == "Darwin":
                os.system(f'open "{path}"')
            else:
                os.system(f'xdg-open "{path}"')
        except Exception as e:
            messagebox.showerror("Error", f"Could not open file: {e}")

    def show_attendance_table(self):
        # popup showing today's attendance (already in main, but keep popup option)
        top = tk.Toplevel(self.root)
        top.title(f"Today's Attendance - {datetime.now().strftime('%Y-%m-%d')}")
        top.geometry("520x420")
        frame = tk.Frame(top)
        frame.pack(fill="both", expand=True, padx=8, pady=8)

        cols = ("Name", "Date", "Time")
        tree = ttk.Treeview(frame, columns=cols, show="headings")
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, anchor="center", width=150)
        tree.pack(fill="both", expand=True)

        try:
            df = pd.read_csv(self.attendance_file)
            for _, r in df.iterrows():
                tree.insert("", "end", values=(r["Name"], r["Date"], r["Time"]))
        except Exception:
            pass

    # -------------------------
    # Recognition Loop
    # -------------------------
    def start_recognition(self):
        if not self.known_face_encodings:
            messagebox.showwarning("No faces", "No known faces loaded. Add or Load faces first.")
            return
        if self.running:
            self.log_message("Recognition already running.")
            return
        # reset today's in-memory set to avoid duplicates if user restarts app mid-day
        self.marked_today = set()
        self.ensure_attendance_file()
        # preload already-marked names for today into set
        try:
            df = pd.read_csv(self.attendance_file)
            today = datetime.now().strftime("%Y-%m-%d")
            existing = df[df["Date"] == today]["Name"].tolist()
            self.marked_today.update(existing)
        except Exception:
            pass

        self.video_capture = cv2.VideoCapture(0)
        if not self.video_capture.isOpened():
            messagebox.showerror("Error", "Could not access webcam.")
            return

        self.running = True
        self.thread = threading.Thread(target=self.recognition_thread, daemon=True)
        self.thread.start()
        self.log_message("Recognition started.")

    def recognition_thread(self):
        # Use a smaller scale for faster processing and correct coordinate scaling
        scale = 0.25  # detect on small frame then scale up coordinates
        while self.running:
            ret, frame = self.video_capture.read()
            if not ret:
                self.log_message("Camera frame not available.")
                break

            # For speed, resize to quarter size
            small_frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
            rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

            face_locations = face_recognition.face_locations(rgb_small)
            face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

            for face_encoding, face_loc in zip(face_encodings, face_locations):
                # Compare with known faces (if any)
                if len(self.known_face_encodings) == 0:
                    continue
                distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
                best_idx = np.argmin(distances)
                # threshold can be tuned; 0.5 is typical
                if distances[best_idx] <= 0.5:
                    name = self.known_face_names[best_idx]
                    self.mark_attendance(name)
                else:
                    name = "Unknown"

                # scale coordinates back up
                top, right, bottom, left = [int(coord / scale) for coord in face_loc]
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 200, 0), 2)
                cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            # display frame on Tkinter canvas (convert BGR to RGB)
            try:
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(img)
                pil = pil.resize((self.canvas_w, self.canvas_h))
                tkimg = ImageTk.PhotoImage(pil)
                # update canvas image
                self.canvas.create_image(0, 0, anchor="nw", image=tkimg)
                self.canvas.image = tkimg
            except Exception as e:
                # log but continue
                self.log_message(f"Display error: {e}")

            time.sleep(0.05)

    def stop_recognition(self):
        if not self.running:
            self.log_message("Recognition is not running.")
            return
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.video_capture:
            try:
                self.video_capture.release()
            except Exception:
                pass
        # clear canvas
        self.canvas.delete("all")
        self.log_message("Recognition stopped.")

    # -------------------------
    # Logout / Quit
    # -------------------------
    def logout(self):
        # stop camera & return to login
        if self.running:
            self.stop_recognition()
        self.root.destroy()
        open_login_window()

    def quit_app(self):
        if self.running:
            self.stop_recognition()
        self.root.quit()


# -------------------------
# App Starters
# -------------------------
def open_login_window():
    login_root = tk.Tk()
    LoginWindow(login_root)
    login_root.mainloop()


def open_main_window():
    main_root = tk.Tk()
    app = FaceRecognitionApp(main_root)
    main_root.protocol("WM_DELETE_WINDOW", app.quit_app)
    main_root.mainloop()


if __name__ == "__main__":
    open_login_window()

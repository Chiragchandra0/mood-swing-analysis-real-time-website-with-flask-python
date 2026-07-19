import tkinter as tk
from tkinter import messagebox, simpledialog
from PIL import Image, ImageTk
import os
import sys
import threading
import cv2
import concurrent.futures

from adb_utils import get_connected_devices, capture_and_pull
from image_utils import open_opencv_cropper, get_combined_image_cv2, save_final_image
from ocr_utils import extract_9_digit_code

def get_app_dir():
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Phone Image Combiner (Tkinter)")
        self.root.geometry("1100x750")
        
        # Init Folders
        try:
            self.app_dir = get_app_dir()
            self.temp_dir = os.path.join(self.app_dir, "temp")
            self.out_dir = os.path.join(self.app_dir, "output")
            os.makedirs(self.temp_dir, exist_ok=True)
            os.makedirs(self.out_dir, exist_ok=True)
        except Exception as e:
            messagebox.showerror("Init Error", f"Cannot create directories: {e}")
            sys.exit(1)
            
        self.img1_path = os.path.join(self.temp_dir, "image1.jpg")
        self.img2_path = os.path.join(self.temp_dir, "image2.jpg")
        self.combined_cv2_img = None
        
        # To prevent garbage collection of images
        self.tk_img1 = None
        self.tk_img2 = None
        self.tk_combined = None
        
        self.build_ui()

    def build_ui(self):
        # Top Bar
        top_frame = tk.Frame(self.root, pady=10)
        top_frame.pack(fill="x")
        
        self.btn_capture = tk.Button(top_frame, text="Capture from Both Devices", command=self.start_capture, bg="lightblue", font=("Arial", 12, "bold"))
        self.btn_capture.pack(side="left", padx=20)
        
        self.lbl_status = tk.Label(top_frame, text="Status: Ready", font=("Arial", 12, "bold"), fg="black")
        self.lbl_status.pack(side="left", padx=20)
        
        # Main split area
        main_frame = tk.Frame(self.root)
        main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # --- LEFT PANEL (Images 1 & 2) ---
        left_frame = tk.Frame(main_frame, width=350)
        left_frame.pack(side="left", fill="y", padx=10)
        
        # Image 1
        tk.Label(left_frame, text="Image 1", font=("Arial", 10, "bold")).pack()
        self.lbl_img1 = tk.Label(left_frame, text="No Image", bg="gray", width=40, height=12)
        self.lbl_img1.pack(pady=5)
        tk.Button(left_frame, text="Crop Image 1", command=lambda: self.trigger_crop(self.img1_path, self.lbl_img1)).pack(pady=5)
        
        # Spacer
        tk.Frame(left_frame, height=20).pack()
        
        # Image 2
        tk.Label(left_frame, text="Image 2", font=("Arial", 10, "bold")).pack()
        self.lbl_img2 = tk.Label(left_frame, text="No Image", bg="gray", width=40, height=12)
        self.lbl_img2.pack(pady=5)
        tk.Button(left_frame, text="Crop Image 2", command=lambda: self.trigger_crop(self.img2_path, self.lbl_img2)).pack(pady=5)

        # --- RIGHT PANEL (Combined) ---
        right_frame = tk.Frame(main_frame)
        right_frame.pack(side="left", fill="both", expand=True, padx=10)
        
        tk.Label(right_frame, text="Combined Preview", font=("Arial", 14, "bold")).pack()
        self.lbl_combined = tk.Label(right_frame, text="Combined Image Appears Here", bg="black", fg="white")
        self.lbl_combined.pack(fill="both", expand=True, pady=10)
        
        self.btn_save = tk.Button(right_frame, text="Extract OCR & Save Image", command=self.start_save_ocr, bg="lightgreen", font=("Arial", 12, "bold"))
        self.btn_save.pack(pady=10)

    def start_capture(self):
        devices = get_connected_devices()
        if len(devices) < 2:
            messagebox.showwarning("Device Error", f"Requires 2 devices. Found {len(devices)}.")
            return
            
        self.lbl_status.config(text="Status: Loading / Capturing...", fg="blue")
        self.btn_capture.config(state="disabled")
        
        # Run in thread so GUI doesn't freeze
        threading.Thread(target=self.capture_thread_task, args=(devices,), daemon=True).start()

    def capture_thread_task(self, devices):
        try:
            with concurrent.futures.ThreadPoolExecutor() as executor:
                f1 = executor.submit(capture_and_pull, devices[0], self.img1_path)
                f2 = executor.submit(capture_and_pull, devices[1], self.img2_path)
                res1, err1 = f1.result()
                res2, err2 = f2.result()
                
            success = res1 and res2
            error_msg = f"{err1}\n{err2}".strip()
            
            # Send results back to main GUI thread
            self.root.after(0, self.on_capture_finished, success, error_msg)
        except Exception as e:
            self.root.after(0, self.on_capture_finished, False, str(e))

    def on_capture_finished(self, success, error_msg):
        self.btn_capture.config(state="normal")
        if success:
            self.lbl_status.config(text="Status: Capture Done!", fg="green")
            self.update_preview(self.img1_path, self.lbl_img1, 1)
            self.update_preview(self.img2_path, self.lbl_img2, 2)
            self.update_combined_preview()
        else:
            self.lbl_status.config(text="Status: Capture Failed", fg="red")
            messagebox.showerror("Capture Error", error_msg)

    def update_preview(self, path, label, img_num):
        try:
            if os.path.exists(path):
                img = Image.open(path)
                img.thumbnail((300, 300))
                tk_img = ImageTk.PhotoImage(img)
                label.config(image=tk_img, text="")
                
                # Keep reference
                if img_num == 1: self.tk_img1 = tk_img
                elif img_num == 2: self.tk_img2 = tk_img
        except Exception as e:
            print(f"Preview Error: {e}")

    def trigger_crop(self, path, label_widget):
        if not os.path.exists(path):
            messagebox.showwarning("Warning", "Capture image first.")
            return
            
        self.lbl_status.config(text="Status: Draw bounding box in OpenCV window...", fg="blue")
        success, msg = open_opencv_cropper(path)
        
        if success:
            self.lbl_status.config(text="Status: Crop applied.", fg="green")
            # Update specific preview
            img_num = 1 if '1' in path else 2
            self.update_preview(path, label_widget, img_num)
            self.update_combined_preview()
        else:
            self.lbl_status.config(text=f"Status: {msg}", fg="red")

    def update_combined_preview(self):
        try:
            self.combined_cv2_img = get_combined_image_cv2(self.img1_path, self.img2_path)
            if self.combined_cv2_img is not None:
                rgb_img = cv2.cvtColor(self.combined_cv2_img, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_img)
                
                # Dynamic resize based on label width
                target_w = self.lbl_combined.winfo_width() or 600
                target_h = self.lbl_combined.winfo_height() or 400
                pil_img.thumbnail((target_w, target_h))
                
                self.tk_combined = ImageTk.PhotoImage(pil_img)
                self.lbl_combined.config(image=self.tk_combined, text="")
        except Exception as e:
            print(f"Combined Preview Error: {e}")

    def start_save_ocr(self):
        if self.combined_cv2_img is None:
            messagebox.showwarning("Warning", "Nothing to save.")
            return
            
        self.lbl_status.config(text="Status: Running OCR to find 9-digit code...", fg="blue")
        self.btn_save.config(state="disabled")
        
        threading.Thread(target=self.ocr_save_thread, daemon=True).start()

    def ocr_save_thread(self):
        try:
            # Try finding code on Image 1
            code = extract_9_digit_code(self.img1_path)
            if not code:
                # Try finding code on Image 2
                code = extract_9_digit_code(self.img2_path)
                
            self.root.after(0, self.on_ocr_finished, code)
        except Exception as e:
            self.root.after(0, self.on_ocr_finished, None, str(e))

    def on_ocr_finished(self, code, error=None):
        self.btn_save.config(state="normal")
        
        if error:
            messagebox.showerror("OCR Crash", f"Error during OCR: {error}")
            return
            
        if not code:
            # Fallback if Tesseract couldn't read the 9 digits cleanly
            code = simpledialog.askstring("OCR Failed", "Could not find a 9-digit code in the images.\nPlease enter the 9-digit code manually:", parent=self.root)
            
            if not code or not code.isdigit() or len(code) != 9:
                self.lbl_status.config(text="Status: Save Cancelled (Invalid Code)", fg="red")
                messagebox.showwarning("Cancelled", "A valid 9-digit code is required to save.")
                return

        # We have a valid code, proceed to save
        try:
            saved_path = save_final_image(self.combined_cv2_img, code, self.out_dir)
            if saved_path:
                self.lbl_status.config(text=f"Status: Saved as {os.path.basename(saved_path)}", fg="green")
                messagebox.showinfo("Success", f"Image saved successfully:\n{saved_path}")
            else:
                self.lbl_status.config(text="Status: Failed to save image", fg="red")
        except Exception as e:
            messagebox.showerror("Save Error", str(e))
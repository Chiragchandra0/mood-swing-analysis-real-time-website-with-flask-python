import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os
from datetime import datetime

def open_opencv_cropper(image_path):
    try:
        img = cv2.imread(image_path)
        if img is None:
            return False, "Failed to read image."
            
        # Scale for UI display
        max_h = 700
        scale = max_h / img.shape[0] if img.shape[0] > max_h else 1.0
        display_img = cv2.resize(img, (0, 0), fx=scale, fy=scale)
        
        window_name = "Crop (Draw Box -> Press ENTER)"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        roi = cv2.selectROI(window_name, display_img, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow(window_name)
        
        if roi[2] > 0 and roi[3] > 0:
            x, y, w, h = int(roi[0]/scale), int(roi[1]/scale), int(roi[2]/scale), int(roi[3]/scale)
            cropped = img[y:y+h, x:x+w]
            cv2.imwrite(image_path, cropped)
            return True, ""
        return False, "Crop cancelled by user."
    except Exception as e:
        return False, str(e)

def get_combined_image_cv2(img1_path, img2_path):
    try:
        img1 = cv2.imread(img1_path)
        img2 = cv2.imread(img2_path)
        
        if img1 is None or img2 is None:
            return None
            
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        
        max_h = max(h1, h2)
        if h1 < max_h:
            img1 = cv2.copyMakeBorder(img1, 0, max_h - h1, 0, 0, cv2.BORDER_CONSTANT, value=[0,0,0])
        if h2 < max_h:
            img2 = cv2.copyMakeBorder(img2, 0, max_h - h2, 0, 0, cv2.BORDER_CONSTANT, value=[0,0,0])
            
        return cv2.hconcat([img1, img2])
    except Exception as e:
        print(f"Combine Error: {e}")
        return None

def save_final_image(combined_cv2_img, file_name_code, output_dir):
    try:
        combined_rgb = cv2.cvtColor(combined_cv2_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(combined_rgb)
        
        # Add 9-digit code as watermark bottom right
        draw = ImageDraw.Draw(pil_img)
        try:
            font = ImageFont.truetype("arial.ttf", 60)
        except:
            font = ImageFont.load_default()
            
        bbox = draw.textbbox((0, 0), file_name_code, font=font)
        x = pil_img.size[0] - (bbox[2] - bbox[0]) - 60
        y = pil_img.size[1] - (bbox[3] - bbox[1]) - 60
        
        draw.text((x, y), file_name_code, font=font, fill="white", stroke_width=4, stroke_fill="black")
        
        # Save as 9-digit code
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(output_dir, f"{file_name_code}_{timestamp}.png")
        pil_img.save(save_path, format="PNG")
        return save_path
    except Exception as e:
        print(f"Save Error: {e}")
        return None
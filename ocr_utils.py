import pytesseract
import cv2
import re

def extract_9_digit_code(img_path):
    try:
        img = cv2.imread(img_path)
        if img is None:
            return None
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
        
        text = pytesseract.image_to_string(thresh)
        
        # Look for exactly 9 digits in a row
        matches = re.findall(r'\b\d{9}\b', text)
        if matches:
            return matches[0] # Return the first 9-digit number found
            
        return None
    except Exception as e:
        print(f"OCR Error: {e}")
        return None
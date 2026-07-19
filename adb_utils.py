import subprocess
import time

def run_adb(command):
    try:
        result = subprocess.run(f"adb {command}", shell=True, capture_output=True, text=True)
        return result.stdout.strip()
    except Exception as e:
        print(f"ADB Error: {e}")
        return ""

def get_connected_devices():
    try:
        out = run_adb("devices")
        lines = out.split('\n')
        devices = []
        for line in lines[1:]:
            if 'device' in line and 'unauthorized' not in line:
                devices.append(line.split('\t')[0])
        return devices
    except Exception as e:
        print(f"Failed to get devices: {e}")
        return []

def capture_and_pull(serial, save_path):
    try:
        prefix = f"-s {serial}"
        run_adb(f"{prefix} shell input keyevent 224") # Wake
        run_adb(f"{prefix} shell am start -a android.media.action.IMAGE_CAPTURE")
        time.sleep(1.5)
        run_adb(f"{prefix} shell input keyevent 27") # Capture
        time.sleep(2)
        
        out = run_adb(f"{prefix} shell ls -t /sdcard/DCIM/Camera")
        files = [f.strip() for f in out.split('\n') if f.lower().strip().endswith(('.jpg', '.jpeg', '.png'))]
        
        if not files:
            return False, f"No images found on device {serial}"
            
        latest_file = files[0]
        run_adb(f"{prefix} pull /sdcard/DCIM/Camera/{latest_file} {save_path}")
        run_adb(f"{prefix} shell input keyevent 3") # Home screen
        return True, ""
    except Exception as e:
        return False, str(e)
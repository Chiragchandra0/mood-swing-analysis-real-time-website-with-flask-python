import tkinter as tk
from gui import App
import traceback
import sys

def main():
    try:
        root = tk.Tk()
        app = App(root)
        root.mainloop()
    except Exception as e:
        # Catch unexpected global crashes
        error_msg = traceback.format_exc()
        print(f"CRITICAL ERROR:\n{error_msg}")
        
        # Fallback error dialog if UI totally crashes
        import tkinter.messagebox
        fallback_root = tk.Tk()
        fallback_root.withdraw()
        tkinter.messagebox.showerror("Critical Crash", f"Application failed to start:\n{error_msg}")
        sys.exit(1)

if __name__ == "__main__":
    main()
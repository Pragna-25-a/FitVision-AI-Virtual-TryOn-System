import os
import sys
import subprocess
import cv2
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import threading
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# PATH CONFIG
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HRVITON_DIR = os.path.join(BASE_DIR, "HR-VITON")

DATA_ROOT = os.path.join(HRVITON_DIR, "data", "test")
IMAGE_DIR = os.path.join(DATA_ROOT, "image")
CLOTH_DIR = os.path.join(DATA_ROOT, "cloth")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


class TryOnGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Try-On")
        self.root.geometry("1200x800")
        self.root.resizable(True, True)
        
        # Variables
        self.person_path = tk.StringVar(value="No person image selected")
        self.cloth_path = tk.StringVar(value="No cloth image selected")
        self.person_image = None
        self.cloth_image = None
        self.processing = False
        
        # Create UI
        self.create_widgets()
        
    def create_widgets(self):
        """Create all GUI widgets."""
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky="nsew")
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.columnconfigure(2, weight=1)
        main_frame.rowconfigure(3, weight=1)
        
        # ===== TITLE =====
        title_label = ttk.Label(main_frame, text="AI Virtual Try-On", 
                                font=("Arial", 18, "bold"))
        title_label.grid(row=0, column=0, columnspan=3, pady=10)
        
        # ===== LEFT PANEL: PERSON IMAGE =====
        person_frame = ttk.LabelFrame(main_frame, text="Person Image", padding="10")
        person_frame.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        person_frame.columnconfigure(0, weight=1)
        
        person_btn = ttk.Button(person_frame, text="Select Person Image", 
                               command=self.select_person_image)
        person_btn.grid(row=0, column=0, sticky="ew", pady=5)
        
        person_label = ttk.Label(person_frame, textvariable=self.person_path, 
                                foreground="blue", wraplength=180)
        person_label.grid(row=1, column=0, sticky="ew", pady=5)
        
        self.person_canvas = tk.Canvas(person_frame, bg="lightgray", height=250, width=200)
        self.person_canvas.grid(row=2, column=0, sticky="nsew", pady=5)
        person_frame.rowconfigure(2, weight=1)
        
        # ===== CENTER PANEL: CLOTH IMAGE =====
        cloth_frame = ttk.LabelFrame(main_frame, text="Cloth Image", padding="10")
        cloth_frame.grid(row=1, column=1, sticky="nsew", padx=5, pady=5)
        cloth_frame.columnconfigure(0, weight=1)
        
        cloth_btn = ttk.Button(cloth_frame, text="Select Cloth Image", 
                              command=self.select_cloth_image)
        cloth_btn.grid(row=0, column=0, sticky="ew", pady=5)
        
        cloth_label = ttk.Label(cloth_frame, textvariable=self.cloth_path, 
                               foreground="blue", wraplength=180)
        cloth_label.grid(row=1, column=0, sticky="ew", pady=5)
        
        self.cloth_canvas = tk.Canvas(cloth_frame, bg="lightgray", height=250, width=200)
        self.cloth_canvas.grid(row=2, column=0, sticky="nsew", pady=5)
        cloth_frame.rowconfigure(2, weight=1)
        
        # ===== RIGHT PANEL: CONTROLS =====
        control_frame = ttk.LabelFrame(main_frame, text="Processing", padding="10")
        control_frame.grid(row=1, column=2, sticky="nsew", padx=5, pady=5)
        control_frame.columnconfigure(0, weight=1)
        
        # Use HR-VITON checkbox
        self.use_hrviton = tk.BooleanVar(value=True)
        hrviton_check = ttk.Checkbutton(control_frame, text="Use HR-VITON\n(GPU Recommended)", 
                                       variable=self.use_hrviton)
        hrviton_check.grid(row=0, column=0, sticky="w", pady=10)
        
        # Process button
        self.process_btn = ttk.Button(control_frame, text="Process Try-On", 
                                     command=self.process_try_on)
        self.process_btn.grid(row=1, column=0, sticky="ew", pady=5)
        
        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(control_frame, variable=self.progress_var, 
                                           maximum=100, mode='indeterminate')
        self.progress_bar.grid(row=2, column=0, sticky="ew", pady=5)
        
        # Status label
        self.status_label = ttk.Label(control_frame, text="Ready", 
                                     foreground="green", wraplength=180)
        self.status_label.grid(row=3, column=0, sticky="ew", pady=10)
        
        # Info text
        info_text = ttk.Label(control_frame, 
                             text="1. Select person image\n2. Select cloth image\n3. Click 'Process Try-On'\n4. View result below",
                             justify="left", font=("Arial", 9))
        info_text.grid(row=4, column=0, sticky="ew", pady=10)
        
        # ===== OUTPUT PANEL (BOTTOM) =====
        output_frame = ttk.LabelFrame(main_frame, text="Output Result", padding="10")
        output_frame.grid(row=2, column=0, columnspan=3, sticky="nsew", padx=5, pady=5)
        output_frame.columnconfigure(0, weight=1)
        output_frame.rowconfigure(0, weight=1)
        
        self.output_canvas = tk.Canvas(output_frame, bg="lightgray")
        self.output_canvas.grid(row=0, column=0, sticky="nsew")
        
        # Save button
        save_btn = ttk.Button(output_frame, text="Save Output Image", 
                             command=self.save_output_image)
        save_btn.grid(row=1, column=0, sticky="ew", pady=5)
        
        main_frame.rowconfigure(2, weight=1)
        
    def select_person_image(self):
        """Select person image file."""
        filepath = filedialog.askopenfilename(
            title="Select Person Image (from test/image folder recommended)",
            initialdir=IMAGE_DIR,
            filetypes=[("Image Files", "*.jpg *.jpeg *.png"), ("All Files", "*.*")]
        )
        
        if filepath:
            filename = os.path.basename(filepath)
            self.person_path.set(filename)
            self.person_image = filepath
            self.display_preview(self.person_canvas, filepath, size=(200, 250))
            
            # Check if this image has all required files for HR-VITON
            self._check_hrviton_requirements(filename)
            
    def select_cloth_image(self):
        """Select cloth image file."""
        filepath = filedialog.askopenfilename(
            title="Select Cloth Image (from test/cloth folder recommended)",
            initialdir=CLOTH_DIR,
            filetypes=[("Image Files", "*.jpg *.jpeg *.png"), ("All Files", "*.*")]
        )
        
        if filepath:
            filename = os.path.basename(filepath)
            self.cloth_path.set(filename)
            self.cloth_image = filepath
            self.display_preview(self.cloth_canvas, filepath, size=(200, 250))
    
    def display_preview(self, canvas, image_path, size=(200, 250)):
        """Display image preview on canvas."""
        try:
            img = Image.open(image_path)
            img.thumbnail(size, Image.Resampling.LANCZOS)
            
            # Center the image on the canvas
            photo = ImageTk.PhotoImage(img)
            canvas.create_image(size[0]//2, size[1]//2, image=photo)
            canvas.image = photo
        except Exception as e:
            messagebox.showerror("Error", f"Could not load image: {e}")
    
    def _check_hrviton_requirements(self, image_filename):
        """Check if the image has all required files for HR-VITON."""
        # Convert jpg to png for parse files
        parse_name = image_filename.replace('.jpg', '.png').replace('.jpeg', '.png')
        
        required_files = {
            'image-parse-v3': parse_name,
            'cloth-mask': image_filename,
            'image-parse-agnostic-v3.2': parse_name,
            'openpose_img': image_filename.replace('.jpg', '_rendered.png').replace('.jpeg', '_rendered.png'),
            'openpose_json': image_filename.replace('.jpg', '_keypoints.json').replace('.jpeg', '_keypoints.json'),
        }
        
        missing_files = []
        data_path = os.path.join(HRVITON_DIR, "data", "test")
        
        for subdir, filename in required_files.items():
            full_path = os.path.join(data_path, subdir, filename)
            if not os.path.exists(full_path):
                missing_files.append(f"{subdir}/{filename}")
        
        return len(missing_files) == 0, missing_files
    
    def process_try_on(self):
        """Process the try-on (runs in background thread)."""
        if not self.person_image or not self.cloth_image:
            messagebox.showwarning("Warning", "Please select both person and cloth images.")
            return
        
        if self.processing:
            messagebox.showinfo("Info", "Processing already in progress...")
            return
        
        # Check if HR-VITON mode is selected and warn about requirements
        if self.use_hrviton.get():
            person_ok, person_missing = self._check_hrviton_requirements(os.path.basename(self.person_image))
            cloth_ok, cloth_missing = self._check_hrviton_requirements(os.path.basename(self.cloth_image))
            
            if not person_ok or not cloth_ok:
                msg = "⚠️ Missing HR-VITON support files!\n\n"
                if not person_ok:
                    msg += f"Person image missing:\n  " + "\n  ".join(person_missing) + "\n\n"
                if not cloth_ok:
                    msg += f"Cloth image missing:\n  " + "\n  ".join(cloth_missing) + "\n\n"
                msg += "HR-VITON requires preprocessing data (pose, segmentation, etc.)\n\n"
                msg += "⏳ Switching to SIMPLE TRY-ON MODE (no deep learning)\n\n"
                msg += "📌 TIP: Use images from test/image and test/cloth folders for best results!"
                
                messagebox.showwarning("Missing Files", msg)
                self.use_hrviton.set(False)  # Switch to simple mode
        
        self.processing = True
        self.process_btn.config(state="disabled")
        self.progress_bar.start()
        self.status_label.config(text="Processing...", foreground="orange")
        
        # Run in background thread
        thread = threading.Thread(target=self._do_process)
        thread.daemon = True
        thread.start()
    
    def _do_process(self):
        """Perform the actual processing."""
        try:
            use_hrviton = self.use_hrviton.get()
            
            if use_hrviton:
                result_path = self._run_hrviton(self.person_image, self.cloth_image)
            else:
                result_path = self._run_simple_tryon(self.person_image, self.cloth_image)
            
            # Display result
            self.root.after(0, self.display_result, result_path)
            self.root.after(0, lambda: self.status_label.config(
                text="✓ Processing Complete!", foreground="green"))
            
        except RuntimeError as e:
            error_msg = str(e)
            if "HR-VITON failed" in error_msg or "same file" in error_msg:
                # Fallback to simple try-on
                self.root.after(0, lambda: self.status_label.config(
                    text="Falling back to Simple Try-On...", foreground="orange"))
                try:
                    result_path = self._run_simple_tryon(self.person_image, self.cloth_image)
                    self.root.after(0, self.display_result, result_path)
                    self.root.after(0, lambda: self.status_label.config(
                        text="✓ Simple Try-On Complete!", foreground="green"))
                except Exception as fallback_error:
                    self.root.after(0, lambda: messagebox.showerror("Error", f"Fallback failed:\n\n{str(fallback_error)}"))
                    self.root.after(0, lambda: self.status_label.config(
                        text="✗ Processing Failed", foreground="red"))
            else:
                self.root.after(0, lambda: messagebox.showerror("Error", error_msg))
                self.root.after(0, lambda: self.status_label.config(
                    text="✗ Processing Failed", foreground="red"))
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", f"Processing failed:\n\n{str(e)}"))
            self.root.after(0, lambda: self.status_label.config(
                text="✗ Processing Failed", foreground="red"))
        
        finally:
            self.root.after(0, self._processing_done)
    
    def _run_hrviton(self, person_path, cloth_path):
        """Run HR-VITON processing."""
        import shutil
        
        # Extract filenames
        person_filename = os.path.basename(person_path)
        cloth_filename = os.path.basename(cloth_path)
        
        # If person and cloth are from different sources but have same filename, rename cloth
        if person_filename == cloth_filename and person_path != cloth_path:
            name, ext = os.path.splitext(cloth_filename)
            cloth_filename = f"{name}_cloth{ext}"
            print(f"[INFO] Renamed cloth to avoid conflict: {cloth_filename}")
        
        # Ensure files are in the correct directories
        person_full_path = os.path.join(IMAGE_DIR, person_filename)
        cloth_full_path = os.path.join(CLOTH_DIR, cloth_filename)
        
        # Copy person image if not already there
        if not os.path.exists(person_full_path):
            shutil.copy2(person_path, person_full_path)
            print(f"[INFO] Copied person image to: {person_full_path}")
        else:
            print(f"[INFO] Using existing person image: {person_full_path}")
        
        # Copy cloth image if not already there
        if not os.path.exists(cloth_full_path):
            shutil.copy2(cloth_path, cloth_full_path)
            print(f"[INFO] Copied cloth image to: {cloth_full_path}")
        else:
            print(f"[INFO] Using existing cloth image: {cloth_full_path}")
        
        # Write pairs1.txt
        pair_list_path = os.path.join(HRVITON_DIR, "data", "pairs1.txt")
        with open(pair_list_path, "w", encoding="utf-8") as f:
            f.write(f"{person_filename} {cloth_filename}\n")
        
        print(f"[INFO] Wrote pair to: {pair_list_path}")
        
        # Run HR-VITON
        python_exe = os.path.join(BASE_DIR, "venv", "Scripts", "python.exe")
        if not os.path.exists(python_exe):
            python_exe = sys.executable
        
        dataroot = os.path.join(HRVITON_DIR, "data")
        
        cmd = [
            python_exe,
            "test_generator.py",
            "--occlusion",
            "--cuda", "False",
            "--gpu_ids", "-1",
            "--dataroot", dataroot,
            "--data_list", "pairs1.txt",
            "--output_dir", OUTPUT_FOLDER,
        ]
        
        print("[INFO] Running HR-VITON with command:")
        print(" ".join(cmd))
        
        result = subprocess.run(cmd, cwd=HRVITON_DIR, capture_output=True, text=True)
        
        if result.returncode != 0:
            # Extract useful error message
            error_msg = result.stderr if result.stderr else result.stdout
            raise RuntimeError(f"HR-VITON failed:\n{error_msg}")
        
        # Find the latest PNG
        result_path = self._find_latest_png(OUTPUT_FOLDER)
        if not result_path:
            raise RuntimeError("HR-VITON ran but no output PNG found.")
        
        print(f"[INFO] HR-VITON output: {result_path}")
        return result_path
    
    def _find_latest_png(self, folder):
        """Find the newest PNG file in a folder."""
        pngs = []
        if not os.path.exists(folder):
            return None
        
        for f in os.listdir(folder):
            if f.lower().endswith(".png"):
                full = os.path.join(folder, f)
                pngs.append(full)
        
        if not pngs:
            return None
        
        pngs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return pngs[0]
    
    def _run_simple_tryon(self, person_path, cloth_path):
        """Run simple try-on fallback."""
        print("[INFO] Running SIMPLE try-on fallback...")
        
        person_bgr = cv2.imread(person_path)
        cloth_bgr = cv2.imread(cloth_path)
        
        if person_bgr is None:
            raise RuntimeError(f"Could not read person image: {person_path}")
        if cloth_bgr is None:
            raise RuntimeError(f"Could not read cloth image: {cloth_path}")
        
        person_rgb = cv2.cvtColor(person_bgr, cv2.COLOR_BGR2RGB)
        cloth_rgb = cv2.cvtColor(cloth_bgr, cv2.COLOR_BGR2RGB)
        
        h_p, w_p = person_rgb.shape[:2]
        
        # Masking Person
        mask = np.zeros((h_p, w_p), np.uint8)
        rect = (int(w_p * 0.05), int(h_p * 0.05), int(w_p * 0.9), int(h_p * 0.9))
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        cv2.grabCut(person_rgb, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
        person_mask = np.where((mask == 2) | (mask == 0), 0, 1).astype("uint8")
        person_cut = person_rgb * person_mask[:, :, np.newaxis]
        
        # Resize Cloth
        h_c, w_c = cloth_rgb.shape[:2]
        aspect_ratio = w_c / float(h_c)
        new_cloth_h = int(h_p * 0.45)
        new_cloth_w = int(new_cloth_h * aspect_ratio)
        new_cloth_w = min(new_cloth_w, w_p - 10)
        
        cloth_resized = cv2.resize(cloth_rgb, (new_cloth_w, new_cloth_h), interpolation=cv2.INTER_AREA)
        
        # Cloth Alpha
        cloth_gray = cv2.cvtColor(cloth_resized, cv2.COLOR_RGB2GRAY)
        _, cloth_alpha = cv2.threshold(cloth_gray, 240, 255, cv2.THRESH_BINARY_INV)
        cloth_alpha = cloth_alpha.astype(np.float32) / 255.0
        cloth_alpha_3 = np.dstack([cloth_alpha] * 3)
        
        # Overlay
        x_offset = (w_p - new_cloth_w) // 2
        y_offset = int(h_p * 0.2)
        result = person_cut.copy()
        
        roi = result[y_offset:y_offset + new_cloth_h, x_offset:x_offset + new_cloth_w, :]
        if roi.shape[0] == new_cloth_h and roi.shape[1] == new_cloth_w:
            blended = (roi * (1.0 - cloth_alpha_3) + cloth_resized * cloth_alpha_3).astype(np.uint8)
            result[y_offset:y_offset + new_cloth_h, x_offset:x_offset + new_cloth_w, :] = blended
        
        # Save
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(OUTPUT_FOLDER, f"simple_tryon_{timestamp}.png")
        
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 3, 1)
        plt.imshow(person_rgb)
        plt.title("Person")
        plt.axis("off")
        plt.subplot(1, 3, 2)
        plt.imshow(cloth_rgb)
        plt.title("Cloth")
        plt.axis("off")
        plt.subplot(1, 3, 3)
        plt.imshow(result)
        plt.title("Try-On Result")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"[INFO] Simple try-on result saved at: {output_path}")
        return output_path
    
    def display_result(self, image_path):
        """Display the result image on the output canvas."""
        try:
            img = Image.open(image_path)
            
            # Calculate size to fit canvas
            canvas_width = self.output_canvas.winfo_width()
            canvas_height = self.output_canvas.winfo_height()
            
            if canvas_width <= 1:
                canvas_width = 800
            if canvas_height <= 1:
                canvas_height = 400
            
            img.thumbnail((canvas_width - 10, canvas_height - 10), Image.Resampling.LANCZOS)
            
            photo = ImageTk.PhotoImage(img)
            self.output_canvas.create_image(canvas_width//2, canvas_height//2, image=photo)
            self.output_canvas.image = photo
            self.output_canvas.image_path = image_path
            
        except Exception as e:
            messagebox.showerror("Error", f"Could not display result: {e}")
    
    def save_output_image(self):
        """Save the current output image to a custom location."""
        if not hasattr(self.output_canvas, 'image_path'):
            messagebox.showwarning("Warning", "No output image to save. Process an image first.")
            return
        
        filepath = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG Files", "*.png"), ("JPEG Files", "*.jpg"), ("All Files", "*.*")]
        )
        
        if filepath:
            try:
                import shutil
                shutil.copy2(self.output_canvas.image_path, filepath)
                messagebox.showinfo("Success", f"Image saved to:\n{filepath}")
            except Exception as e:
                messagebox.showerror("Error", f"Could not save image: {e}")
    
    def _processing_done(self):
        """Called when processing is complete."""
        self.processing = False
        self.process_btn.config(state="normal")
        self.progress_bar.stop()


def main():
    root = tk.Tk()
    gui = TryOnGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()

import os
import glob
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

# ==============================================================================
# CONFIGURATION
# ==============================================================================
# Folder path where your raw Builder Base screenshots are stored
IMAGE_FOLDER = r"C:\\Users\\adwai\\Desktop\Adwait\\AI\\ClashOfClans\\DataSet\\BuilderBase"

# Master list of classes. 
# IMPORTANT: The index position corresponds directly to the YOLO class ID (0 to N).
# Never insert or delete from the middle of this list after labeling has started.
CLASSES = [
    # --- Core & Stages ---
    "Builder Hall",
    "O.T.T.O's Outpost",
    
    # --- Defenses ---
    "Cannon",
    "Double Cannon",
    "Archer Tower",
    "Hidden Tesla",
    "Firecrackers",
    "Crusher",
    "Guard Post",
    "Air Bombs",
    "Multi Mortar",
    "Roaster",
    "Giant Cannon",
    "Mega Tesla",
    "Lava Launcher",
    "X-Bow",
    "Wall",

    # --- Resource Buildings ---
    "Gold Mine",
    "Elixir Collector",
    "Gold Storage",
    "Elixir Storage",
    "Gem Mine",

    # --- Army Buildings ---
    "Army Camp",
    "Reinforcement Camp",
    "Builder Barracks",
    "Star Laboratory",
    "Healing Hut",

    # --- Hero Altars ---
    "Battle Machine Altar",
    "Battle Copter Altar",

    # --- Utility / Other ---
    "Clock Tower",
    "B.O.B Control",
    "B.O.T.O's Shack",
    
    # --- Obstacles ---
    "Obstacle"
]
# ==============================================================================


class YOLOLabeler(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Clash of Clans YOLO Dataset Labeler")
        self.geometry("1400x850")

        # Gather all image paths in the target directory
        self.image_paths = sorted(
            glob.glob(os.path.join(IMAGE_FOLDER, "*.jpg")) +
            glob.glob(os.path.join(IMAGE_FOLDER, "*.png")) +
            glob.glob(os.path.join(IMAGE_FOLDER, "*.jpeg"))
        )
        
        # State tracking variables
        self.current_index = 0
        self.current_image_path = None
        self.orig_image = None
        self.tk_image = None
        self.scale = 1.0  # Ratio used to map raw image pixels to screen canvas pixels

        # List of bounding box dicts for the current image: {'cls_id': int, 'bbox': (x1, y1, x2, y2)}
        self.boxes = []

        # Mouse click-and-drag coordinate tracking
        self.start_x = None
        self.start_y = None
        self.temp_rect = None

        # Currently selected class radio button ID
        self.selected_class_id = tk.IntVar(value=0)

        # Generate classes.txt in the dataset folder for YOLO training setup
        self.save_classes_file()

        # Build the user interface components
        self.create_layout()

        # Bind keyboard shortcuts for high-speed labeling workflow
        self.bind("<Key-d>", lambda e: self.next_image())
        self.bind("<Key-a>", lambda e: self.prev_image())
        self.bind("<Key-u>", lambda e: self.undo_box())
        self.bind("<Control-z>", lambda e: self.undo_box())

        # Load first image if available
        if self.image_paths:
            self.load_image(0)
        else:
            messagebox.showwarning("No Images Found", f"No images found in:\n{IMAGE_FOLDER}")

    def save_classes_file(self):
        """Writes the classes.txt metadata file required by YOLO model trainers."""
        if os.path.exists(IMAGE_FOLDER):
            classes_path = os.path.join(IMAGE_FOLDER, "classes.txt")
            with open(classes_path, "w") as f:
                for c in CLASSES:
                    f.write(f"{c}\n")

    def create_layout(self):
        """Constructs header, canvas, scrollable sidebar, and control buttons."""
        # Top metadata bar
        self.header_frame = tk.Frame(self, bg="#2b2b2b", height=40)
        self.header_frame.pack(fill=tk.X, side=tk.TOP)

        self.info_label = tk.Label(
            self.header_frame, text="", fg="white", bg="#2b2b2b", font=("Arial", 11, "bold")
        )
        self.info_label.pack(side=tk.LEFT, padx=15, pady=6)

        # Right-hand sidebar container
        self.sidebar = tk.Frame(self, width=300, bg="#f0f0f0", padx=10, pady=10)
        self.sidebar.pack(fill=tk.Y, side=tk.RIGHT)
        self.sidebar.pack_propagate(False)  # Keep sidebar width consistent

        tk.Label(
            self.sidebar, text="Select Building Class:", font=("Arial", 11, "bold"), bg="#f0f0f0"
        ).pack(anchor="w", pady=(0, 5))

        # Bottom Action Buttons (Packed first so they stay pinned at the bottom)
        btn_frame = tk.Frame(self.sidebar, bg="#f0f0f0")
        btn_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=5)

        tk.Button(btn_frame, text="Undo Last Box [U]", command=self.undo_box, bg="#e0e0e0", width=24).pack(pady=2)
        tk.Button(btn_frame, text="Clear All Boxes", command=self.clear_all_boxes, bg="#ffcccc", width=24).pack(pady=2)
        tk.Button(btn_frame, text="<< Previous [A]", command=self.prev_image, width=24).pack(pady=2)
        tk.Button(btn_frame, text="Save & Next [D] >>", command=self.next_image, bg="#c8e6c9", width=24, font=("Arial", 10, "bold")).pack(pady=4)

        # Scrollable middle list container for class radio buttons
        list_container = tk.Frame(self.sidebar, bg="#f0f0f0")
        list_container.pack(fill=tk.BOTH, expand=True, pady=5)

        scrollbar = ttk.Scrollbar(list_container, orient="vertical")
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        class_canvas = tk.Canvas(
            list_container, bg="#f0f0f0", highlightthickness=0, yscrollcommand=scrollbar.set
        )
        class_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=class_canvas.yview)

        self.class_frame = tk.Frame(class_canvas, bg="#f0f0f0")
        canvas_window = class_canvas.create_window((0, 0), window=self.class_frame, anchor="nw")

        def on_frame_configure(event):
            class_canvas.configure(scrollregion=class_canvas.bbox("all"))

        def on_canvas_configure(event):
            # Ensure radio button frame stretches to full width of scroll area
            class_canvas.itemconfig(canvas_window, width=event.width)

        self.class_frame.bind("<Configure>", on_frame_configure)
        class_canvas.bind("<Configure>", on_canvas_configure)

        # Mousewheel scroll support
        def on_mousewheel(event):
            # Windows scroll step
            class_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        class_canvas.bind_all("<MouseWheel>", on_mousewheel)

        # Populate Radio Buttons dynamically based on the master CLASSES list
        for idx, cls_name in enumerate(CLASSES):
            rb = tk.Radiobutton(
                self.class_frame,
                text=f"[{idx}] {cls_name}",
                variable=self.selected_class_id,
                value=idx,
                bg="#f0f0f0",
                anchor="w",
                font=("Arial", 9)
            )
            rb.pack(fill=tk.X, pady=1, anchor="w")

        # Main drawing canvas
        self.canvas = tk.Canvas(self, bg="#1e1e1e", cursor="cross")
        self.canvas.pack(fill=tk.BOTH, expand=True, side=tk.LEFT)

        # Mouse bindings for drawing bounding boxes
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)

    def load_image(self, index):
        """Loads, scales, displays the target image, and loads saved labels."""
        if not (0 <= index < len(self.image_paths)):
            return

        self.current_index = index
        self.current_image_path = self.image_paths[index]
        self.boxes = []

        filename = os.path.basename(self.current_image_path)
        self.info_label.config(text=f"[{index + 1}/{len(self.image_paths)}]  {filename}")

        # Open raw image
        self.orig_image = Image.open(self.current_image_path)
        orig_w, orig_h = self.orig_image.size

        # Force UI update to determine actual pixel dimensions of the canvas area
        self.update_idletasks()

        # Get canvas size, falling back to sensible defaults if not yet rendered
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        if canvas_w <= 50:
            canvas_w = 1050
        if canvas_h <= 50:
            canvas_h = 750

        # Maintain aspect ratio while scaling to fit canvas
        scale_w = canvas_w / orig_w
        scale_h = canvas_h / orig_h
        self.scale = min(scale_w, scale_h, 1.0)  # Don't upscale small images

        # Ensure dimensions are at least 1 pixel
        disp_w = max(1, int(orig_w * self.scale))
        disp_h = max(1, int(orig_h * self.scale))

        resized = self.orig_image.resize((disp_w, disp_h), Image.Resampling.LANCZOS)
        self.tk_image = ImageTk.PhotoImage(resized)

        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.tk_image, anchor="nw")

        # Parse and display existing labels if previously annotated
        self.load_yolo_labels()
        self.redraw_boxes()

    def load_yolo_labels(self):
        """Reads YOLO format (.txt) and converts normalized coordinates back to pixels."""
        txt_path = os.path.splitext(self.current_image_path)[0] + ".txt"
        if not os.path.exists(txt_path):
            return

        orig_w, orig_h = self.orig_image.size
        with open(txt_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id = int(parts[0])
                    xc, yc, w, h = map(float, parts[1:])

                    # Un-normalize YOLO bounding coordinates back to native image pixels
                    xmin = (xc - w / 2) * orig_w
                    ymin = (yc - h / 2) * orig_h
                    xmax = (xc + w / 2) * orig_w
                    ymax = (yc + h / 2) * orig_h

                    self.boxes.append({
                        "cls_id": cls_id,
                        "bbox": (xmin, ymin, xmax, ymax)
                    })

    def save_yolo_labels(self):
        """Converts pixel annotations to YOLO format and saves to a .txt file."""
        if not self.current_image_path or not self.orig_image:
            return

        txt_path = os.path.splitext(self.current_image_path)[0] + ".txt"
        orig_w, orig_h = self.orig_image.size

        # If all boxes were deleted, remove the stale .txt file
        if not self.boxes:
            if os.path.exists(txt_path):
                os.remove(txt_path)
            return

        with open(txt_path, "w") as f:
            for item in self.boxes:
                cls_id = item["cls_id"]
                xmin, ymin, xmax, ymax = item["bbox"]

                # YOLO normalization: center_x, center_y, width, height (values between 0.0 and 1.0)
                xc = ((xmin + xmax) / 2) / orig_w
                yc = ((ymin + ymax) / 2) / orig_h
                w = (xmax - xmin) / orig_w
                h = (ymax - ymin) / orig_h

                f.write(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

    def redraw_boxes(self):
        """Renders bounding box rectangles and class name badges on the canvas."""
        self.canvas.delete("box")
        for item in self.boxes:
            cls_id = item["cls_id"]
            xmin, ymin, xmax, ymax = item["bbox"]

            # Map raw pixel values to canvas display coordinates
            cx1 = xmin * self.scale
            cy1 = ymin * self.scale
            cx2 = xmax * self.scale
            cy2 = ymax * self.scale

            name = CLASSES[cls_id] if cls_id < len(CLASSES) else f"ID {cls_id}"

            # Draw bounding box and background text badge
            self.canvas.create_rectangle(cx1, cy1, cx2, cy2, outline="#00ff00", width=2, tags="box")
            self.canvas.create_rectangle(cx1, cy1 - 16, cx1 + len(name) * 8 + 6, cy1, fill="#00aa00", outline="", tags="box")
            self.canvas.create_text(cx1 + 3, cy1 - 8, text=name, fill="white", font=("Arial", 9, "bold"), anchor="w", tags="box")

    def on_mouse_down(self, event):
        """Registers the initial corner when clicking down."""
        self.start_x = event.x
        self.start_y = event.y
        self.temp_rect = self.canvas.create_rectangle(
            self.start_x, self.start_y, self.start_x, self.start_y, outline="#ffff00", width=2
        )

    def on_mouse_drag(self, event):
        """Updates the live preview rectangle as the user drags."""
        if self.temp_rect:
            self.canvas.coords(self.temp_rect, self.start_x, self.start_y, event.x, event.y)

    def on_mouse_up(self, event):
        """Finalizes the box on mouse release and appends it to tracking list."""
        if not self.temp_rect:
            return

        self.canvas.delete(self.temp_rect)
        self.temp_rect = None

        # Convert canvas click coordinates back to original unscaled image pixels
        x1 = min(self.start_x, event.x) / self.scale
        y1 = min(self.start_y, event.y) / self.scale
        x2 = max(self.start_x, event.x) / self.scale
        y2 = max(self.start_y, event.y) / self.scale

        # Ignore accidental tiny clicks
        if (x2 - x1) > 8 and (y2 - y1) > 8:
            cls_id = self.selected_class_id.get()
            self.boxes.append({
                "cls_id": cls_id,
                "bbox": (x1, y1, x2, y2)
            })
            self.redraw_boxes()

    def undo_box(self):
        """Removes the most recent box drawn on the current image."""
        if self.boxes:
            self.boxes.pop()
            self.redraw_boxes()

    def clear_all_boxes(self):
        """Clears all drawn boxes on the current image."""
        self.boxes = []
        self.redraw_boxes()

    def next_image(self):
        """Saves current annotations and advances to the next screenshot."""
        self.save_yolo_labels()
        if self.current_index + 1 < len(self.image_paths):
            self.load_image(self.current_index + 1)
        else:
            messagebox.showinfo("Finished", "You have reached the end of the folder!")

    def prev_image(self):
        """Saves current annotations and steps back to the previous screenshot."""
        self.save_yolo_labels()
        if self.current_index - 1 >= 0:
            self.load_image(self.current_index - 1)


if __name__ == "__main__":
    app = YOLOLabeler()
    app.mainloop()
"""
Класичний GUI додаток для класифікації військового транспорту.
Використовує стандартний tkinter для простого та швидкого інтерфейсу.
"""

import os
import sys
import threading
from typing import Optional

import torch
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox

# Try both import styles to work in-package and as script
try:
    from src.predict import load_model, build_transform  # type: ignore
except Exception:
    try:
        from predict import load_model, build_transform  # type: ignore
    except Exception:
        # Minimal fallbacks if predict module import fails
        import torch.nn as nn
        from torchvision import transforms, models

        def load_model(ckpt_path: str, device: torch.device):
            ckpt = torch.load(ckpt_path, map_location=device)
            classes = ckpt["classes"]
            class_to_idx = ckpt["class_to_idx"]
            image_size = ckpt.get("image_size", 224)

            model = models.resnet18(weights=None)
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, len(classes))
            model.load_state_dict(ckpt["model_state"])
            model.eval().to(device)
            return model, classes, class_to_idx, image_size

        def build_transform(image_size: int):
            return transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])


APP_TITLE = "🚛 Класичний GUI Класифікатор Військового Транспорту"


def find_default_checkpoint() -> Optional[str]:
    """
    Знаходить шлях до збереженої моделі.
    Шукає у PyInstaller bundle data dir, папці скрипта, та робочій директорії.
    """
    candidate_rel = os.path.join("artifacts", "model_best.pt")

    # If running from PyInstaller bundle
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        p = os.path.join(sys._MEIPASS, candidate_rel)  # type: ignore[attr-defined]
        if os.path.exists(p):
            return p

    # Next to the executable/script
    base_dir = os.path.dirname(sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__))
    p2 = os.path.join(base_dir, candidate_rel)
    if os.path.exists(p2):
        return p2

    # Current working directory
    p3 = os.path.abspath(candidate_rel)
    if os.path.exists(p3):
        return p3

    return None


class App:
    """Основний клас додатку з класичним GUI інтерфейсом."""
    
    def __init__(self, root: tk.Tk):
        """Ініціалізація додатку."""
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("760x560")
        self.root.minsize(640, 480)

        # UI elements
        self.top_frame = tk.Frame(root)
        self.top_frame.pack(fill=tk.X, padx=10, pady=10)

        self.btn_select = tk.Button(self.top_frame, text="📁 Вибрати зображення", command=self.on_select_image)
        self.btn_select.pack(side=tk.LEFT)

        self.pred_label = tk.Label(self.top_frame, text="🎯 Прогноз: —", font=("Arial", 12, "bold"))
        self.pred_label.pack(side=tk.LEFT, padx=15)

        self.prob_label = tk.Label(self.top_frame, text="", font=("Arial", 10))
        self.prob_label.pack(side=tk.LEFT, padx=10)

        self.canvas = tk.Canvas(root, bg="#f0f0f0")
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Runtime
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else (
                "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"
            )
        )
        self.model = None
        self.classes = []
        self.image_size = 224
        self.tf = None
        self.photo = None  # keep reference

        self.status = tk.StringVar(value=f"🖥️ Пристрій: {self.device}")
        self.statusbar = tk.Label(root, textvariable=self.status, bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.statusbar.pack(side=tk.BOTTOM, fill=tk.X)

        # Try to load model at startup
        self.ckpt_path = find_default_checkpoint()
        if self.ckpt_path is None:
            self.status.set("❌ Модель не знайдена. Будь ласка, помістіть artifacts/model_best.pt поряд з додатком.")
        else:
            self.status.set(f"🔄 Завантажую модель з: {self.ckpt_path}")
            self.root.after(50, self._load_model_async)

    def _load_model_async(self):
        def _load():
            try:
                model, classes, _, image_size = load_model(self.ckpt_path, self.device)  # type: ignore[arg-type]
                self.model = model
                self.classes = classes
                self.image_size = image_size
                self.tf = build_transform(image_size)
                self._set_status(f"✅ Модель завантажена. Класи: {', '.join(self.classes)}")
            except Exception as e:
                self._set_status(f"❌ Помилка завантаження моделі: {e}")
        threading.Thread(target=_load, daemon=True).start()

    def _set_status(self, text: str):
        def _update():
            self.status.set(text)
        self.root.after(0, _update)

    def on_select_image(self):
        if self.model is None or self.tf is None:
            messagebox.showwarning("Модель не готова", "Модель ще не завантажена. Будь ласка, зачекайте.")
            return
        filetypes = [
            ("Файли зображень", ".jpg .jpeg .png .bmp .tif .tiff .webp"),
            ("Всі файли", "*.*"),
        ]
        path = filedialog.askopenfilename(title="Вибрати зображення", filetypes=filetypes)
        if not path:
            return
        self._display_image(path)
        self._predict_async(path)

    def _display_image(self, path: str):
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            messagebox.showerror("Помилка", f"Не вдалося відкрити зображення: {e}")
            return

        # Fit image to canvas while keeping aspect
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        if cw < 10 or ch < 10:
            cw, ch = 720, 420
        img_copy = img.copy()
        img_copy.thumbnail((cw, ch))
        self.photo = ImageTk.PhotoImage(img_copy)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.photo, anchor=tk.CENTER)

    def _predict_async(self, path: str):
        self.pred_label.config(text="🎯 Прогноз: …")
        self.prob_label.config(text="")

        def _run():
            try:
                img = Image.open(path).convert("RGB")
                x = self.tf(img).unsqueeze(0).to(self.device)  # type: ignore[operator]
                with torch.no_grad():
                    logits = self.model(x)
                    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                top = int(probs.argmax())
                pred = self.classes[top]
                conf = float(probs[top])
                details = ", ".join([f"{c}: {probs[i]:.2f}" for i, c in enumerate(self.classes)])

                def _update():
                    self.pred_label.config(text=f"🎯 Прогноз: {pred} ({conf:.2f})")
                    self.prob_label.config(text=details)
                    self._set_status("✅ Готовий")

                self.root.after(0, _update)
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Помилка", f"Помилка прогнозування: {e}"))

        self._set_status("🔄 Виконую прогнозування…")
        threading.Thread(target=_run, daemon=True).start()


def main():
    root = tk.Tk()
    app = App(root)

    # If an image path was passed as argv (e.g., drag-and-drop on exe), run it
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        # Defer until model likely loads
        def _later():
            if app.model is None:
                root.after(100, _later)
            else:
                app._display_image(sys.argv[1])
                app._predict_async(sys.argv[1])
        root.after(300, _later)

    root.mainloop()


if __name__ == "__main__":
    main()


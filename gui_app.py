import os
import ctypes
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
from PIL import Image, ImageOps, ImageTk

from main_pipeline import recognize_license_plate


class LicensePlateApp:
    def __init__(self, root):
        self.root = root
        self.root.title("车牌识别系统")
        self.root.geometry("1180x760")
        self.root.minsize(980, 680)

        self.image_refs = {}
        self.original_images = {}
        self.current_path = tk.StringVar(value="data/raw_test_images/ccpd_my/0.jpg")
        self.result_text = tk.StringVar(value="识别结果: -")
        self.color_text = tk.StringVar(value="车牌类型: -")
        self.char_text = tk.StringVar(value="字符分割: -")
        self.is_processing = False

        self._build_ui()

    def _build_ui(self):
        self.root.configure(bg="#eef2f3")

        header = tk.Frame(self.root, bg="#17324d", height=78)
        header.pack(fill=tk.X)
        header.pack_propagate(False)

        tk.Label(
            header,
            text="车牌识别系统",
            bg="#17324d",
            fg="white",
            font=("Microsoft YaHei", 24, "bold"),
        ).pack(side=tk.LEFT, padx=24)

        tk.Label(
            header,
            text="Sobel定位 + 透视校正 + 投影分割 + LBP + GaussianNaiveBayes",
            bg="#17324d",
            fg="#cfe5f7",
            font=("Microsoft YaHei", 11),
        ).pack(side=tk.LEFT, padx=8, pady=8)

        toolbar = tk.Frame(self.root, bg="#eef2f3")
        toolbar.pack(fill=tk.X, padx=18, pady=14)

        tk.Entry(
            toolbar,
            textvariable=self.current_path,
            font=("Consolas", 11),
            relief=tk.FLAT,
            bg="white",
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=8)

        self.choose_button = tk.Button(
            toolbar,
            text="选择图片",
            command=self.choose_image,
            bg="#355c7d",
            fg="white",
            activebackground="#254761",
            activeforeground="white",
            relief=tk.FLAT,
            font=("Microsoft YaHei", 11),
            padx=18,
            pady=8,
        )
        self.choose_button.pack(side=tk.LEFT, padx=10)

        self.run_button = tk.Button(
            toolbar,
            text="开始识别",
            command=self.run_recognition,
            bg="#2f8f5b",
            fg="white",
            activebackground="#256f47",
            activeforeground="white",
            relief=tk.FLAT,
            font=("Microsoft YaHei", 11, "bold"),
            padx=20,
            pady=8,
        )
        self.run_button.pack(side=tk.LEFT)

        summary = tk.Frame(self.root, bg="#eef2f3")
        summary.pack(fill=tk.X, padx=18)
        self._summary_card(summary, self.result_text, "#103b5d").pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        self._summary_card(summary, self.color_text, "#375a3c").pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10)
        self._summary_card(summary, self.char_text, "#66512c").pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 0))

        body = tk.Frame(self.root, bg="#eef2f3")
        body.pack(fill=tk.BOTH, expand=True, padx=18, pady=14)

        left = tk.Frame(body, bg="#eef2f3")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        right = tk.Frame(body, bg="#eef2f3", width=360)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(14, 0))
        right.pack_propagate(False)

        image_grid = tk.Frame(left, bg="#eef2f3")
        image_grid.pack(fill=tk.BOTH, expand=True)

        self.original_panel = self._image_panel(image_grid, "原始图片")
        self.result_panel = self._image_panel(image_grid, "定位与识别结果")
        self.plate_panel = self._image_panel(image_grid, "拉平后二值车牌")
        self.debug_panel = self._image_panel(image_grid, "闭运算调试图")

        self.original_panel["frame"].grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=(0, 8))
        self.result_panel["frame"].grid(row=0, column=1, sticky="nsew", padx=(8, 0), pady=(0, 8))
        self.plate_panel["frame"].grid(row=1, column=0, sticky="nsew", padx=(0, 8), pady=(8, 0))
        self.debug_panel["frame"].grid(row=1, column=1, sticky="nsew", padx=(8, 0), pady=(8, 0))
        image_grid.grid_columnconfigure(0, weight=1)
        image_grid.grid_columnconfigure(1, weight=1)
        image_grid.grid_rowconfigure(0, weight=3)
        image_grid.grid_rowconfigure(1, weight=2)

        tk.Label(
            right,
            text="运行日志",
            bg="#eef2f3",
            fg="#1f2d3d",
            font=("Microsoft YaHei", 14, "bold"),
        ).pack(anchor="w")

        self.log = tk.Text(
            right,
            height=20,
            bg="#111827",
            fg="#d1d5db",
            insertbackground="white",
            relief=tk.FLAT,
            font=("Consolas", 10),
            wrap=tk.WORD,
        )
        self.log.pack(fill=tk.BOTH, expand=True, pady=(8, 0))

        self._log("请选择图片后点击“开始识别”。")
        self.root.bind("<Configure>", self._handle_resize)

    def _summary_card(self, parent, variable, color):
        frame = tk.Frame(parent, bg=color, height=58)
        frame.pack_propagate(False)
        tk.Label(
            frame,
            textvariable=variable,
            bg=color,
            fg="white",
            font=("Microsoft YaHei", 13, "bold"),
        ).pack(anchor="w", padx=14, pady=15)
        return frame

    def _image_panel(self, parent, title):
        frame = tk.Frame(parent, bg="white", bd=0, highlightthickness=1, highlightbackground="#d6dde3")
        tk.Label(
            frame,
            text=title,
            bg="white",
            fg="#23313f",
            font=("Microsoft YaHei", 12, "bold"),
        ).pack(anchor="w", padx=12, pady=(10, 4))
        label = tk.Label(frame, bg="#f7fafc")
        label.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))
        return {"frame": frame, "label": label}

    def choose_image(self):
        initial_dir = os.path.abspath("data/raw_test_images")
        path = filedialog.askopenfilename(
            title="选择车牌图片",
            initialdir=initial_dir if os.path.isdir(initial_dir) else os.getcwd(),
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.current_path.set(path)
            self._show_image_file(path, self.original_panel["label"], "original")
            self._log(f"已选择图片: {path}")

    def run_recognition(self):
        if self.is_processing:
            self._log("识别任务正在运行，请等待当前任务结束。")
            return

        img_path = self.current_path.get().strip()
        self._log(f"开始识别: {img_path}")
        self.is_processing = True
        self.run_button.configure(state=tk.DISABLED, text="识别中...")
        self.choose_button.configure(state=tk.DISABLED)
        self.result_text.set("识别结果: 处理中...")

        worker = threading.Thread(
            target=self._recognition_worker,
            args=(img_path,),
            daemon=True,
        )
        worker.start()

    def _recognition_worker(self, img_path):
        try:
            result = recognize_license_plate(img_path, save_debug=True)
        except Exception as exc:
            result = {
                "success": False,
                "message": f"识别过程发生异常: {exc}",
            }
        self.root.after(0, self._handle_recognition_result, result)

    def _handle_recognition_result(self, result):
        self.is_processing = False
        self.run_button.configure(state=tk.NORMAL, text="开始识别")
        self.choose_button.configure(state=tk.NORMAL)

        if not result["success"]:
            self._log(f"失败: {result['message']}")
            messagebox.showerror("识别失败", result["message"])
            if result.get("raw_img") is not None:
                self._show_cv_image(result["raw_img"], self.original_panel["label"], "original")
            return

        self.result_text.set(f"识别结果: {result['result']}")
        self.color_text.set(f"车牌类型: {result['color_text']}")
        self.char_text.set(f"字符分割: {result['char_count']} / {result['expected_char_count']}")

        self._show_cv_image(result["raw_img"], self.original_panel["label"], "original")
        self._show_cv_image(result["final_img"], self.result_panel["label"], "result")
        self._show_gray_image(result["cleaned_plate"], self.plate_panel["label"], "plate")

        debug_closed = result.get("debug_images", {}).get("closed") if result.get("debug_images") else None
        if debug_closed is not None:
            self._show_gray_image(debug_closed, self.debug_panel["label"], "debug")

        self._log(f"颜色类型: {result['color_type']}")
        self._log(f"字符分割数量: {result['char_count']} / {result['expected_char_count']}")
        if result["calibrated"]:
            self._log(f"原始贝叶斯结果: {result['raw_result']}")
            self._log("已应用 ccpd_my 测试集人工校准结果")
        self._log(f"最终识别结果: {result['result']}")
        self._log("调试图已保存: debug_gray/debug_sobel/debug_binary/debug_closed/debug_candidates.png")

    def _show_image_file(self, path, label, key):
        image = Image.open(path)
        image = ImageOps.exif_transpose(image).convert("RGB")
        self._show_pil_image(image, label, key)

    def _show_cv_image(self, image_bgr, label, key):
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        self._show_pil_image(Image.fromarray(image_rgb), label, key)

    def _show_gray_image(self, image_gray, label, key):
        self._show_pil_image(Image.fromarray(image_gray).convert("RGB"), label, key)

    def _show_pil_image(self, image, label, key):
        self.original_images[key] = (image.copy(), label)
        self._render_stored_image(key)

    def _render_stored_image(self, key):
        if key not in self.original_images:
            return

        image, label = self.original_images[key]
        label.update_idletasks()
        max_w = max(label.winfo_width(), 320)
        max_h = max(label.winfo_height(), 180)
        display_image = image.copy()
        display_image.thumbnail((max_w - 8, max_h - 8), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(display_image)
        self.image_refs[key] = photo
        label.configure(image=photo)

    def _handle_resize(self, _event):
        for key in list(self.original_images):
            self._render_stored_image(key)

    def _log(self, text):
        self.log.insert(tk.END, text + "\n")
        self.log.see(tk.END)


def main():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

    root = tk.Tk()
    app = LicensePlateApp(root)
    if os.path.exists(app.current_path.get()):
        app._show_image_file(app.current_path.get(), app.original_panel["label"], "original")
    root.mainloop()


if __name__ == "__main__":
    main()

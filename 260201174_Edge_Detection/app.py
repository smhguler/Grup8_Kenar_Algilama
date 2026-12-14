"""Kenar algılama projesinin masaüstü demosu."""

import json
import tkinter as tk
from pathlib import Path
from time import perf_counter
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageOps, ImageTk

import kendi_canny
import opencv_kenar
from deney import LOW_RATIO, PHOTO, REGIONAL_NOISE, ROOT, noisy, scene
from edge_detection import (
    AVAILABLE_METHODS, DUAL_THRESHOLD_METHODS, LOCAL, LOCAL_NOISE_GAIN, METHODS,
    OPENCV_CANNY, THINNED_METHODS, detect, gray_image, grayscale, local_high_threshold,
    open_rgb, opencv_canny, overlay_edges,
)

BG = "#0d1726"
SURFACE = "#172539"
FIELD = "#22344c"
INK = "#f1f7fd"
MUTED = "#adc1d6"
ACCENT = "#5cdaf2"
WELL = "#090f19"
FONT = "Segoe UI"
MAX_DEMO_SIDE = 1600

MASK = "Kenar haritası"
OVERLAY = "Renkli bindirme"
MAGNITUDE = "Gradyan büyüklüğü"
THINNED = "İnceltilmiş gradyan"
SMOOTHED = "Gauss çıktısı"
TRUTH = "Referans sınır"
LOCAL_THRESHOLD = "Yerel üst eşik"
COMPARE = "Canny ile karşılaştır"
OPENCV_COMPARE = "OpenCV ile karşılaştır"
# Gradyan, inceltilmiş gradyan ve yerel eşik aynı parlaklık ölçeğinde gösterilir.
GRADIENT_VIEW_SCALE = 3


def load_defaults():
    """Deneyde seçilen eşikleri ve kazancı oku; dosya yoksa sabit değerleri kullan."""
    high = {"Sobel": 0.12, "Prewitt": 0.12, "Canny": 0.14, LOCAL: 0.14}
    gain = LOCAL_NOISE_GAIN
    try:
        with (ROOT / "sonuclar" / "ozet.json").open(encoding="utf-8") as stream:
            summary = json.load(stream)
        high.update({m: float(summary["ust_esikler"][m]) for m in METHODS})
        gain = float(summary["yerel_kazanc"])
    except (OSError, KeyError, TypeError, ValueError):
        pass
    high[OPENCV_CANNY] = high["Canny"]
    return {m: f"{h:.2f}" for m, h in high.items()}, f"{gain:g}"


DEFAULT_HIGH, DEFAULT_GAIN = load_defaults()


def number(text, label):
    try:
        return float(text.replace(",", "."))
    except ValueError:
        raise ValueError(f"{label} için sayı girin.") from None


class ImagePanel:
    def __init__(self, parent, title):
        self.frame = tk.Frame(parent, bg=SURFACE, padx=12, pady=12)
        self.title = tk.StringVar(value=title)
        tk.Label(
            self.frame, textvariable=self.title, bg=SURFACE, fg=INK,
            font=(FONT, 12, "bold"), anchor="w",
        ).pack(fill="x", pady=(0, 8))
        self.canvas = tk.Canvas(self.frame, bg=WELL, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.image_id = self.canvas.create_image(0, 0, anchor="center")
        self.preview = None
        self.photo = None
        self.resize_job = None
        self.canvas.bind("<Configure>", self.schedule_draw)

    def schedule_draw(self, _event=None):
        if self.resize_job is not None:
            self.canvas.after_cancel(self.resize_job)
        self.resize_job = self.canvas.after_idle(self.redraw)

    def show(self, image):
        self.preview = image
        self.schedule_draw()

    def redraw(self):
        self.resize_job = None
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        if self.preview is None or width < 2 or height < 2:
            self.canvas.itemconfigure(self.image_id, image="")
            return
        preview = ImageOps.contain(self.preview, (width, height), Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(preview)
        self.canvas.itemconfigure(self.image_id, image=self.photo)
        self.canvas.coords(self.image_id, width // 2, height // 2)


class EdgeDemo:
    def __init__(self, root):
        self.root = root
        self.source = None
        self.truth = None
        self.result = None
        self.baseline = None
        self.regional = False
        self.source_name = ""
        self.original_size = None
        self.display_input = None
        self.method = tk.StringVar(value="Canny")
        self.view = tk.StringVar(value=MASK)
        self.sigma = tk.StringVar(value="1.20")
        self.low = tk.StringVar()
        self.high = tk.StringVar()
        self.gain = tk.StringVar(value=DEFAULT_GAIN)
        self.noise = tk.StringVar(value="0.00")
        self.set_default_thresholds("Canny")
        self.status = tk.StringVar()

        root.title("Kenar Algılama - Grup 8")
        root.configure(bg=BG)
        root.geometry("1200x760")
        root.minsize(940, 620)
        self.configure_styles()
        self.build()
        root.bind("<Control-o>", lambda _event: self.choose_image())
        root.bind("<Control-s>", lambda _event: self.save_view())
        self.load_synthetic()

    def configure_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("Demo.TCombobox", font=(FONT, 11), padding=(8, 7),
                        background=FIELD, bordercolor=FIELD, arrowcolor=INK)
        style.map("Demo.TCombobox", fieldbackground=[("readonly", FIELD)],
                  foreground=[("readonly", INK)], selectbackground=[("readonly", FIELD)],
                  selectforeground=[("readonly", INK)])
        style.configure("Demo.TSpinbox", font=(FONT, 11), padding=(8, 7),
                        background=FIELD, bordercolor=FIELD, fieldbackground=FIELD,
                        foreground=INK, arrowcolor=INK, insertcolor=INK)
        style.map("Demo.TSpinbox", foreground=[("disabled", MUTED)],
                  fieldbackground=[("disabled", SURFACE)])
        self.root.option_add("*TCombobox*Listbox.background", FIELD)
        self.root.option_add("*TCombobox*Listbox.foreground", INK)
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#325676")
        self.root.option_add("*TCombobox*Listbox.selectForeground", INK)
        # Yazı tipi adı boşluk içerdiği için demet olarak verilir. "Segoe UI 11" yazılırsa
        # Tk boyutu "UI" sanar ve açılır liste hiç açılmaz.
        self.root.option_add("*TCombobox*Listbox.font", (FONT, 11))

    def button(self, parent, text, command, primary=False):
        return tk.Button(
            parent, text=text, command=command, bg=ACCENT if primary else FIELD,
            fg=BG if primary else INK, activebackground="#9de9fb" if primary else "#2b4864",
            activeforeground=BG if primary else INK, borderwidth=0, cursor="hand2",
            padx=12, pady=8, font=(FONT, 10, "bold"), highlightthickness=1,
            highlightbackground=BG, highlightcolor=ACCENT,
        )

    def build(self):
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=24, pady=(18, 16))
        labels = tk.Frame(header, bg=BG)
        labels.pack(side="left")
        tk.Label(labels, text="Kenar Algılama", bg=BG, fg=INK,
                 font=(FONT, 25, "bold"), anchor="w").pack(fill="x")
        tk.Label(labels, text="Bilgisayarlı Görmenin Temelleri  /  Grup 8",
                 bg=BG, fg=MUTED, font=(FONT, 10), anchor="w").pack(fill="x")
        actions = tk.Frame(header, bg=BG)
        actions.pack(side="right")
        for text, handler in (
            ("Sentetik örnek", self.load_synthetic),
            ("Bölgesel örnek", self.load_regional),
            ("Fotoğraf örneği", self.load_photo),
            ("Görsel aç", self.choose_image),
        ):
            self.button(actions, text, handler).pack(side="left", padx=(8, 0))

        controls = tk.Frame(self.root, bg=SURFACE, padx=12, pady=10)
        controls.pack(fill="x", padx=24)
        method_box = self.combo(controls, 0, "Yöntem", self.method, AVAILABLE_METHODS, 14)
        method_box.bind("<<ComboboxSelected>>", self.change_method)
        self.spin(controls, 1, "Gauss σ", self.sigma, 5.0, 0.1)
        self.low_input = self.spin(controls, 2, "Alt eşik", self.low, 1.0, 0.01)
        self.spin(controls, 3, "Üst eşik", self.high, 1.0, 0.01)
        self.gain_input = self.spin(controls, 4, "Kazanç", self.gain, 20.0, 0.5)
        self.spin(controls, 5, "Gürültü σ", self.noise, 0.30, 0.01)
        self.view_box = self.combo(controls, 6, "Görünüm", self.view, (), 21)
        self.view_box.bind("<<ComboboxSelected>>", lambda _: self.update_view())
        controls.columnconfigure(7, weight=1)
        self.button(controls, "Uygula", self.run, True).grid(
            row=0, column=7, sticky="se", padx=(4, 8), pady=(17, 0)
        )
        self.button(controls, "PNG kaydet", self.save_view).grid(
            row=0, column=8, sticky="se", pady=(17, 0)
        )

        panels = tk.Frame(self.root, bg=BG)
        panels.pack(fill="both", expand=True, padx=24, pady=(14, 10))
        panels.columnconfigure((0, 1), weight=1, uniform="preview")
        panels.rowconfigure(0, weight=1)
        self.input_panel = ImagePanel(panels, "Girdi")
        self.output_panel = ImagePanel(panels, "Çıktı")
        self.input_panel.frame.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.output_panel.frame.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        tk.Label(self.root, textvariable=self.status, bg=BG, fg=MUTED,
                 font=(FONT, 10), anchor="w").pack(fill="x", padx=26, pady=(0, 12))

    def field(self, parent, col, label):
        frame = tk.Frame(parent, bg=SURFACE)
        frame.grid(row=0, column=col, sticky="sw", padx=(0, 8))
        tk.Label(frame, text=label, bg=SURFACE, fg=MUTED,
                 font=(FONT, 9, "bold")).pack(anchor="w", pady=(0, 4))
        return frame

    def combo(self, parent, col, label, variable, values, width):
        frame = self.field(parent, col, label)
        combo = ttk.Combobox(frame, textvariable=variable, values=values, width=width,
                             state="readonly", style="Demo.TCombobox")
        combo.pack()
        return combo

    def spin(self, parent, col, label, variable, maximum, step):
        frame = self.field(parent, col, label)
        spinbox = ttk.Spinbox(frame, textvariable=variable, from_=0, to=maximum,
                              increment=step, width=5, style="Demo.TSpinbox")
        spinbox.pack()
        spinbox.bind("<Return>", lambda _: self.run())
        return spinbox

    def set_default_thresholds(self, method):
        self.method.set(method)
        self.high.set(DEFAULT_HIGH[method])
        if method in DUAL_THRESHOLD_METHODS:
            self.low.set(f"{LOW_RATIO * float(DEFAULT_HIGH[method]):.3f}")
        if method == LOCAL:
            self.gain.set(DEFAULT_GAIN)

    def load_synthetic(self):
        values, truth = scene(2)
        self.noise.set("0.00")
        # Demo akışı Canny ile başlar; bölgesel örnekten dönünce de aynı yere gelinir.
        self.set_default_thresholds("Canny")
        self.view.set(MASK)
        self.set_source(gray_image(values).convert("RGB"), "Sentetik sahne", truth, values)

    def load_regional(self):
        values, truth = scene(2)
        self.noise.set(f"{REGIONAL_NOISE:.2f}")
        self.set_default_thresholds(LOCAL)
        self.view.set(COMPARE)
        self.set_source(gray_image(values).convert("RGB"), "Bölgesel gürültü", truth,
                        values, regional=True)

    def load_photo(self):
        self.load_path(PHOTO, "Eileen Collins fotoğrafı")

    def choose_image(self):
        selected = filedialog.askopenfilename(parent=self.root, title="Görsel aç",
            filetypes=[("Görseller", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"),
                       ("Tüm dosyalar", "*.*")])
        if selected:
            self.load_path(Path(selected), Path(selected).name)

    def load_path(self, path, name):
        try:
            image = open_rgb(path)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            messagebox.showerror("Görsel açılamadı", str(exc), parent=self.root)
            return
        if min(image.size) < 3:
            messagebox.showerror("Görsel açılamadı", "Görsel en az 3 × 3 piksel olmalı.",
                                 parent=self.root)
            return
        self.noise.set("0.00")
        self.set_source(image, name)

    def set_source(self, image, name, truth=None, source_values=None, *, regional=False):
        self.original_size = image.size
        image.thumbnail((MAX_DEMO_SIDE, MAX_DEMO_SIDE), Image.Resampling.LANCZOS)
        self.source = image
        self.source_values = grayscale(image) if source_values is None else source_values
        self.source_name = name
        self.truth = truth
        self.regional = regional
        self.result = None
        self.configure_views()
        self.run()

    def configure_views(self):
        method = self.method.get()
        views = [MASK, OVERLAY]
        if method != OPENCV_CANNY:
            views.append(MAGNITUDE)
        if method in THINNED_METHODS:
            views.append(THINNED)
        views.append(SMOOTHED)
        if method == LOCAL:
            views += [LOCAL_THRESHOLD, COMPARE]
        elif method == "Canny":
            views.append(OPENCV_COMPARE)
        if self.truth is not None:
            views.append(TRUTH)
        self.view_box.configure(values=views)
        if self.view.get() not in views:
            self.view.set(MASK)
        self.low_input.configure(state="normal" if method in DUAL_THRESHOLD_METHODS else "disabled")
        self.gain_input.configure(state="normal" if method == LOCAL else "disabled")

    def change_method(self, _event):
        self.set_default_thresholds(self.method.get())
        self.configure_views()
        self.run()

    def run(self):
        if self.source is None:
            return
        try:
            method = self.method.get()
            sigma = number(self.sigma.get(), "Gauss σ")
            noise = number(self.noise.get(), "Gürültü σ")
            high = number(self.high.get(), "Üst eşik")
            low = number(self.low.get(), "Alt eşik") if method in DUAL_THRESHOLD_METHODS else high
            gain = number(self.gain.get(), "Kazanç") if method == LOCAL else LOCAL_NOISE_GAIN
            if not 0 <= noise <= 0.30:
                raise ValueError("Gürültü sigma değeri 0 ile 0,30 arasında olmalı.")
            values = noisy(self.source_values, noise, 101, regional=self.regional)
            start = perf_counter()
            result = detect(values, method, sigma, low, high, gain=gain)
        except ValueError as exc:
            self.result = None
            self.input_panel.title.set("Girdi")
            self.input_panel.show(self.source)
            self.output_panel.title.set("Çıktı")
            self.output_panel.show(None)
            self.status.set("Eşik, kazanç ve sigma değerlerini kontrol edin.")
            messagebox.showerror("Parametreleri kontrol edin", str(exc), parent=self.root)
            return

        millis = 1000 * (perf_counter() - start)
        self.result = result
        self.baseline = None
        self.last_sigma = sigma
        self.last_low = low
        self.last_high = high
        self.last_gain = gain
        self.display_input = self.source if noise == 0 else gray_image(values).convert("RGB")
        self.update_view()
        width, height = self.source.size
        count = int(np.count_nonzero(result.edges))
        original = ""
        if self.source.size != self.original_size:
            original_width, original_height = self.original_size
            original = f"  ·  Özgün boyut {original_width} × {original_height}"
        self.status.set(f"{self.source_name}  ·  {width} × {height} px  ·  "
                        f"{count} kenar pikseli  ·  {millis:.1f} ms" + original)

    def view_image(self):
        result = self.result
        view = self.view.get()
        if view == OVERLAY:
            return overlay_edges(self.display_input, result.edges)
        if view == MAGNITUDE:
            return gray_image(result.magnitude * GRADIENT_VIEW_SCALE)
        if view == THINNED:
            return gray_image(result.response * GRADIENT_VIEW_SCALE)
        if view == SMOOTHED:
            return gray_image(result.smoothed)
        if view == LOCAL_THRESHOLD and result.local_noise is not None:
            threshold = local_high_threshold(self.last_high, result.local_noise, self.last_gain)
            return gray_image(threshold * GRADIENT_VIEW_SCALE)
        if view == TRUTH and self.truth is not None:
            return gray_image(self.truth)
        return gray_image(result.edges)

    def update_view(self):
        if self.result is not None:
            method = self.method.get()
            view = self.view.get()
            if view in (COMPARE, OPENCV_COMPARE):
                is_opencv = view == OPENCV_COMPARE
                if self.baseline is None:
                    if is_opencv:
                        # Çıktı 1 (saf OpenCV) ve Çıktı 2 (kendi Canny) aynı 8 bit girdide.
                        image8 = np.rint(self.result.image * 255).astype(np.uint8)
                        scale = opencv_kenar.THRESHOLD_SCALE
                        args = (image8, self.last_sigma, self.last_low * scale,
                                self.last_high * scale)
                        _, cv_edges = opencv_kenar.gauss_canny(*args)
                        _, own_edges = kendi_canny.gauss_canny(*args)
                        self.baseline = (cv_edges, own_edges)
                    else:
                        high = float(DEFAULT_HIGH["Canny"])
                        self.baseline = detect(self.result.image, "Canny", self.last_sigma,
                                               LOW_RATIO * high, high).edges
                if is_opencv:
                    cv_edges, own_edges = self.baseline
                    differing = int((cv_edges != own_edges).sum())
                    self.input_panel.title.set("OpenCV (cv2.Canny)  /  Kenar haritası")
                    self.input_panel.show(gray_image(cv_edges))
                    self.output_panel.title.set(f"Kendi Canny  /  Fark: {differing} piksel")
                    self.output_panel.show(gray_image(own_edges))
                    return
                self.input_panel.title.set("Canny (proje)  /  Kenar haritası")
                self.input_panel.show(gray_image(self.baseline))
                self.output_panel.title.set(f"{method}  /  Kenar haritası")
            else:
                self.input_panel.title.set("Girdi")
                self.input_panel.show(self.display_input)
                self.output_panel.title.set(f"{method}  /  {view}")
            self.output_panel.show(self.view_image())

    def save_view(self):
        if self.result is None:
            return
        selected = filedialog.asksaveasfilename(
            parent=self.root, title="Çıktıyı PNG olarak kaydet", defaultextension=".png",
            initialfile=f"{self.method.get().lower()}_sonuc.png",
            filetypes=[("PNG", "*.png")],
        )
        if selected:
            try:
                self.view_image().save(selected, "PNG")
            except OSError as exc:
                messagebox.showerror("PNG kaydedilemedi", str(exc), parent=self.root)
                return
            self.status.set(f"Kaydedildi · {Path(selected).name}")


if __name__ == "__main__":
    window = tk.Tk()
    EdgeDemo(window)
    window.mainloop()

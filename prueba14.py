"""

Instrucciones: ejecutar y usar la UI. 
 - Ejecutar
 - Abre carpeta DICOM, selecciona una serie.
 - En la vista de corte elige orientación y proyección; si "single", usa el slider para cambiar el corte.
 - Se puede añadir un coloreado por unidades HU
 - Hay un anonimizador de metadatos que genera una carpeta nueva
Selecciona orientación/proyección; para proyección pulsa "Reconstruir".


Requisitos: pydicom, numpy, matplotlib, pillow
"""

import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, colorchooser
from PIL import Image, ImageTk
import numpy as np
import pydicom
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# UI fonts
DEFAULT_FONT = ("Segoe UI", 10)
TITLE_FONT = ("Segoe UI", 12, "bold")

# Fields to anonymize
CAMPOS_ANONIMIZABLES = [
    'PatientName', 'PatientID', 'PatientBirthDate', 'PatientSex',
    'InstitutionName', 'ReferringPhysicianName', 'PhysiciansOfRecord',
    'StudyDate', 'SeriesDate', 'ContentDate', 'StudyTime', 'AccessionNumber',
    'StudyID', 'SeriesNumber', 'ProtocolName', 'PerformingPhysicianName',
    'OperatorsName', 'PatientAddress', 'PatientTelephoneNumbers',
    'OtherPatientIDs', 'OtherPatientNames', 'PatientComments'
]

# --- DICOM utilities ---

def cargar_dicoms_por_serie(ruta):
    series = {}
    for nombre in sorted(os.listdir(ruta)):
        if nombre.startswith('.'):
            continue
        path = os.path.join(ruta, nombre)
        if os.path.isdir(path):
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=False, force=False)
            uid = getattr(ds, 'SeriesInstanceUID', 'NO_SERIES')
            series.setdefault(uid, []).append((ds, path))
        except Exception as e:
            print(f"❌ Error al leer {nombre}: {e}")
    return series


def ordenar_por_instance(series):
    for uid in list(series.keys()):
        series[uid].sort(key=lambda tup: getattr(tup[0], 'InstanceNumber', 0))
    return series


def generar_volumen(ds_tuples):
    slices = []
    for ds, _ in ds_tuples:
        arr = ds.pixel_array.astype(np.float32)
        slope = float(ds.get('RescaleSlope', 1))
        intercept = float(ds.get('RescaleIntercept', 0))
        slices.append(arr * slope + intercept)
    return np.stack(slices)


def generar_metadatos_estructura(ds_list):
    ds = ds_list[0][0]
    metadata = {
        "Paciente": [
            f"Nombre: {ds.get('PatientName', 'No disponible')}",
            f"ID: {ds.get('PatientID', 'No disponible')}",
            f"Posición: {ds.get('PatientPosition', 'N/A')}"
        ],
        "Estudio": [
            f"UID: {ds.get('StudyInstanceUID', 'N/A')}",
            f"Fecha: {ds.get('StudyDate', 'N/A')}",
            f"Descripción: {ds.get('StudyDescription', 'N/A')}"
        ],
        "Serie": [
            f"UID: {ds.get('SeriesInstanceUID', 'N/A')}",
            f"Número: {ds.get('SeriesNumber', 'N/A')}",
            f"Modalidad: {ds.get('Modality', 'N/A')}"
        ],
    }
    texto = ""
    for seccion, lineas in metadata.items():
        texto += f"{seccion}: \n" + "\n".join(lineas)
    return texto


def gray_slice(slice_hu):
    mn, mx = np.nanmin(slice_hu), np.nanmax(slice_hu)
    if mx - mn <= 0:
        norm = np.clip((slice_hu - mn), 0, 255)
    else:
        norm = (slice_hu - mn) / (mx - mn) * 255.0
    gray = np.stack([norm, norm, norm], axis=-1).astype(np.uint8)
    return gray

# --- coloring ---

def apply_custom_coloring(slice_hu, ranges):
    out = gray_slice(slice_hu).astype(np.uint8)
    hu = slice_hu
    for r in ranges:
        mn = r['min']
        mx = r['max']
        c = np.array(r['color'], dtype=np.uint8)
        mask = (hu >= mn) & (hu <= mx)
        if mask.any():
            out[mask] = c
    return out


def apply_default_coloring(slice_hu):
    out = np.zeros((*slice_hu.shape, 3), dtype=np.uint8)
    out[slice_hu < -500] = [0, 0, 255]
    out[(slice_hu >= -500) & (slice_hu < 100)] = [0, 255, 0]
    out[slice_hu >= 100] = [255, 0, 0]
    return out

# --- anonymize ---
 
def anonimizar_dicom_ds(ds):
    try:
        ds.remove_private_tags()
    except Exception:
        pass
    for campo in CAMPOS_ANONIMIZABLES:
        try:
            if hasattr(ds, campo):
                try:
                    setattr(ds, campo, 'ANON')
                except Exception:
                    elem = ds.data_element(campo) if campo in ds else None
                    if elem is not None:
                        elem.value = 'ANON'
        except Exception:
            pass
    return ds


def anonimizar_carpeta(input_folder, output_folder, on_progress=None):
    os.makedirs(output_folder, exist_ok=True)
    archivos = [f for f in sorted(os.listdir(input_folder)) if not f.startswith('.')]
    total = len(archivos)
    contador = 0
    for nombre in archivos:
        in_path = os.path.join(input_folder, nombre)
        out_path = os.path.join(output_folder, nombre)
        try:
            ds = pydicom.dcmread(in_path)
            ds = anonimizar_dicom_ds(ds)
            ds.save_as(out_path)
        except Exception as e:
            print(f"Error anonimizando {nombre}: {e}")
        contador += 1
        if on_progress:
            on_progress(contador / max(1, total))
    return True

# --- GUI app ---
class DICOMViewerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Visor DICOM + Anonimizador')
        self.geometry('1200x760')
        try:
            self.attributes('-alpha', 0.0)
            self.after(10, lambda: self._fade_in(0.0))
        except Exception:
            pass

        # state
        self.input_folder = None
        self.output_folder = None
        self.series = {}
        self.current_uid = None
        self.ds_list = None
        self.volume = None
        self.current_display_rgb = None
        self.color_on = True
        self.custom_ranges = []
        self.adv_color_on = tk.BooleanVar(value=False)

        self._apply_dark_theme()
        self._build_ui()

    def _fade_in(self, a):
        a += 0.08
        if a >= 1.0:
            try:
                self.attributes('-alpha', 1.0)
            except Exception:
                pass
            return
        try:
            self.attributes('-alpha', a)
        except Exception:
            pass
        self.after(16, lambda: self._fade_in(a))

    def _apply_dark_theme(self):
        style = ttk.Style(self)
        try:
            style.theme_use('clam')
        except Exception:
            pass
        bg = '#161616'
        accent = '#4aa3df'
        text = '#e6edf3'
        btn = '#2b2b2b'
        style.configure('.', background=bg, foreground=text, font=DEFAULT_FONT)
        style.configure('TLabel', background=bg, foreground=text)
        style.configure('TButton', background=btn, foreground=text, padding=6)
        style.configure('Accent.TButton', background=accent, foreground='white', padding=6)
        style.map('Accent.TButton', background=[('active', '#3a98d6')])
        style.configure('TFrame', background=bg)
        style.configure('TCheckbutton', background=bg, foreground=text)
        style.configure('Horizontal.TScale', troughcolor='#2a2a2a')
        style.configure('dark.Horizontal.TProgressbar', troughcolor='#1e1e1e', background=accent)
        self['background'] = bg

    def _build_ui(self):
        left = ttk.Frame(self, width=360)
        left.pack(side='left', fill='y', padx=12, pady=12)

        title = ttk.Label(left, text='Visor DICOM', font=TITLE_FONT)
        title.pack(anchor='w', pady=(0,8))

        btn_open = ttk.Button(left, text='Abrir carpeta DICOM', command=self.select_input_folder, style='Accent.TButton')
        btn_open.pack(fill='x', pady=6)

        self.lbl_input = ttk.Label(left, text='Carpeta: (ninguna)')
        self.lbl_input.pack(fill='x')

        ttk.Label(left, text='Series detectadas:').pack(anchor='w', pady=(8,0))
        self.series_listbox = tk.Listbox(left, height=10, bg='#141414', fg='#e6edf3', bd=0, highlightthickness=0, selectbackground='#3a8fbf')
        self.series_listbox.pack(fill='both', expand=False, pady=(4,4))
        self.series_listbox.bind('<<ListboxSelect>>', self.on_series_select)

        self.color_var = tk.BooleanVar(value=True)
        self.color_toggle = ttk.Checkbutton(left, text='Coloreado (rápido)', variable=self.color_var, command=self.on_color_toggle)
        self.color_toggle.pack(anchor='w', pady=4)

        adv = ttk.LabelFrame(left, text='Coloreado avanzado')
        adv.pack(fill='x', pady=(8,6))

        row = ttk.Frame(adv)
        row.pack(fill='x', pady=4, padx=4)
        lbl_hu_min = ttk.Label(row, text='HU min')
        lbl_hu_min.grid(row=0, column=0, sticky='w')
        lbl_hu_min.configure(foreground='#ffffff')
        self.hu_min_entry = tk.Entry(row, width=8, bg='#ffffff', fg='#000000', insertbackground='#000000')
        self.hu_min_entry.grid(row=0, column=1, padx=6)
        lbl_hu_max = ttk.Label(row, text='HU max')
        lbl_hu_max.grid(row=0, column=2, sticky='w')
        lbl_hu_max.configure(foreground='#ffffff')
        self.hu_max_entry = tk.Entry(row, width=8, bg='#ffffff', fg='#000000', insertbackground='#000000')
        self.hu_max_entry.grid(row=0, column=3, padx=6)
        self.color_preview = tk.Label(row, text='   ', bg='#ffffff', bd=1, relief='sunken')
        self.color_preview.grid(row=0, column=4, padx=6)
        btn_pick = ttk.Button(row, text='Color...', command=self.pick_color)
        btn_pick.grid(row=0, column=5, padx=4)

        row2 = ttk.Frame(adv)
        row2.pack(fill='x', pady=4, padx=4)
        btn_add = ttk.Button(row2, text='Añadir rango', command=self.add_range_from_ui)
        btn_add.pack(side='left')
        btn_remove = ttk.Button(row2, text='Eliminar rango', command=self.remove_selected_range)
        btn_remove.pack(side='left', padx=6)

        self.ranges_listbox = tk.Listbox(adv, height=5, bg='#111111', fg='#e6edf3', bd=0, highlightthickness=0, selectbackground='#3a8fbf')
        self.ranges_listbox.pack(fill='both', pady=(6,4), padx=4)

        self.use_adv_check = ttk.Checkbutton(adv, text='Usar coloreado avanzado', variable=self.adv_color_on, command=self.on_adv_toggle)
        self.use_adv_check.pack(anchor='w', pady=4, padx=4)

        btn_out = ttk.Button(left, text='Seleccionar carpeta salida', command=self.select_output_folder)
        btn_out.pack(fill='x', pady=8)
        self.lbl_output = ttk.Label(left, text='Salida: (ninguna)')
        self.lbl_output.pack(fill='x')

        btn_anon = ttk.Button(left, text='Anonimizar carpeta', command=self.on_anonimizar_click)
        btn_anon.pack(fill='x', pady=6)

        self.progress = ttk.Progressbar(left, style='dark.Horizontal.TProgressbar', orient='horizontal', mode='determinate')
        self.progress.pack(fill='x', pady=6)

        # Right panel
        right = ttk.Frame(self)
        right.pack(side='right', fill='both', expand=True, padx=12, pady=12)

        # Main figure
        matplotlib.rcParams.update({
            'figure.facecolor': '#151515',
            'axes.facecolor': '#151515',
            'savefig.facecolor': '#151515'
        })
        self.fig, self.ax = plt.subplots(figsize=(6,6))
        self.fig.subplots_adjust(left=0.03, right=0.97, top=0.95, bottom=0.03)
        self.ax.axis('off')
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)

        # Slider area with orientation + projection controls
        slider_container = ttk.Frame(right)
        slider_container.pack(fill='x', pady=(8,4))

        top_row = ttk.Frame(slider_container)
        top_row.pack(fill='x')
        lbl_orient = ttk.Label(top_row, text='Orientación')
        lbl_orient.pack(side='left')
        lbl_orient.configure(foreground='#ffffff')
        self.orientation = tk.StringVar(value='transversal')
        orient_menu = ttk.Combobox(top_row, textvariable=self.orientation, values=['transversal','coronal','sagital'], width=12)
        orient_menu.pack(side='left', padx=6)
        orient_menu.bind('<<ComboboxSelected>>', lambda e: self.on_orientation_change())

        lbl_proj = ttk.Label(top_row, text='Proyección')
        lbl_proj.pack(side='left', padx=(10,0))
        lbl_proj.configure(foreground='#ffffff')
        self.projection = tk.StringVar(value='single')
        proj_menu = ttk.Combobox(top_row, textvariable=self.projection, values=['single','mean','max'], width=8)
        proj_menu.pack(side='left', padx=6)
        proj_menu.bind('<<ComboboxSelected>>', lambda e: self.on_projection_change())

        # Reconstruir button
        btn_recon = ttk.Button(top_row, text='Reconstruir', command=self.reconstruct_and_show)
        btn_recon.pack(side='left', padx=8)

        # Slider for single slice
        slider_frame = ttk.Frame(slider_container)
        slider_frame.pack(fill='x', pady=(6,0))
        lbl_slice = ttk.Label(slider_frame, text='Corte:')
        lbl_slice.pack(side='left')
        lbl_slice.configure(foreground='#ffffff')
        self.slice_slider = ttk.Scale(slider_frame, from_=0, to=0, command=self.on_slider_move, style='Horizontal.TScale')
        self.slice_slider.pack(fill='x', expand=True, side='left', padx=6)

        # Metadata
        self.meta_text = tk.Text(right, height=6, bg='#0f0f0f', fg='#e6edf3', bd=0)
        self.meta_text.pack(fill='x', pady=(8,0))

    # --- color UI ---
    def pick_color(self):
        c = colorchooser.askcolor(title='Seleccionar color')
        if c and c[1]:
            rgb = tuple(int(round(x)) for x in c[0])
            self.selected_color = rgb
            self.color_preview.config(bg=c[1])

    def add_range_from_ui(self):
        try:
            mn = int(self.hu_min_entry.get())
            mx = int(self.hu_max_entry.get())
        except Exception:
            messagebox.showwarning('Atención', 'Introduce valores numéricos para HU min y HU max')
            return
        color = getattr(self, 'selected_color', (255, 0, 0))
        entry = {'min': mn, 'max': mx, 'color': color}
        self.custom_ranges.append(entry)
        self._refresh_ranges_listbox()
        if self.volume is not None:
            self.update_canvas(int(self.slice_slider.get()), animate=True)

    def remove_selected_range(self):
        sel = self.ranges_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        try:
            del self.custom_ranges[idx]
        except Exception:
            pass
        self._refresh_ranges_listbox()
        if self.volume is not None:
            self.update_canvas(int(self.slice_slider.get()), animate=True)

    def _refresh_ranges_listbox(self):
        self.ranges_listbox.delete(0, tk.END)
        for r in self.custom_ranges:
            self.ranges_listbox.insert(tk.END, f"{r['min']} .. {r['max']} HU -> {r['color']}")

    def on_adv_toggle(self):
        if self.volume is not None:
            self.update_canvas(int(self.slice_slider.get()), animate=True)

    # --- orientation/projection handlers ---
    def on_orientation_change(self):
        # update slider range depending on orientation and current volume
        if self.volume is None:
            return
        orient = self.orientation.get()
        if self.projection.get() != 'single':
            # disabled
            self.slice_slider.state(['disabled'])
        else:
            self.slice_slider.state(['!disabled'])
            z, h, w = self.volume.shape
            if orient == 'transversal':
                self.slice_slider.config(from_=0, to=max(0, z-1))
                self.slice_slider.set(min(int(self.slice_slider.get()), z-1))
            elif orient == 'coronal':
                self.slice_slider.config(from_=0, to=max(0, h-1))
                self.slice_slider.set(min(int(self.slice_slider.get()), h-1))
            else:  # sagital
                self.slice_slider.config(from_=0, to=max(0, w-1))
                self.slice_slider.set(min(int(self.slice_slider.get()), w-1))
        self.update_canvas(int(float(self.slice_slider.get())), animate=True)

    def on_projection_change(self):
        if self.projection.get() != 'single':
            self.slice_slider.state(['disabled'])
        else:
            self.slice_slider.state(['!disabled'])
        # redraw
        self.update_canvas(int(float(self.slice_slider.get())), animate=True)

    # --- file actions ---
    def select_input_folder(self):
        carpeta = filedialog.askdirectory(title='Seleccionar carpeta con archivos DICOM')
        if carpeta:
            self.input_folder = carpeta
            self.lbl_input.config(text=f'Carpeta: {carpeta}')
            self.load_folder(carpeta)

    def select_output_folder(self):
        carpeta = filedialog.askdirectory(title='Seleccionar carpeta de salida')
        if carpeta:
            self.output_folder = carpeta
            self.lbl_output.config(text=f'Salida: {carpeta}')

    def load_folder(self, carpeta):
        self.series = cargar_dicoms_por_serie(carpeta)
        self.series = ordenar_por_instance(self.series)
        self.series_listbox.delete(0, tk.END)
        for uid, items in self.series.items():
            descripcion = f"UID: {uid} | Cortes: {len(items)}"
            self.series_listbox.insert(tk.END, descripcion)
        if len(self.series) == 0:
            messagebox.showinfo('Info', 'No se encontraron archivos DICOM válidos en la carpeta.')

    def on_series_select(self, event=None):
        sel = self.series_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        uid = list(self.series.keys())[idx]
        self.current_uid = uid
        self.ds_list = self.series[uid]
        try:
            self.volume = generar_volumen(self.ds_list)
        except Exception as e:
            messagebox.showerror('Error', f'No se pudo generar volumen: {e}')
            return
        z, h, w = self.volume.shape
        # default slider range for transversal
        self.slice_slider.config(from_=0, to=max(0, z-1))
        self.slice_slider.set(z//2)
        self.current_display_rgb = None
        self.update_canvas(int(self.slice_slider.get()), animate=False)
        meta = generar_metadatos_estructura(self.ds_list)
        self.meta_text.delete('1.0', tk.END)
        self.meta_text.insert(tk.END, meta)
        # update mini projection
        self.on_projection_change()

    def on_slider_move(self, val):
        try:
            idx = int(float(val))
            self.update_canvas(idx)
        except Exception:
            pass

    def on_color_toggle(self):
        self.color_on = bool(self.color_var.get())
        if self.volume is not None:
            self.update_canvas(int(float(self.slice_slider.get())), animate=True)

    def update_canvas(self, index, animate=True):
        if self.volume is None:
            return
        # clamp
        z, h, w = self.volume.shape
        orient = self.orientation.get()
        proj = self.projection.get()

        # determine image to show (img2d in HU units)
        if proj == 'single':
            # index refers to the selected axis
            if orient == 'transversal':
                idx = max(0, min(index, z-1))
                img2d = self.volume[idx]
            elif orient == 'coronal':
                idx = max(0, min(index, h-1))
                img2d = self.volume[:, idx, :]
            else:  # sagital
                idx = max(0, min(index, w-1))
                img2d = self.volume[:, :, idx]
        else:
            if orient == 'transversal':
                img2d = np.mean(self.volume, axis=0) if proj == 'mean' else np.max(self.volume, axis=0)
            elif orient == 'coronal':
                proj_img = np.mean(self.volume, axis=1) if proj == 'mean' else np.max(self.volume, axis=1)
                img2d = proj_img
            else:
                proj_img = np.mean(self.volume, axis=2) if proj == 'mean' else np.max(self.volume, axis=2)
                img2d = proj_img

        # Apply coloring
        if self.adv_color_on.get() and len(self.custom_ranges) > 0:
            rgb = apply_custom_coloring(img2d, self.custom_ranges)
        else:
            if self.color_on:
                rgb = apply_default_coloring(img2d)
            else:
                rgb = gray_slice(img2d)

        rgb = np.asarray(rgb, dtype=np.uint8)

        # animate main view
        if self.current_display_rgb is None or not animate:
            self.current_display_rgb = rgb.astype(np.float32)
            self._draw_numpy_rgb(rgb)
        else:
            steps = 6
            start = self.current_display_rgb.astype(np.float32)
            end = rgb.astype(np.float32)
            def step_anim(i):
                alpha = (i + 1) / steps
                blended = (1 - alpha) * start + alpha * end
                blended_uint8 = np.clip(blended, 0, 255).astype(np.uint8)
                self._draw_numpy_rgb(blended_uint8)
                if i + 1 < steps:
                    self.after(18, lambda: step_anim(i + 1))
                else:
                    self.current_display_rgb = end.astype(np.float32)
            step_anim(0)

    def _draw_numpy_rgb(self, arr_rgb):
        self.ax.clear()
        self.ax.imshow(arr_rgb)
        total_slices = self.volume.shape[0] if self.volume is not None else 0
        self.ax.set_title(f'Corte {int(self.slice_slider.get())+1}/{total_slices}', color='#e6edf3')
        self.ax.axis('off')
        self.canvas.draw_idle()

    def reconstruct_and_show(self):
        """Compute projection according to orientation/projection and show in main viewer."""
        if self.volume is None:
            return
        orient = self.orientation.get()
        proj = self.projection.get()
        # compute projection image
        if orient == 'transversal':
            img2d = np.mean(self.volume, axis=0) if proj == 'mean' else np.max(self.volume, axis=0) if proj == 'max' else None
        elif orient == 'coronal':
            img2d = np.mean(self.volume, axis=1) if proj == 'mean' else np.max(self.volume, axis=1) if proj == 'max' else None
        else:
            img2d = np.mean(self.volume, axis=2) if proj == 'mean' else np.max(self.volume, axis=2) if proj == 'max' else None

        if img2d is None:
            messagebox.showinfo('Info', 'Selecciona una proyección (mean o max) para reconstruir, o usa single para ver cortes individuales.')
            return

        # Apply coloring
        if self.adv_color_on.get() and len(self.custom_ranges) > 0:
            rgb = apply_custom_coloring(img2d, self.custom_ranges)
        else:
            if self.color_on:
                rgb = apply_default_coloring(img2d)
            else:
                rgb = gray_slice(img2d)

        rgb = np.asarray(rgb, dtype=np.uint8)
        self.current_display_rgb = rgb.astype(np.float32)
        # draw with a clear title
        self.ax.clear()
        self.ax.imshow(rgb)
        self.ax.set_title(f'Reconstrucción ({orient}, {proj})', color='#e6edf3')
        self.ax.axis('off')
        self.canvas.draw_idle()

    def on_anonimizar_click(self):
        if not self.input_folder:
            messagebox.showwarning('Atención', 'Primero seleccione la carpeta de entrada.')
            return
        if not self.output_folder:
            suggested = os.path.join(self.input_folder, 'dicoms_anonimizados')
            try:
                os.makedirs(suggested, exist_ok=True)
            except Exception:
                suggested = None
            if messagebox.askyesno('Carpeta salida', f'No hay carpeta de salida seleccionada. ¿Crear y usar: {suggested}?'):
                self.output_folder = suggested
                self.lbl_output.config(text=f'Salida: {self.output_folder}')
            else:
                return

        def run_anon():
            def progress(p):
                try:
                    self.progress['value'] = p * 100
                except Exception:
                    pass
            try:
                self.progress.config(mode='indeterminate')
                self.progress.start(10)
                anonimizar_carpeta(self.input_folder, self.output_folder, on_progress=progress)
                self.progress.stop()
                self.progress.config(mode='determinate')
                self.progress['value'] = 100
                messagebox.showinfo('Listo', f'Anonimización completada. Archivos en: {self.output_folder}')
            except Exception as e:
                messagebox.showerror('Error', f'Falló la anonimización: {e}')
            finally:
                self.progress['value'] = 0

        t = threading.Thread(target=run_anon, daemon=True)
        t.start()


if __name__ == '__main__':
    app = DICOMViewerApp()
    app.mainloop()

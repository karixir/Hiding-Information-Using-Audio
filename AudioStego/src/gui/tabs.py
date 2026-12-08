import customtkinter as ctk
from tkinter import filedialog, messagebox
from pathlib import Path
from gui.plotter import AudioPlotter

class TabsView(ctk.CTkTabview):
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)

        # Tworzymy 6 zakładek
        self.add("1. LSB")
        self.add("2. ChMap (Obraz)")
        self.add("3. DWT")
        self.add("4. Phase")
        self.add("5. StegIbiza")
        self.add("6. SpectroArt")

        self._build_tab_lsb()
        self._build_tab_stegibiza()
        self._build_tab_chmap()
        self._build_tab_spectroart()
        # analogicznie budujemy pozostałe zakładki

    # ==========================================
    # Zakładka 1: LSB (Tekst w Audio)
    # ==========================================
    def _build_tab_lsb(self):
        tab = self.tab("1. LSB")
        
        # Sekcja wyboru pliku
        lbl_file = ctk.CTkLabel(tab, text="Wybierz plik Cover Audio (.wav):", font=("Arial", 12, "bold"))
        lbl_file.pack(anchor="w", padx=20, pady=(10, 0))

        path_var = ctk.StringVar()
        entry_path = ctk.CTkEntry(tab, textvariable=path_var, width=450)
        entry_path.pack(anchor="w", padx=20, pady=5)

        def browse():
            file = filedialog.askopenfilename(filetypes=[("Audio WAV", "*.wav")])
            if file:
                path_var.set(file)
                AudioPlotter.plot_audio(frame_plot, file)

        btn_browse = ctk.CTkButton(tab, text="Przeglądaj...", command=browse, width=120)
        btn_browse.pack(anchor="w", padx=20, pady=5)

        # Wiadomość tekstowa
        lbl_msg = ctk.CTkLabel(tab, text="Tajna wiadomość do ukrycia:", font=("Arial", 12, "bold"))
        lbl_msg.pack(anchor="w", padx=20, pady=(10, 0))

        msg_entry = ctk.CTkEntry(tab, placeholder_text="Wpisz tekst tutaj...", width=450)
        msg_entry.pack(anchor="w", padx=20, pady=5)

        # Przyciski akcji
        btn_frame = ctk.CTkFrame(tab, fg_color="transparent")
        btn_frame.pack(anchor="w", padx=20, pady=15)

        def run_embed():
            if not path_var.get() or not msg_entry.get():
                messagebox.showwarning("Brak danych", "Wybierz plik WAV i podaj wiadomość!")
                return
            try:
                from algorithms.alg1_lsb import LSBAudioStego
                out_path = Path("results") / "stego_lsb.wav"
                out_path.parent.mkdir(exist_ok=True)
                LSBAudioStego.embed(path_var.get(), msg_entry.get(), str(out_path))
                messagebox.showinfo("Sukces", f"Zapisano plik stego w: {out_path}")
                AudioPlotter.plot_audio(frame_plot, str(out_path))
            except Exception as e:
                messagebox.showerror("Błąd", str(e))

        def run_extract():
            if not path_var.get():
                messagebox.showwarning("Brak danych", "Wybierz plik stego-audio!")
                return
            try:
                from algorithms.alg1_lsb import LSBAudioStego
                msg = LSBAudioStego.extract(path_var.get())
                messagebox.showinfo("Odzyskana wiadomość", f"Odczytano: {msg}")
            except Exception as e:
                messagebox.showerror("Błąd", str(e))

        ctk.CTkButton(btn_frame, text="Ukryj wiadomość (Embed)", command=run_embed, fg_color="#2ecc71", hover_color="#27ae60").pack(side="left", padx=(0, 10))
        ctk.CTkButton(btn_frame, text="Odzyskaj wiadomość (Extract)", command=run_extract).pack(side="left")

        # Ramka na wykres
        frame_plot = ctk.CTkFrame(tab)
        frame_plot.pack(fill="both", expand=True, padx=20, pady=10)

    # ==========================================
    # Zakładka 5: StegIbiza (Parametry BPM)
    # ==========================================
    def _build_tab_stegibiza(self):
        tab = self.tab("5. StegIbiza")
        
        lbl_file = ctk.CTkLabel(tab, text="Wybierz plik klubowy (.wav):", font=("Arial", 12, "bold"))
        lbl_file.pack(anchor="w", padx=20, pady=(10, 0))

        path_var = ctk.StringVar()
        ctk.CTkEntry(tab, textvariable=path_var, width=450).pack(anchor="w", padx=20, pady=5)

        def browse():
            file = filedialog.askopenfilename(filetypes=[("Audio WAV", "*.wav")])
            if file:
                path_var.set(file)

        ctk.CTkButton(tab, text="Przeglądaj...", command=browse).pack(anchor="w", padx=20, pady=5)

        # Parametry BPM
        param_frame = ctk.CTkFrame(tab, fg_color="transparent")
        param_frame.pack(anchor="w", padx=20, pady=10)

        ctk.CTkLabel(param_frame, text="BPM utworu:").grid(row=0, column=0, padx=5, pady=5)
        bpm_entry = ctk.CTkEntry(param_frame, width=80)
        bpm_entry.insert(0, "120.0")
        bpm_entry.grid(row=0, column=1, padx=5, pady=5)

        ctk.CTkLabel(param_frame, text="Delta BPM:").grid(row=0, column=2, padx=5, pady=5)
        delta_entry = ctk.CTkEntry(param_frame, width=80)
        delta_entry.insert(0, "2.0")
        delta_entry.grid(row=0, column=3, padx=5, pady=5)

        # Wiadomość
        lbl_msg = ctk.CTkLabel(tab, text="Tajna wiadomość:", font=("Arial", 12, "bold"))
        lbl_msg.pack(anchor="w", padx=20, pady=(5, 0))
        msg_entry = ctk.CTkEntry(tab, width=450)
        msg_entry.pack(anchor="w", padx=20, pady=5)

        # Liczba symboli (do ekstrakcji)
        ctk.CTkLabel(tab, text="Liczba symboli (wymagana przy Extract):").pack(anchor="w", padx=20, pady=(5, 0))
        symbols_entry = ctk.CTkEntry(tab, width=120)
        symbols_entry.pack(anchor="w", padx=20, pady=5)

        btn_frame = ctk.CTkFrame(tab, fg_color="transparent")
        btn_frame.pack(anchor="w", padx=20, pady=15)

        def run_embed():
            try:
                from algorithms.alg5_stegibiza import StegIbiza
                out_path = Path("results") / "stego_ibiza.wav"
                out_path.parent.mkdir(exist_ok=True)
                res = StegIbiza.embed(
                    path_var.get(),
                    msg_entry.get(),
                    str(out_path),
                    bpm=float(bpm_entry.get()),
                    delta_bpm=float(delta_entry.get())
                )
                symbols_entry.delete(0, 'end')
                symbols_entry.insert(0, str(res['symbols']))
                messagebox.showinfo("Sukces", f"Ukryto! Liczba symboli: {res['symbols']}\nZapisano w: {out_path}")
            except Exception as e:
                messagebox.showerror("Błąd", str(e))

        def run_extract():
            try:
                from algorithms.alg5_stegibiza import StegIbiza
                msg = StegIbiza.extract(
                    path_var.get(),
                    int(symbols_entry.get()),
                    bpm=float(bpm_entry.get()),
                    delta_bpm=float(delta_entry.get())
                )
                messagebox.showinfo("Odzyskano", f"Wiadomość: {msg}")
            except Exception as e:
                messagebox.showerror("Błąd", str(e))

        ctk.CTkButton(btn_frame, text="Ukryj (Embed)", command=run_embed, fg_color="#2ecc71").pack(side="left", padx=(0, 10))
        ctk.CTkButton(btn_frame, text="Odzyskaj (Extract)", command=run_extract).pack(side="left")

    # ==========================================
    # Zakładka 2: ChMap (Szyfrowanie obrazu w dźwięku)
    # ==========================================
    def _build_tab_chmap(self):
        tab = self.tab("2. ChMap (Obraz)")
        ctk.CTkLabel(tab, text="Szyfrowanie obrazu za pomocą Map Chaotycznych (Arnold / Baker)", font=("Arial", 14, "bold")).pack(pady=10)
        
        # Wybór Cover WAV
        path_wav = ctk.StringVar()
        ctk.CTkEntry(tab, textvariable=path_wav, width=400, placeholder_text="Plik Cover (.wav)").pack(pady=5)
        ctk.CTkButton(tab, text="Wybierz WAV", command=lambda: path_wav.set(filedialog.askopenfilename(filetypes=[("WAV", "*.wav")]))).pack(pady=2)

        # Wybór Secret PNG/JPG
        path_img = ctk.StringVar()
        ctk.CTkEntry(tab, textvariable=path_img, width=400, placeholder_text="Tajemny obraz (.png/.jpg)").pack(pady=10)
        ctk.CTkButton(tab, text="Wybierz Obraz", command=lambda: path_img.set(filedialog.askopenfilename(filetypes=[("Obrazy", "*.png;*.jpg")]))).pack(pady=2)

    # ==========================================
    # Zakładka 6: SpectroArt
    # ==========================================
    def _build_tab_spectroart(self):
        tab = self.tab("6. SpectroArt")
        ctk.CTkLabel(tab, text="Akustyczne graffiti w Spektrogramie", font=("Arial", 14, "bold")).pack(pady=10)
        # Podobna struktura z polem tekstowym i podglądem AudioPlotter!
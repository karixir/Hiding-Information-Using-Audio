import customtkinter as ctk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
from scipy.io import wavfile

class AudioPlotter:
    @staticmethod
    def plot_audio(parent_frame: ctk.CTkFrame, audio_path: str):
        """Czyści poprzedni wykres i rysuje falę oraz spektrogram wewnątrz ramki."""
        # Usuwamy stary wykres, jeśli istnieje
        for widget in parent_frame.winfo_children():
            widget.destroy()

        try:
            fs, data = wavfile.read(audio_path)
            if data.ndim > 1:
                data = data[:, 0]  # bierzemy 1 kanał dla stereo
        except Exception as e:
            err_label = ctk.CTkLabel(parent_frame, text=f"Błąd wczytywania audio: {e}", text_color="red")
            err_label.pack(pady=20)
            return

        # Tworzymy figurę matplotlib z dwoma wykresami
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 3.2), dpi=100)
        fig.patch.set_facecolor('#242424')  # Kolor tła dopasowany do Dark Mode

        # 1. Wykres fali czasowej (Waveform)
        time_axis = np.linspace(0, len(data) / fs, num=len(data))
        ax1.plot(time_axis, data, color='#1f6aa5', linewidth=0.6)
        ax1.set_facecolor('#1a1a1a')
        ax1.tick_params(colors='white', labelsize=8)
        ax1.set_ylabel("Amplituda", color='white', fontsize=8)
        ax1.set_title("Kształt fali czasowej", color='white', fontsize=9)

        # 2. Spektrogram
        ax2.specgram(data, Fs=fs, NFFT=1024, noverlap=512, cmap='inferno')
        ax2.set_facecolor('#1a1a1a')
        ax2.tick_params(colors='white', labelsize=8)
        ax2.set_ylabel("Częstotliwość [Hz]", color='white', fontsize=8)
        ax2.set_xlabel("Czas [s]", color='white', fontsize=8)
        ax2.set_title("Spektrogram", color='white', fontsize=9)

        fig.tight_layout()

        # Osadzenie w oknie Tkinter
        canvas = FigureCanvasTkAgg(fig, master=parent_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=5, pady=5)
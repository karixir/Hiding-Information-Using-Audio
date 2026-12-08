import customtkinter as ctk
from gui.tabs import TabsView

class AudioStegoApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Konfiguracja okna
        self.title("AudioStego Lab — System Steganografii Dźwiękowej")
        self.geometry("950, 750")
        self.minsize(800, 600)

        # Ustawienie motywu graficznego
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # Nagłówek
        self.header_label = ctk.CTkLabel(
            self, 
            text="🎵 AudioStego Laboratory Suite", 
            font=ctk.CTkFont(size=20, weight="bold")
        )
        self.header_label.pack(pady=(15, 5))

        self.sub_label = ctk.CTkLabel(
            self, 
            text="Wybierz algorytm z poniższych zakładek, aby ukryć lub odczytać dane.", 
            font=ctk.CTkFont(size=12),
            text_color="gray"
        )
        self.sub_label.pack(pady=(0, 10))

        # Osadzenie zakładek
        self.tabs = TabsView(self)
        self.tabs.pack(fill="both", expand=True, padx=20, pady=(0, 15))

if __name__ == "__main__":
    app = AudioStegoApp()
    app.mainloop()
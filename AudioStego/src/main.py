import sys
from pathlib import Path

# Dodajemy folder 'src' do sys.path, aby importy działały bezproblemowo
src_dir = Path(__file__).resolve().parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from gui.app import AudioStegoApp

def main():
    print("[*] Uruchamianie aplikacji AudioStego...")
    app = AudioStegoApp()
    app.mainloop()

if __name__ == "__main__":
    main()
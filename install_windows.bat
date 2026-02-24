@echo off
echo ============================================
echo   BCI System — Dependency Installer
echo ============================================
echo.

echo [1/6] Upgrading pip...
python -m pip install --upgrade pip

echo.
echo [2/6] Installing core ML packages...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install numpy scikit-learn scipy

echo.
echo [3/6] Installing MNE (EEG processing)...
pip install mne

echo.
echo [4/6] Installing Computer Vision packages...
pip install opencv-python mediapipe

echo.
echo [5/6] Installing voice + automation packages...
pip install pyttsx3 paho-mqtt tqdm pandas matplotlib seaborn python-dotenv

echo.
echo [6/6] Installing optional alert packages...
pip install twilio
pip install gTTS playsound

echo.
echo ============================================
echo   All done! Now run:
echo   python main.py --mode train
echo ============================================
pause

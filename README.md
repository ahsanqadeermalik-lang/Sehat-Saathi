
## Android app
The same offline engine is wrapped as an Android app with Capacitor. On every push GitHub Actions builds the APK:
**Actions tab -> "Build Android APK" -> latest run -> Artifacts -> SehatSaathi-apk** (download, unzip, install `app-debug.apk` on the phone; allow "install unknown apps").
Voice input uses the Android speech-recognition plugin (needs internet for Urdu); typing and the symptom sections work fully offline.

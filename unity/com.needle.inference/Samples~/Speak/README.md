# Speak

Turn English text into speech locally with Chotu-TTS.

1. Run `tools/fetch.sh` once in a needle-cs checkout to download the model, eight voices and pronunciation dictionaries.
2. In Unity Package Manager, select **Needle Inference → Samples → Speak → Import**.
3. Choose **Tools → Needle → Open Speak Scene**. If prompted, select the checkout’s `ref` folder. The menu copies missing files into `Assets/StreamingAssets/chotu` and `Assets/StreamingAssets/misaki`. It preserves existing files and opens your saved scene on later visits.
4. Press **Play**. The speaker announces it is ready. Type a line, select a voice, then press **Speak**. **Stop** cancels the current line and clears the queue. Empty **Say On Start** in the Inspector for a silent start.

To add speech to another scene, add **Needle Speaker** and **Audio Source** to a GameObject. Assign the source to **Output** and leave **Loop** off. Connect a text event such as **On Reply** to **Say**. Each line keeps the voice selected when queued. The source controls volume, pitch and 3D sound. Connect **On Failed** to display errors.

Synthesis runs on a worker thread. This sample requires ordinary files on disk and cannot read assets inside an Android APK.

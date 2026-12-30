# Speak

Turn English text into speech locally with Chotu-TTS (default), or an explicitly selected, externally installed Mesm-TTS v5.9 HQ voice.

1. Run `tools/fetch.sh` once in a needle-cs checkout to download the model, eight voices and pronunciation dictionaries.
2. In Unity Package Manager, select **Needle Inference → Samples → Speak → Import**.
3. Choose **Tools → Needle → Open Speak Scene**. If prompted, select the checkout’s `ref` folder. The menu copies missing files into `Assets/StreamingAssets/chotu` and `Assets/StreamingAssets/misaki`. It preserves existing files and opens your saved scene on later visits.
4. Press **Play**. The speaker announces it is ready. Type a line, select a voice, then press **Speak**. **Stop** cancels the current line and clears the queue. Empty **Say On Start** in the Inspector for a silent start.

To add speech to another scene, add **Needle Speaker** and **Audio Source** to a GameObject. Assign the source to **Output** and leave **Loop** off. Connect a text event such as **On Reply** to **Say**. Each line keeps the voice selected when queued. The source controls volume, pitch and 3D sound. Connect **On Failed** to display errors.

Synthesis runs on a worker thread. This sample requires ordinary files on disk and cannot read assets inside an Android APK.

## Optional Mesm Heart HQ

1. Obtain the official Apache-2.0 Mesm-TTS v5.9 bundle at [revision ddaed5ab13f595e2913afa1915325c9ee3c14ed0](https://huggingface.co/mesmertech/mesm-tts/tree/ddaed5ab13f595e2913afa1915325c9ee3c14ed0) separately, and keep its LICENSE and NOTICE. Keep the bundle outside Unity Assets and Packages (preferably outside the project entirely); no model or lexicon is included or downloaded by this package/sample.
2. Import the **Speak** sample, then choose **Tools → Needle → Open Mesm Speak Scene**. This does not require Chotu files or copy weights into StreamingAssets. Alternatively, add a Needle Speaker to your own scene and select **Mesm V59 Hq** in its Engine field.
3. In the Inspector, set **Mesm Installation Folder** to the ordinary absolute local `web/v5` directory containing `models/v59_hq.pdn5` and `frontend/us_neon.plx3`. The Unity loader rejects installations inside Assets or Packages and symbolic links/reparse points in the directory path, model/frontend folders, or either required file; it verifies both exact file lengths and SHA-256 identities before parsing. Missing, changed or unsupported installations report **On Failed**; no fallback or automatic download occurs.
4. Press **Play**. Mesm uses the one pinned US-English Heart HQ voice; Chotu voice choices and folders are not used in this mode. Changes to Engine or installation path take effect on the next activation. The same Say, Stop, AudioSource and On Failed interface remains available.

This clip-based sample prepares the complete line on a worker before AudioSource playback. It does not claim streaming first-audio latency or performance gains over Chotu or Sano. On Android, the provider requires already-installed ordinary local files accessible to the app, not `jar:`/APK StreamingAssets; device playback and performance require separate qualification. Do not commit local model assets or machine-specific installation paths.

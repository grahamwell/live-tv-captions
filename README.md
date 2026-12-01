# Live TV Captions

Live English subtitles for foreign-language TV, translated on your own PC with [Whisper](https://github.com/openai/whisper), and controlled from your phone.

It was built for a satellite receiver (an Enigma2 box such as an Octagon SF8008 running OpenATV or OpenPLI) with a motorised dish, but it also works with internet streams (YouTube live channels and direct `.m3u8` streams). Russian, Ukrainian, French, German, Arabic, Persian, Hebrew, Chinese and others have all been watched with it; English channels can be captioned too.

## What it does

- **Captions on the TV.** The picture plays full screen in [mpv](https://mpv.io/) on the PC connected to the TV, with English captions drawn over it.
- **Picture and captions in step.** The picture is held a few seconds behind live (adjustable per channel), so each line appears as it is spoken rather than after it.
- **Phone remote.** A web page served by the PC: channel buttons, volume, captions on/off, and live adjustment of the caption style (size, position, colours, opacity, timing), saved per channel. A running transcript can be read on the phone.
- **Speaker changes** (optional). A new voice gets a different caption colour (or a dash), as broadcast subtitles do, using SpeechBrain's speaker model.
- **Satellite colours.** Each satellite channel's button shows which satellite it's on, to help avoid swinging a motorised dish back and forth.
- **One connection per channel.** The receiver is asked for each stream once; the PC shares it between the picture and the translation.

Everything runs locally: no cloud service, no account, no subscription.

## What you need

- **A PC with an NVIDIA graphics card** with roughly 5 GB of free graphics memory or more. Whisper's `large-v3` model does the translating. It has been used on an RTX 4090 (Windows) and an RTX 2080 Ti (Linux Mint, about 19 times faster than real time).
- **Windows or Linux.** Both are tested.
- **Something to watch:**
  - an Enigma2 satellite or cable receiver with OpenWebif (its streams look like `http://<receiver address>:8001/<service reference>`), and/or
  - internet streams: YouTube live links, or direct `.m3u8` / `.ts` stream links.
- **A phone** on the same network, with a web browser.

## Installing on Windows

1. **Python 3.10 or later** from [python.org](https://www.python.org/downloads/). Tick "Add python.exe to PATH" in the installer.
2. **ffmpeg and mpv.** Download Windows builds of [ffmpeg](https://ffmpeg.org/download.html) and [mpv](https://mpv.io/installation/), unzip each into its own folder, and add both folders to your PATH (Start → "Edit the system environment variables" → Environment Variables → Path → New). Close and reopen any terminal windows afterwards. mpv 0.39 or later draws a box behind the captions; older versions show outlined text instead.
3. **The NVIDIA libraries Whisper needs:** cuBLAS for CUDA 12 and cuDNN 9. The easiest source is the archive linked from [faster-whisper's README](https://github.com/SYSTRAN/faster-whisper#gpu) (Purfview's *whisper-standalone-win*): unzip the DLLs into a folder on your PATH. The full CUDA Toolkit isn't needed.
4. **Deno**, which yt-dlp needs for YouTube: in a terminal, `winget install DenoLand.Deno`.
5. **The Python packages:** in a terminal, in this folder:
   ```
   pip install -r requirements.txt
   ```
6. **Windows Developer Mode** (Settings → System → For developers). The model downloader uses symbolic links, which Windows otherwise refuses ("WinError 1314").

Then edit `channels.json` (see below) and double-click `tv.bat`.

## Installing on Linux (Linux Mint / Ubuntu)

1. The NVIDIA driver (Mint: Driver Manager), then check that `nvidia-smi` lists your card.
2. System packages:
   ```
   sudo apt install ffmpeg mpv python3-venv python3-pip curl
   ```
3. Deno, for YouTube: `curl -fsSL https://deno.land/install.sh | sh`
4. A Python environment at `~/tvenv` (the place `tv.sh` expects):
   ```
   python3 -m venv ~/tvenv
   source ~/tvenv/bin/activate
   pip install faster-whisper numpy nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*" "yt-dlp[default]"
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install speechbrain
   pip install --upgrade --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cpu
   ```
   The last line matters: SpeechBrain otherwise installs a torchaudio that doesn't match the CPU build of PyTorch, and the speaker model fails to load. The speaker lines can be left out if you don't want speaker colours.
5. `chmod +x tv.sh`, then edit `channels.json` and run `./tv.sh`.

## Using it

Start `tv.bat` (Windows) or `./tv.sh` (Linux). The first start downloads Whisper's model (about 3 GB). The terminal then prints an address such as `http://192.168.1.20:8080`: open it in your phone's browser (same Wi-Fi) and add it to the home screen. On Windows, allow Python through the firewall for private networks when asked. If the page won't open in your phone's Chrome, try Firefox.

Tap a channel. Satellite channels may take a while if the dish has to move; the picture starts after the channel's delay, with captions in step.

Options: `--port 8090` (a different port), `--screen 1` (put the picture on another display, counting from 0), `--model` (a different Whisper model; it must be one that can translate, so not `large-v3-turbo`).

To stop, press Ctrl+C in the terminal window.

## Adding channels: `channels.json`

Edit it in any text editor, then tap "Reload channel list" on the phone. The file has `defaults` (shared settings) and a list of `channels`. Each channel needs:

- `id`: short and unique, no spaces
- `name`: the button label
- `group`: the heading it appears under
- `url`: the stream (see below)
- `lang`: the spoken language, e.g. `"ru"`, `"fr"`, `"ar"`, `"he"`. Leave it out to let Whisper guess.

**Stream links:**

- **Satellite (Enigma2):** in OpenWebif, the stream icon next to a channel gives `http://<receiver>:8001/<service reference>`. The examples in `channels.json` use `192.168.1.100`: change it to your receiver's address. The service references in the examples are for Astra 28.2°E, Hot Bird 13°E, Astra 19.2°E, Eutelsat 5°W and 36°E; yours may differ.
- **YouTube:** a `watch?v=` link, or better, a channel's `/live` link (e.g. `https://www.youtube.com/@ABCNews/live`), which keeps working when the stream restarts.
- **Direct streams:** `.m3u8` or `.ts` links, often found in a broadcaster's own web player (browser developer tools → Network → filter `m3u8`).

**Optional settings per channel** (most are easier to set on the phone and then "Save for this channel"):

| Setting | What it does |
|---|---|
| `delay` | Seconds the picture is held behind live (default 10). More gives Whisper more time; less makes channel changes quicker. |
| `offset` | Moves captions earlier (negative) or later (positive), in seconds. |
| `anchor`, `margin` | Captions at the `"top"` or `"bottom"`, and how far from that edge (e.g. to clear a news ticker). |
| `font_size`, `text_colour`, `text_opacity`, `box_colour`, `box_opacity` | Caption style. Colours are `RRGGBB`. |
| `aspect` | Force the picture shape: `"16:9"`, `"4:3"` or `"auto"`, for channels that label it wrongly. |
| `deinterlace` | `"auto"` (on for receiver streams), `"yes"` or `"no"`. |
| `audio` | Which sound track: a number (0 = first) or a language tag such as `"eng"`. Useful where the first track is audio description. |
| `no_speech` | How readily lines that might not be speech (music, applause) are dropped: lower drops more, `1` keeps everything. |
| `wait` | How long to keep trying while the dish moves, in seconds (default 120). |
| `check_certificate` | `false` to skip checking the website's security certificate for this channel only. See below. |

**About `check_certificate`.** Some broadcasters' streams have certificates that Windows and recent ffmpeg (8.0 and later) don't accept, for example many Russian sites since 2022. With `"check_certificate": false`, that channel's stream is fetched without the check, which is no less safe than plain `http://`. This is limited to that one channel, unlike installing an extra root certificate in Windows, which would apply to every website.

## The standalone script

`live_subs.py` captions one channel from the command line, without the phone page:

```
python live_subs.py "<stream url>" --lang fr
python live_subs.py "<stream url>" --lang ru --delay 12 --font-size 56
python live_subs.py --help
```

`test_whisper.py` checks that Whisper runs on the graphics card: record 30 seconds with `ffmpeg -i "<stream url>" -t 30 -vn -ac 1 -ar 16000 test.wav`, then run `python test_whisper.py test.wav fr`. It reports how much faster than real time it is.

## Limitations

- Captions are in English only for the time being.
- Captions are only as good as Whisper's translation: very good for clear speech in major languages, weaker with crosstalk, loud music, dialects and code-switching (e.g. between Ukrainian and Russian). Arabic dialects and Chinese are noticeably weaker than European languages.
- Channel changes take the delay plus tuning time (plus dish movement for satellite).
- Encrypted (DRM) streams, as used by paid services and most catch-up players, can't be played.
- YouTube links depend on yt-dlp keeping up with YouTube; if they stop working, `pip install -U "yt-dlp[default]"`.
- Speaker colours are a best guess: similar voices, overlapping speech and one-word replies can fool it.

Please only use it with channels and streams you're entitled to watch.

## How it works (briefly)

For each channel, one ffmpeg fetches the stream and rewraps it without re-encoding. The controller passes the same data to mpv (through its own small web server) and to a second ffmpeg that extracts 16 kHz mono audio. The audio is cut into 3 to 8 second chunks at pauses and given to [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (`large-v3`, translating to English) on the GPU. Each line is shown through mpv's on-screen overlay at the moment its speech reaches the delayed picture. Speaker changes use word timings from Whisper and voice fingerprints from [SpeechBrain](https://speechbrain.github.io/)'s ECAPA model.

## Status

A hobby project, shared as it is. It works well in daily use on the setups described above, but it hasn't been tested widely. Issues and suggestions are welcome, though I can't promise support.

## Licence

MIT: see [LICENSE](LICENSE).

Built on Whisper (OpenAI), faster-whisper (SYSTRAN), SpeechBrain, mpv, ffmpeg and yt-dlp.

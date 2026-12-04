# Jarvis

Offline desktop voice assistant for Windows 11.

Say the wake word (or hold a hotkey), speak a command in Russian, Jarvis
recognizes it locally (faster-whisper), matches it against the commands in
`config.yaml`, runs the action and answers by voice (Piper). No cloud services are used;
internet is needed only once to download the models.

## Setup

```powershell
uv sync                        # CPU only
uv sync --extra gpu            # with CUDA libraries for the RTX GPU
uv run jarvis-download-voice   # download the Piper voice (once)
uv run jarvis-download-wakeword  # optional: English "hey jarvis" model
uv run jarvis --list-devices   # check that the ReSpeaker is visible
```

The speech model (`large-v3-turbo`, about 1.6 GB) downloads automatically on the
first run and is cached afterwards.

## Run

```powershell
uv run jarvis                          # say "Джарвис, ..." or hold F9 and speak
uv run jarvis --text "открой блокнот"  # test a command without the microphone
```

Wake word: a custom Russian "Джарвис" model (`models/wakeword/jarvis_ru.onnx`)
trained with [livekit-wakeword](https://github.com/livekit/livekit-wakeword) on
1650 synthetic clips from 95 Russian voices. It runs fully offline. Say it with
the command in one phrase: "Джарвис, открой блокнот". If it wakes up by itself,
raise `wake.threshold`; if it does not hear you, lower it.

Evaluation on the held-out set (500 wake words, 1 h of negatives):

| threshold | recall | false alarms / hour |
|-----------|--------|---------------------|
| 0.50      | 93%    | 4.0                 |
| 0.64      | 90%    | 1.0                 |
| 0.75      | 88%    | 0                   |

### Retraining the wake word

Needs a CUDA GPU and a LiveKit Cloud project (speech synthesis for the training
data happens in the cloud, once):

```powershell
uv tool install --python 3.13 --torch-backend cu128 "livekit-wakeword[train]"
lk cloud auth
mkdir training; cd training; lk app env -w   # writes .env.local (git-ignored)
# load .env.local into the environment, then:
livekit-wakeword setup --wakeword "Джарвис" --language ru --eval --hard-negative "Дарвин" --hard-negative "жарко" --hard-negative "Джерри" --hard-negative "Джаспер"
livekit-wakeword train --wakeword "Джарвис" --type standard --out models
```

Check the wake word pipeline without a microphone:

```powershell
uv run python tools/wake_selftest.py
```

## Tray icon and autostart

```powershell
uv run jarvis --tray                  # tray icon: blue = waiting, green = listening, orange = busy, grey = muted
uv run jarvis --install-autostart     # start hidden with the tray icon when you log in to Windows
uv run jarvis --remove-autostart
```

The tray menu has *Mute microphone*, *Open log* (`jarvis.log`) and *Quit Jarvis*.
Only one Jarvis runs at a time: a second start exits with a message.

## Conversation

- **Interrupt:** say "Джарвис" (or press the hotkey) while Jarvis is talking: he stops and listens
  for the new command. Works for timer announcements too.
- **Follow-up:** for `wake.follow_up_seconds` (default 4 s) after an answer Jarvis keeps listening, so a
  follow-up question needs no wake word. Set it to 0 if other voices in the room trigger it.
- The Qwen3-TTS server runs in a Windows job tied to Jarvis: it exits with Jarvis even if the console
  window is closed or Jarvis crashes.

## Timers, reminders, weather, windows

Handled by the local LLM through whitelisted tools:

- "поставь таймер на пять минут", "напомни через 20 минут проверить духовку",
  "напомни в семь вечера позвонить маме", "какие у меня таймеры", "отмени все таймеры".
  Jarvis beeps and speaks when one is due; pending ones are kept in `timers.json` and survive a restart.
- "какая погода", "погода завтра в Москве": [Open-Meteo](https://open-meteo.com) (free, no key, needs
  internet). Set the default city with `weather_city` in `config.yaml`.
- "сверни окно", "разверни окно", "закрой окно", "переключись на хром", "покажи рабочий стол"
  (Win32 API; spoken names like "хром" or "ватсап" map to window titles or process names).

## Local LLM (free-form requests)

Requests that no rule in `config.yaml` matches go to a local LLM through
[Ollama](https://ollama.com) (default model `qwen3.5:9b`, about 6.6 GB of VRAM).
The model can only call whitelisted tools: the configured commands, system
volume (set / louder / quieter / mute), media keys (play/pause, next, previous),
time and date. Anything else it answers in words or declines. Follow-up
requests ("а теперь ещё тише") are understood for 2 minutes.

```powershell
winget install Ollama.Ollama
ollama pull qwen3.5:9b
uv run python tools/llm_selftest.py   # which tool the model picks, nothing is executed
```

Set `llm.enabled: false` to run with rules only. If Ollama is not running,
Jarvis says so and the rules keep working.

## Voice (Qwen3-TTS)

Jarvis speaks with a "butler" voice designed with
[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (Apache 2.0). On Windows the
model is slower than real time (about 1.5 s per second of speech on an RTX
5080), so:

- every fixed phrase (command replies, volume 0-100, every clock time) is
  rendered once into `models/voice-cache/jarvis` and plays instantly;
- other text (LLM answers, the date) goes to a local Qwen3-TTS server that
  Jarvis starts in the background (`tools/qwen_tts_server.py`, ~4.6 GB VRAM,
  streamed with faster-qwen3-tts: first sound after ~0.3 s);
- Piper is the fallback while the server is loading or if it is down.

Qwen3-TTS needs torch, so it lives in its own environment:

```powershell
uv venv --python 3.12 training\qwen-tts
uv pip install --python training\qwen-tts\Scripts\python.exe qwen-tts soundfile
uv pip install --python training\qwen-tts\Scripts\python.exe --reinstall-package torch --reinstall-package torchaudio torch torchaudio --torch-backend cu128
# first run picks the reference clip of the voice, later runs only add missing phrases (~25 min for all)
training\qwen-tts\Scripts\python.exe tools\jarvis_style_samples.py   # voice candidates; random each run, so back up models\voice-cache\jarvis\reference.wav
training\qwen-tts\Scripts\python.exe tools\build_voice_cache.py --voice-dir models\voice-cache\jarvis --reference training\voice-samples\jarvis-style\ai_butler_1.wav --reference-text "Добрый день, сэр. Все системы работают в штатном режиме. Сейчас пятнадцать часов сорок минут. Позволю себе заметить, что вы не спали уже двадцать часов. Чем могу помочь?"
uv run --no-sync python tools/check_voice_cache.py --fix   # Whisper check of every clip
```

After adding a command with a new `reply`, run `build_voice_cache.py` again.
The live server runs on [faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts)
(MIT, CUDA graphs). On an RTX 5080 it takes about 0.6-1.3 s per sentence, with
~4.6 GB of VRAM. The reference package takes 4-5 s per sentence. It needs its own environment:

```powershell
uv venv --python 3.12 training\fqtts
uv pip install --python training\fqtts\Scripts\python.exe faster-qwen3-tts soundfile "transformers==5.15.1" --torch-backend cu128
training\fqtts\Scripts\python.exe tools\fqtts_bench.py   # speed check with the butler voice
```

Set `tts.qwen_server: false` to use only the cache plus Piper.

## Adding commands

Edit `config.yaml`. Allowed action types:

| type   | fields          | example                                  |
|--------|-----------------|------------------------------------------|
| launch | path, args      | `{type: launch, path: "C:\\Program Files\\Steam\\steam.exe"}` |
| open   | target          | `{type: open, target: "%USERPROFILE%\\Documents"}` |
| url    | url             | `{type: url, url: "https://example.com"}` |
| say    | (reply only)    | `{type: say}`                            |

Every word of a phrase must be present in what you say (small recognition
errors are tolerated), so "закрой блокнот" does not trigger "открой блокнот".
There is intentionally no action that runs arbitrary shell commands.

## Roadmap

1. Push-to-talk, rule-based commands, voice reply (done)
2. Wake word "Джарвис" (done)
3. Local LLM with a whitelist of tools for free-form requests (done)
4. Natural voice: Qwen3-TTS with a pre-rendered phrase cache (done)
5. Optional satellites (Raspberry Pi / ESP32)

## Music

"Включи музыку", "пауза", "следующий трек", "что сейчас играет" use the Windows media
sessions (the same controls as the volume flyout), so they work with any player that shows
there (Yandex Music, Spotify, browsers). If nothing is open, "включи музыку" starts
`music_app` from config.yaml and presses play when it is ready.

## Internet

- "Открой википедию", "открой сайт ynet" -> opens the site in the default browser.
- "Найди в гугле котиков" -> opens a Google search page.
- "Какой курс доллара?", "Кто такой ...?", "Какие новости?" -> searches and answers by voice
  (says "Сейчас поищу." first; an answer takes about 4-10 s).

Search engines, in order: Brave Search API if the `BRAVE_API_KEY` environment variable is set
(reliable; about 1000 free queries a month), then the `ddgs` package (no key, but it scrapes
search engines and sometimes finds nothing), then the Wikipedia API. Web text is given to the
LLM only in a round without tools and is not kept in the chat history, so a page cannot make
Jarvis do anything.

## Memory

Jarvis keeps a journal of every conversation turn (what you said, which tool ran, what it
answered) and notes you ask it to keep. Both live in `memory.db` (local, git-ignored).

- "Запомни, что паспорт в синей папке" / "Где мой паспорт?" / "Забудь про паспорт"
- "Что мы делали вчера?", "Какую музыку я сегодня слушал?", "Когда я ставил таймер?"

Search combines words (SQLite FTS5, trigram, so word forms match) and meaning (embeddings from
`qwen3-embedding:0.6b` in Ollama, on the CPU, no VRAM): `ollama pull qwen3-embedding:0.6b`.
The journal is kept `memory_days` (90); notes stay until you ask to forget them. Questions about
memory themselves are not journaled.

## Tests

    uv run pytest                 # all tests
    uv run pytest tests/test_rules.py
    uv run pytest -m llm -v       # LLM routing: phrase -> tool, needs Ollama running

`tests/test_llm_routing.py` replaces every tool with a spy, so nothing happens on the PC.
Add a phrase there whenever Jarvis misunderstands something in real use. The model is not
fully deterministic: a single failure is a hint, a repeated one is a regression.

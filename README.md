# Jarvis

Offline desktop voice assistant for Windows 11.

Stage 1: hold a hotkey, speak a command in Russian, Jarvis recognizes it
locally (faster-whisper), matches it against the commands in `config.yaml`,
runs the action and answers by voice (Piper). No cloud services are used;
internet is needed only once to download the models.

## Setup

```powershell
uv sync                        # CPU only
uv sync --extra gpu            # with CUDA libraries for the RTX GPU
uv run jarvis-download-voice   # download the Piper voice (once)
uv run jarvis --list-devices   # check that the ReSpeaker is visible
```

The speech model (`large-v3-turbo`, about 1.6 GB) downloads automatically on the
first run and is cached afterwards.

## Run

```powershell
uv run jarvis                          # hold F9 and speak
uv run jarvis --text "открой блокнот"  # test a command without the microphone
```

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

1. Push-to-talk, rule-based commands, voice reply (this stage)
2. Wake word "Джарвис"
3. Local LLM with a whitelist of tools for free-form requests
4. Optional satellites (Raspberry Pi / ESP32)

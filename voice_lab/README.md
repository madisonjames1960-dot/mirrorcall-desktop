# Voice lab (test only)

A test bench for MirrorCall's planned live voice changer. Nothing here ships in the app.

- Model under test: MeanVC2 (ASLP-lab, Apache-2.0), streaming zero-shot voice conversion on CPU.
- Put clips in `voice_lab/clips/`: `source*.*` = the speaker's own voice, `target*.*` = the voice to copy
  (only with that person's consent). Any audio format works; they are converted to 16 kHz mono.
- Pushing to the `voice-lab` branch runs `.github/workflows/voice-lab.yml` on a 4-core CPU runner.
  It converts every source with every target, times the streaming engine, and commits the results
  to `voice_lab/results/`.

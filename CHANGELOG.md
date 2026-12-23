# Changelog

Notable changes to `omi_audio`. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows [semantic versioning](https://semver.org/) — with the usual caveat that
`0.x` makes no compatibility promise, and this is an alpha.

## [0.4.0a1] — unreleased

### Fixed

- A program that ends with a playback or capture device still open exits. The
  devices are closed from `atexit`; one closed during interpreter shutdown
  waited for ever for its audio thread.

### Added

- `omi_audio.graph`, an audio processing graph on the Web Audio API's model,
  rendered by every `Mixer` as `mixer.graph` (`AudioEngine.graph`): `Gain`,
  `Oscillator` with `PeriodicWave`, `BufferSource`, `CaptureSource`,
  `BiquadFilter`, `Delay`, `WaveShaper`, `DynamicsCompressor`, `Convolver`,
  `Analyser`, `ChannelSplitter`, `ChannelSelector`, `ChannelMerger` and
  `Panner`, with Web Audio's channel counting and up- and down-mixing. It
  allocates nothing on the audio thread. See `docs/GRAPH.md`.
- A graph renders only the nodes something is heard through: a node that is
  not playing, is paused, or is at a gain of nought (a `Panner`, both ear
  gains) does not read its inputs, and what only such nodes read is not
  rendered. `Node.listening()`, `Node.silent()`, `Node.resume(missed)`,
  `Node.observed`, `Graph.rendered` and `Graph.clock`. A source resumed is
  where it would have been; a filter, delay, convolver, compressor or panner
  resumed starts from silence. See "What is rendered" in `docs/GRAPH.md`.
- A `BiquadFilter` is redesigned in about 30 microseconds, a `WaveShaper`
  oversamples with one sum of products for each direction, and a `Panner`'s
  head shadows work in buffers made when it joins a graph;
  `tests/test_graph_cost.py` holds each node to a hundredth of the time a
  512-frame block plays for.
- `device.open_capture()`, `capture_devices()`, `MiniaudioCapture` and
  `NullCapture`: an audio input through miniaudio, mixed to one channel, or
  silence where there is none.
- `graph.BufferSource.start(offset)`: play from `offset` seconds into the
  buffer, folded into a loop.
- `graph.Node.settle()`: a node's gain (a `Delay`'s delay, a `Panner`'s ear
  gains and propagation delay) taken as reached, not ramped to.
- `synth.convolved(signal, response)`, by FFT; `synth.reverberated` uses it,
  so a clip seconds long in a room a second long is made in milliseconds.

- A reverb over the whole mix, `Mixer.reverb` and `AudioEngine.reverb`: the
  sound of the place the listener is in, with a `level`, a `decay` in seconds
  and a `damping`. It is Schroeder's arrangement, four feedback combs per ear
  in parallel and two allpass diffusers in series, with every delay a
  different prime number of samples. Each comb is scaled so broadband sound
  comes back at about its own loudness at a `level` of one, whatever the
  decay. It is processed in stretches no longer than its shortest delay, so it
  runs vectorised and allocates nothing on the audio thread; at a level of
  nought, or once its tail has decayed away, it costs nothing. See
  `docs/MIXING.md`.
- `synth.surf` and `synth.birdsong`, looping ambience made without a
  recording: waves breaking and running back over a dark noise bed, and several
  birds singing at different distances. Both loop without a seam.
- `VoiceHandle.set_rate(rate)`: a playing sound's speed and pitch, changed from
  the next block.
- `Clip.wav_bytes()`: a clip as a mono 16-bit PCM WAV file, for shipping
  audio made in code as a file any decoder reads.
- `omi_audio.vehicle`: a road vehicle's motor whine, tyre roll and scrub, wind
  and impacts, driven from speed, tyre scrub, throttle and ground contact, with
  a `VehicleSoundTuning` of the vehicle's own figures. See
  `docs/GAME-INTEGRATION.md`.

### Changed

- The warning `open_device()` logs when a backend fails in an undocumented
  way, and the debug line logged when the bundled `libopus` will not load,
  carry the exception's traceback.

## [0.3.0a1] — 2026-09-12

### Added

- Ogg Opus decoding, through the new optional `opus` extra. `KHR_audio_emitter`
  names Opus as the better of its two codec extensions and a document offering
  both prefers it, so a build that could not read it fell back to the MP3 every
  time. `formats.decodable()` now reports it.

  The container is demultiplexed in `omi_audio._opus` from RFC 3533 and RFC 7845
  — the pages, the segment table that laces packets across them, the `OpusHead`
  header and the pre-roll every decoder must discard — because no package does
  that part. The codec itself is `libopus`, supplied by `opuslib-next-bundled`,
  whose wheels carry one for Linux, macOS and Windows at about 330 KB each. A
  system `libopus` is used where there is one and the extra is absent; that
  covers most Linux desktops, but it is not a component Windows or macOS ships,
  so the system alone would decode on one platform and quietly fail on the two
  others. The whole chain is BSD-3-Clause.

  Opus is recognised from the bytes rather than from a name or a declared MIME
  type, so a mislabelled payload still decodes and Ogg Vorbis — which is
  also Ogg, and which the backend reads — is left alone.

### Changed

- `clip.decoder_available()` now answers "can anything here decode", which is
  what it always said it did. It was equal to "is `miniaudio` installed" only
  because `miniaudio` was the sole decoder; Opus goes through `libopus` with no
  backend involved, so the two questions have different answers on a machine
  with one library and not the other. Code wanting the backend specifically
  should ask `device.miniaudio_available()`.

## [0.2.0a1] — 2026-08-06

### Added

- `synth.rumble` — the low end of the range: noise with the top rolled away
  over a tone that falls as it goes, optionally saturated. `synth.impact` is
  white noise and is therefore bright however long it decays, so a detonation
  or a motor built from it comes out as a crack; this is the generator those
  want. `cutoff`, `pitch`/`pitch_end`, `tone`, `drive`, `tilt` and `attack`
  are its numbers, and the level is normalised afterwards so driving a sound
  makes it dirtier and never louder.

  **`tilt` is where weight should come from**, in decibels per octave: it
  leans the noise toward the bottom, which is what a blast, a motor and
  thunder are. Weight from `tone` is a different sound and usually the wrong
  one — a low sine under a hard attack is a *drum*, and one that falls as it
  goes is a drum being tuned, which is what it reads as however small a share
  of the mix it has. Reach for `tone` when something is meant to have a note
  in it.

  `cutoff` and `floor` are the top and the bottom edges of its noise, and the
  two together are a **band** — which is what anything hollow is. A tube rings
  around a pitch and has almost nothing underneath it, and that is the
  difference between the pop of a mortar and a thump.

- `synth.reverberated` — the tail of a room, baked into a clip when it is
  made. **Not a stronger `echoed`**: discrete returns are heard as returns —
  a clap, and then another clap — where a room is heard as one sound going
  on, and a short bright report with no tail reads as a *drum* however its
  spectrum is arranged. Three bands decaying at their own rates, with the
  middle outlasting both the bottom and the top, because that is what
  distance does to a sound. Nothing here runs on the audio thread and the
  mixer still has no reverb bus; what it has is clips that already sound like
  they happened somewhere.

- `synth.echoed` — a clip with quieter copies of itself behind it. A
  slap-back rather than reverb: there is no room modelled here, and what a
  hard sound in a large place gives back is a handful of discrete returns.
  `damping` and `thinning` take the top and the bottom off each repeat in
  turn, which is what stops a return sounding like the same event happening
  again: air takes the high end as the sound travels, and a near-field thump
  never comes back off anything at all. The result is never louder than what
  it was given.

## [0.1.0a1] — 2026-07-31

Initial public release. An alpha: the API may still move.

### The package

Renderer-agnostic spatial audio built natively on glTF's `KHR_audio_emitter`
model — which is the Web Audio `PannerNode` model — and mixed in NumPy. NumPy is
the only hard dependency; `miniaudio` is an optional extra for decoding files
and reaching a sound card, and without it the library still mixes and stays
silent.

### What is in it

- The data model (`model`) - `KHR_audio_emitter` as plain dataclasses, field
  for field, with the extension's own names and defaults. `from_gltf` /
  `to_gltf` round-trip, and `from_gltf` never raises whatever a third-party
  document contains. Node and scene emitter references are read, so a positional
  emitter can be located.
- Resolving a document's audio (`library`) - `AudioLibrary` holds what one
  document's `audio` array has resolved to. **A `uri` is never resolved, opened
  or interpreted by this package**: the application supplies a `fetch` callback,
  because only it knows where its content lives and what a third-party document
  may reach. Audio arrives as a local file, as bytes, or as an already-decoded
  clip — so `bufferView` audio (every `.glb`) and `data:` URIs play, and a
  download that lands three frames later is an ordinary silence until it does.
- Spatialisation (`spatial`) - the extension's three distance models
  implemented as written, the Web Audio cone, equal-power stereo panning with
  the behind-the-listener fold, and VRML97's two ellipsoids for `Sound` nodes,
  which nothing else can express. Every curve is a pure function of geometry.
- Clips (`clip`) - encoded audio decoded to mono float32 at one rate, from a
  file or from bytes, decoded once and cached by name.
- The mixer (`mixer`) - a fixed voice pool summed into stereo blocks:
  allocation-free, lock-free on the audio thread, priority-based voice stealing,
  per-block gain ramping, and an underwater low-pass.
- The device seam (`device`) - `miniaudio`, or silence. A missing package, a
  device that will not open and a machine with no audio hardware all end in one
  warning and a `NullDevice`; `open_device()` cannot raise.
- The engine (`engine`) - the one object an application holds, keeping
  decoding and path resolution off the audio thread.
- Synthesised sounds (`synth`) - tones, chirps, noise and impacts made out of
  arithmetic, so a demo or a test needs no assets and no licences.

### Known limitations

- Stereo only, and the pan carries azimuth alone: a sound overhead and one
  dead ahead are indistinguishable. Height needs an HRTF, surround needs more
  than two channels, and neither is implemented.
- No reverb, occlusion or doppler. `muffle` is the only effect and it is a
  master-bus low-pass.
- No streaming: clips are decoded whole, into memory.
- No scheduling: nothing here has a clock, so `autoplay` starts when the
  application says its scene has begun.
- `maxDistance` follows the extension's formulas, not its prose; the two
  disagree, and only the `linear` model uses it. `PositionalProperties.in_range()`
  is the other reading, kept explicit. See
  [SPATIALISATION.md](docs/SPATIALISATION.md#maxdistance-means-two-different-things-and-this-library-picks-one).

### Quality of the release

- 435 tests, 99% branch coverage, `ruff` and `mypy --strict` clean, all gated in
  CI across Python 3.10–3.15 with and without the optional backend.
- `py.typed` shipped, so the annotations are a promise downstream type checkers
  can use.
- Largely LLM-written, and the README, the package docstring and
  [SECURITY.md](SECURITY.md) all say so. Review it before relying on it for
  anything that matters.

[0.4.0a1]: https://github.com/mcfletch/omi_audio/compare/v0.3.0a1...HEAD
[0.3.0a1]: https://github.com/mcfletch/omi_audio/releases/tag/v0.3.0a1
[0.1.0a1]: https://github.com/mcfletch/omi_audio/releases/tag/v0.1.0a1

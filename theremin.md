> built 2026-12-22 04:51 UTC from f8335e7 (main) · theremin 0.0.8. Details: build_info.json

# index.html.md

# theremin

A video-to-sound theremin.

To install:	`pip install theremin`

To also install the real-time audio engine (needed to actually *play*):

```default
pip install theremin[audio]
```

The `audio` extra pulls in [`pyo`](http://ajaxsoundstudio.com/software/pyo/), which
needs system libraries (portaudio, portmidi) and publishes no universal wheels –
so it is deliberately **not** a hard dependency. Everything that does not make
live sound (feature extraction, the recorded-event helpers, the CLI entry point)
imports and tests fine without it; only `theremin.audio` and the modules built on
it require `pyo`. On macOS/Linux you will typically want the system libraries
first (`brew install portaudio portmidi` / `apt install portaudio19-dev libportmidi-dev`).

> **Note:** This Python package is semi-dormant. Its browser-based successor is
> [thoremin](https://apps.thorwhalen.com/thoremin/) – a client-side hand
> theremin (webcam gestures to live audio, all in the browser) that carries this
> project’s vision forward.

# About this project

The theremin, an iconic electronic musical instrument invented in the 1920s by [Léon Theremin](https://www.youtube.com/watch?v=w5qf9O6c20o), is played without physical contact, using hand movements to control pitch and volume through electromagnetic fields.

Today, with advancements in digital sensors, AI-based models for real-time sensor data processing, and sophisticated audio generation tools, there is an unprecedented opportunity to generalize the theremin’s concept into a flexible framework and platform. This initiative, the theremin Project, aims to explore the sonification of physical activity, opening new avenues for musical expression.

Musical instruments are fundamentally devices that translate physical interactions into sound. The physical properties of an instrument—be it the strings of a violin or the keys of a piano—not only shape the sound produced but also influence how musicians interact with them. These interactions impose constraints that, far from being restrictive, inspire and guide creativity in profound ways. The theremin Project leverages modern digital technologies to expand this paradigm, enabling users to explore countless ways to produce sound through movement. By mapping visual cues (e.g., gestures, facial expressions), tactile inputs, or even audio signals (e.g., sounds from objects or voice) to sound, the project empowers users to create entirely new instruments, each with its own creative constraints ripe for exploration.

The complexity of these mappings introduces a learning curve, but also vast creative potential. A key advantage of the project’s flexible mapping approach is its adaptability: complex mappings can be simplified for beginners to quickly express themselves, with the option to gradually increase complexity as their skills develop. This scalability bridges the spectrum of musical expression, from effortless AI-generated music—where anyone can create high-quality songs with minimal input—to the nuanced, skill-intensive artistry of acoustic instruments. While AI-driven tools risk flooding the music space with low-effort content, the theremin Project seeks to explore the middle ground, fostering tools that balance accessibility with expressive depth.

Consider the extremes: on one end, AI allows someone with no musical training to generate a song by clicking a button or describing its style, offering high quality but limited personal expressivity. On the other, acoustic instruments demand years of practice to unlock their full potential, rewarding players with profound expressive control. The theremin Project envisions a platform where users can navigate this spectrum, creating instruments that adapt to their abilities while encouraging growth. By providing intuitive tools to map movement to sound, the project aims to democratize musical expression, uncover novel modes of creativity, and inspire a new generation of digital instruments.

Along with advancements in Music AI, we should be able to explore a large range of possibilities of expressive control. One point on this spectrum would be to take an existing piece of music, and direct many aspects of it’s rendition via visual cues, like a conductor (which was one of the candidate names for this project, along with maestro, director, and orchestrator – all already taken on pypi, the repository of all python packages).

The theremin project is a bold step toward this future, inviting exploration of the vast possibilities at the intersection of movement, sound, and technology.

## Work in Progress

The objective of this project is to enable users to easily make mappings between sensors and sound,
in such a way that is advantageous for whatever their goal is:
playing music, learning how to play music, making some sound producing installation, sonifying some data stream, etc.

Note that here were’s starting with video and keyboard as the main “sensors”, but the plan is to generalize this to all possible streams of input control.
One of the main targets being controlling via sound itself.
That is, giving our sound producing system the ability to hear as well.
This, we hope, will open up many interesting abilities when paired with AI music gen, both for education and for improvisation.

## A few links:

See Leon theremin [playing his own instrument](https://www.youtube.com/watch?v=w5qf9O6c20o),
or also here, [playing “Deep Night” (1930)](https://www.youtube.com/watch?v=WhR2e9ab-Uw).
The first one I even heard:
[Samuel Hoffman playing “over the rainbox”](https://www.youtube.com/watch?v=K6KbEnGnymk).
Someone might complain if I don’t mention Led’s Zepplin’s Jimmy Page… [playing around](https://www.youtube.com/watch?v=KPhXm-UPfEU) with a theremin – but personally, though I appreciate the exploration, I don’t consider it as being “playing the theremin”.

![theremin_processing_pipeline](https://github.com/user-attachments/assets/2b3e7874-9ca6-456d-ad70-89234f9d6e4a)

# Old “about”

The objective of this project is to make “instruments” that work like a theremin, that is, whereby the features of the sounds produced are controlled by the position of the left and right hand.

That, but generalized.
A theremin is an analog device that whose sound is parametrized by two features only:
Pitch and volume, respectively controlled by the left and right hand; the
distance from the device’s sensor determines the pitch and volume of the sound produced.

Here, though, we’ll use video as our sensor (and will consider more kinds of sensors later): So we can not only detect the positions of the hands, but also the positions of the fingers, and the angles between them,
detect gestures, and so on. Further, we can use the facial expressions to add to
the parametrization of the sound produced.

What the project wants to grow up to be is a platform for creating musical instruments
that are controlled by the body, enabling the user to determine the mapping between
the video stream and the sound produced.
We hope this will enable the creation of new musical instruments that are more
intuitive and expressive than the traditional theremin.


# api.html.md

# API reference

| [`theremin`](_autosummary/theremin.html.md#module-theremin)   | The objective of this project is to make "instruments" that work like a theremin, that is, whereby the features of the sounds produced are controlled by the position of the left and right hand.   |
|-----------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|


# _autosummary/theremin.html.md

# theremin

The objective of this project is to make “instruments” that work like a theremin,
that is, whereby the features of the sounds produced are controlled by the position of
the left and right hand.

That, but generalized.
A theremin is an analog device that whose sound is parametrized by two features only:
Pitch and volume, respectively controlled by the left and right hand; the
distance from the device’s sensor determines the pitch and volume of the sound produced.

Here, though, we’ll use video as our sensor, so we can not only detect the positions
of the hands, but also the positions of the fingers, and the angles between them,
detect gestures, and so on. Further, we can use the facial expressions to add to
the parametrization of the sound produced.

What the project wants to grow up to be is a platform for creating musical instruments
that are controlled by the body, enabling the user to determine the mapping between
the video stream and the sound produced.
We hope this will enable the creation of new musical instruments that are more
intuitive and expressive than the traditional theremin.

Right now, the project is very much in its infancy, and we’re just trying to get the
basics working.

Here’s a bit about what exists so far:

* \_03_hand_gesture_recognition_with_video_feedback.py: Detects hand gestures and overlays
  : the detected landmarks and categories on the video stream in real-time.
* \_06_hand_gesture_w_slabs.py: The same, but using slabs, for a better framework setup
* \_05_a_wrist_lines.py: Draws lines showing the wrist position on the video stream
  : in real-time.
* \_07_wrist_lines_w_sound.py: Draws lines showing the wrist position on the video stream
  : and produces sound based on the wrist position. The resulting sound is horrible though,
    due to the lack of a proper real-time setup (I believe). The sound produced is
    produced in realtime, but only a small waveform chunk is produced.
    It’s choppy.
    \*\*We need to buffer the stream of sound features and have an independent process that
    reads from the buffer and produces the sound, taking more than one chunk of
    information to determine the sound produced.\*\*
* \_08_keyboard_theremin.py: To reduce the complexity of the sound produced, this script
  : uses a keyboard to produce sound, with the pitch and volume controlled by the
    left and right hand, respectively. This doesn’t work well at all. More work is needed.

### Modules

| [`control_events`](_autosummary/theremin.control_events.html.md#module-theremin.control_events)   | Pure helpers for recorded synth control events (record-to-render data hygiene).   |
|--------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------|
| [`display`](_autosummary/theremin.display.html.md#module-theremin.display)                 | Display utilities for theremin visualization.                                     |
| [`framework`](_autosummary/theremin.framework.html.md#module-theremin.framework)             | Theremin framework core - meshed.slabs based architecture.                        |
| [`main`](_autosummary/theremin.main.html.md#module-theremin.main)                       | Command-line interface for the theremin application.                              |
| [`script_utils`](_autosummary/theremin.script_utils.html.md#module-theremin.script_utils)       | Utility functions for running the theremin scripts.                               |
| [`util`](_autosummary/theremin.util.html.md#module-theremin.util)                       | Utils for theremin.                                                               |
| [`video_features`](_autosummary/theremin.video_features.html.md#module-theremin.video_features)   | Hand gesture recognition and feature extraction for theremin.                     |


# _autosummary/theremin.control_events.html.md

# theremin.control_events

Pure helpers for recorded synth control events (record-to-render data hygiene).

A theremin run records what happened to the synth as *control events*: a list of
`(relative_time_seconds, knobs_dict)` pairs, where each `knobs_dict` maps a
parameter name to a number, a string, or a parameter-spec dict (e.g.
`{'value': 440, 'time': 0.025}`). Control events must always be *plain data*
– hashable string keys, JSON-serializable values, never live pyo signal
objects – so they can be saved, inspected, and re-rendered offline.

This module owns that contract. It fixes the root cause of issue #4
(“Failed to render events: unhashable type: ‘SigTo’”): the recording’s initial
snapshot includes the synth’s *settings* (non-live parameters, such as the
string `waveform='sine'`) alongside its *dials* (live parameters such as
`freq` and `volume`). The offline renderer (`hum`’s
`Synth.render_events`) drives **every** key present in the events with a
fresh `pyo.SigTo` control signal, so a settings key makes it pass a `SigTo`
where the synth function expects, say, a waveform *name* – and
`theremin_synth` then uses that value as a dict key, which dies because
`SigTo` is unhashable. The fix is data hygiene, not renderer patching:
restrict the rendered event stream to dial parameters (settings are baked into
the synth function’s defaults) and guarantee every value is plain data.

`render_recording` is the *only* place in the package allowed to call a synth’s
`render_events`: making it a named function is what lets the fix be tested at
its call site instead of only in the helper it delegates to (see
`theremin/tests/test_render_call_site.py`).

Everything here is pure and pyo-free, so it is testable without an audio server.

### Functions

| [`looks_like_live_signal`](_autosummary/theremin.control_events.html.md#theremin.control_events.looks_like_live_signal)(obj)                        | True for pyo `SigTo`-like live signal objects (duck-typed, no pyo import).    |
|-----------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------|
| [`plain_control_value`](_autosummary/theremin.control_events.html.md#theremin.control_events.plain_control_value)(value)                         | Return a plain-data (JSON-serializable) representation of a knob value.       |
| [`render_recording`](_autosummary/theremin.control_events.html.md#theremin.control_events.render_recording)(synth, control_events, \*[, ...]) | Render a run's recorded control events to an audio file.                      |
| [`renderable_events`](_autosummary/theremin.control_events.html.md#theremin.control_events.renderable_events)(control_events, \*[, dials])     | Restrict recorded control events to plain-data dial updates, ready to render. |
| [`synth_dials`](_autosummary/theremin.control_events.html.md#theremin.control_events.synth_dials)(synth)                                 | Best-effort extraction of a synth's dial (live parameter) names.              |

### theremin.control_events.looks_like_live_signal(obj)

True for pyo `SigTo`-like live signal objects (duck-typed, no pyo import).

A live control signal exposes `value` and `time` attributes and is not a
mapping. Numbers, strings, dicts and other plain data all return False.

```pycon
>>> looks_like_live_signal(440.0), looks_like_live_signal('sine')
(False, False)
>>> looks_like_live_signal({'value': 440, 'time': 0.025})
False
>>> class FakeSigTo:
...     value, time = 440.0, 0.025
>>> looks_like_live_signal(FakeSigTo())
True
```

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### theremin.control_events.plain_control_value(value)

Return a plain-data (JSON-serializable) representation of a knob value.

- numbers and strings: unchanged (numpy scalars converted to builtins)
- mappings: converted recursively
- SigTo-like live signals: converted to their parameter dict, keeping only
  numeric parameters (a nested live `value` has no plain representation)

```pycon
>>> plain_control_value(440.0)
440.0
>>> plain_control_value({'value': 440, 'time': 0.025})
{'value': 440, 'time': 0.025}
>>> class FakeSigTo:
...     def __init__(self):
...         self.value, self.time, self.mul, self.add = 880.0, 0.1, 1.0, 0.0
>>> plain_control_value(FakeSigTo())
{'value': 880.0, 'time': 0.1, 'mul': 1.0, 'add': 0.0}
```

* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

### theremin.control_events.render_recording(synth, control_events, `*`, output_filepath='theremin_recording.wav')

Render a run’s recorded control events to an audio file. Dial keys only.

This is the fix site for issue #4, and the **only** place in the package
allowed to call a synth’s `render_events`: the offline renderer wraps
every key it is handed in a fresh live control signal, so letting a settings
key (e.g. `waveform='sine'`) through delivers an unhashable `SigTo`
where the synth function expects a name. Restricting the stream to the
synth’s dials (`synth_dials`) and plainifying it (`renderable_events`) is
what prevents that.

Returns the path written to.

```pycon
>>> class FakeSynth:
...     _dials = {'freq', 'volume'}
...     def render_events(self, events, output_filepath):
...         self.rendered = events
>>> synth = FakeSynth()
>>> recording = [(0, {'freq': 440, 'waveform': 'sine'}), (1.0, {})]
>>> render_recording(synth, recording, output_filepath='out.wav')
'out.wav'
>>> synth.rendered
[(0.0, {'freq': 440}), (1.0, {})]
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### theremin.control_events.renderable_events(control_events, `*`, dials=None)

Restrict recorded control events to plain-data dial updates, ready to render.

Keeps only the keys in `dials` (when given): non-dial “settings” (e.g. a
string waveform name) cannot be driven by a control signal in an offline
render and are baked into the synth function’s defaults instead. Every kept
value is converted to plain data via `plain_control_value`. Timestamps and
event order are preserved – including trailing empty events, which define
the total render duration.

```pycon
>>> events = [
...     (0, {'freq': {'value': 440, 'time': 0.025}, 'waveform': 'sine'}),
...     (0.5, {'freq': 452.1}),
...     (1.0, {}),
... ]
>>> renderable_events(events, dials={'freq', 'volume'})
[(0.0, {'freq': {'value': 440, 'time': 0.025}}), (0.5, {'freq': 452.1}), (1.0, {})]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`float`](https://docs.python.org/3/builtins/functions.html#float), [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]]

### theremin.control_events.synth_dials(synth)

Best-effort extraction of a synth’s dial (live parameter) names.

Understands, in order: a `dials`/`_dials` attribute (e.g.
`hum.pyo_util.Synth`), a `_default_dials` attribute (synth functions
decorated with hum’s `add_default_dials` – either a collection of names
or a space-separated string), and finally a wrapped `_synth_func`.
Returns None when the dials cannot be determined.

```pycon
>>> def a_synth_func(freq=440, volume=0.5):
...     pass
>>> a_synth_func._default_dials = 'freq volume'
>>> sorted(synth_dials(a_synth_func))
['freq', 'volume']
>>> synth_dials(object()) is None
True
```

* **Return type:**
  [`frozenset`](https://docs.python.org/3/builtins/stdtypes.html#frozenset)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)


# _autosummary/theremin.display.html.md

# theremin.display

Display utilities for theremin visualization.

### Functions

| [`display_sound_features_on_image`](_autosummary/theremin.display.html.md#theremin.display.display_sound_features_on_image)(img, ...[, ...])   | Display sound features on the image with a semi-transparent background.                |
|-----------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------|
| [`draw_hand_landmarks`](_autosummary/theremin.display.html.md#theremin.display.draw_hand_landmarks)(img, hand_detection, ...)      | Draw hand landmarks on the image.                                                      |
| [`draw_on_screen`](_autosummary/theremin.display.html.md#theremin.display.draw_on_screen)(recognizer, img, hand_detection)    | Draw hand landmarks, wrist lines, and sound features on the image.                     |
| [`draw_wrist_lines`](_autosummary/theremin.display.html.md#theremin.display.draw_wrist_lines)(img, hand_detection, mp_hands)    | Draws vertical and horizontal lines from the edges of the image to the wrist position. |

### theremin.display.display_sound_features_on_image(img, sound_features, `*`, font=0, font_scale=1.0, color=(0, 255, 0), thickness=2, float_format='.2f', x_pos=10, y_pos=30, y_increment=30, bg_color=(150, 150, 150, 128))

Display sound features on the image with a semi-transparent background.

* **Parameters:**
  * **img** (`ndarray`) – The image to draw on
  * **sound_features** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Dictionary of sound features
  * **font** – Font type to use
  * **font_scale** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Size of the font
  * **color** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)]]) – Text color in BGR format
  * **thickness** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Line thickness of text
  * **float_format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Format string for float values
  * **x_pos** – Starting x position for text
  * **y_pos** – Starting y position for text
  * **y_increment** – Vertical space between lines
  * **bg_color** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)]]) – Background color (BGR + alpha) where alpha is 0-255

### theremin.display.draw_hand_landmarks(img, hand_detection, mp_hands, mp_draw)

Draw hand landmarks on the image.

* **Parameters:**
  * **img** – The image to draw on
  * **hand_detection** – MediaPipe hand detection results
  * **mp_hands** – MediaPipe hands module
  * **mp_draw** – MediaPipe drawing utilities
* **Returns:**
  The image with landmarks drawn
* **Return type:**
  img

### theremin.display.draw_on_screen(recognizer, img, hand_detection, sound_features=None, \*, draw_landmarks=True, draw_sound_features=<function display_sound_features_on_image>, draw_frequencies=None)

Draw hand landmarks, wrist lines, and sound features on the image.

* **Parameters:**
  * **recognizer** – HandGestureRecognizer instance
  * **img** (`ndarray`) – The input image
  * **hand_detection** – Hand detection results
  * **sound_features** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Sound parameter values to display
  * **draw_landmarks** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to draw hand landmarks
  * **draw_sound_features** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Function to draw sound features (or None to skip)
  * **draw_frequencies** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Iterable of frequencies to display as scale points on screen
* **Returns:**
  The image with visualizations added
* **Return type:**
  img

### theremin.display.draw_wrist_lines(img, hand_detection, mp_hands)

Draws vertical and horizontal lines from the edges of the image to the wrist position.

* **Parameters:**
  * **img** – The input image.
  * **hand_detection** – The hand detection results.
  * **mp_hands** – MediaPipe hands module
* **Returns:**
  The image with lines drawn.
* **Return type:**
  img


# _autosummary/theremin.framework.html.md

# theremin.framework

Theremin framework core - meshed.slabs based architecture.

This module provides the core framework for building modular signal processing
pipelines using functional composition and automatic parameter wiring.

### Classes

| [`SensorReader`](_autosummary/theremin.framework.html.md#theremin.framework.SensorReader)()                        | Base class for sensor reading functions.                       |
|----------------------------------------------------------------------------------------|----------------------------------------------------------------|
| [`FeatureExtractor`](_autosummary/theremin.framework.html.md#theremin.framework.FeatureExtractor)()                    | Base class for feature extraction functions.                   |
| [`FeatureMapper`](_autosummary/theremin.framework.html.md#theremin.framework.FeatureMapper)()                       | Base class for feature mapping functions (knobs).              |
| [`Synthesizer`](_autosummary/theremin.framework.html.md#theremin.framework.Synthesizer)()                         | Base class for synthesis functions.                            |
| [`Pipeline`](_autosummary/theremin.framework.html.md#theremin.framework.Pipeline)(functions[, name, validate]) | Theremin processing pipeline using meshed DAG for auto-wiring. |
| [`CalibrationStore`](_autosummary/theremin.framework.html.md#theremin.framework.CalibrationStore)([base_path])         | Store for sensor calibration data using dict-like interface.   |
| [`PresetStore`](_autosummary/theremin.framework.html.md#theremin.framework.PresetStore)([base_path])              | Store for pipeline presets and configurations.                 |
| [`StreamPlayer`](_autosummary/theremin.framework.html.md#theremin.framework.StreamPlayer)(feature_file)            | Replay feature streams from JSON for deterministic testing.    |
| [`AudioVerifier`](_autosummary/theremin.framework.html.md#theremin.framework.AudioVerifier)()                       | Verify audio output quality and correctness.                   |

### *class* theremin.framework.AudioVerifier

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Verify audio output quality and correctness.

Provides utilities for testing audio generation:

- Frequency content verification
- Silence detection
- Amplitude checks
- Spectral analysis

### Example

```pycon
>>> verifier = AudioVerifier()
>>> audio = generate_audio(frequency=440, amplitude=0.5)
>>> assert verifier.verify_frequency_content(audio, 44100, 440)
>>> assert verifier.verify_not_silent(audio)
```

#### *static* has_no_nan_or_inf(audio)

Check that audio has no NaN or infinite values.

* **Parameters:**
  **audio** (`ndarray`) – Audio samples
* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)
* **Returns:**
  True if audio is valid

#### *static* measure_rms(audio)

Measure RMS amplitude of audio.

* **Parameters:**
  **audio** (`ndarray`) – Audio samples
* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)
* **Returns:**
  RMS amplitude

#### *static* verify_amplitude_range(audio, min_amp=0.0, max_amp=1.0)

Verify audio amplitude is within expected range.

* **Parameters:**
  * **audio** (`ndarray`) – Audio samples
  * **min_amp** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Minimum expected amplitude
  * **max_amp** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Maximum expected amplitude
* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)
* **Returns:**
  True if amplitude is within range

#### *static* verify_frequency_content(audio, sample_rate, expected_freq, tolerance=10.0)

Check if expected frequency is present in audio.

* **Parameters:**
  * **audio** (`ndarray`) – Audio samples (NumPy array)
  * **sample_rate** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Sample rate in Hz
  * **expected_freq** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Expected frequency in Hz
  * **tolerance** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Tolerance in Hz
* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)
* **Returns:**
  True if expected frequency is present

#### *static* verify_not_silent(audio, min_std=0.01)

Ensure audio has variation (not silent).

* **Parameters:**
  * **audio** (`ndarray`) – Audio samples
  * **min_std** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Minimum standard deviation
* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)
* **Returns:**
  True if audio has variation

### *class* theremin.framework.CalibrationStore(base_path='./data/calibration')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Store for sensor calibration data using dict-like interface.

Uses dol for uniform storage abstraction, but falls back to simple
file-based storage if dol is not available.

### Example

```pycon
>>> store = CalibrationStore('./data/calibration')
>>> store['camera_0'] = {'offset_x': 0.1, 'offset_y': 0.2}
>>> calibration = store['camera_0']
```

#### keys()

Get all sensor names with calibration.

### *class* theremin.framework.FeatureExtractor

Bases: [`ABC`](https://docs.python.org/3/library/abc.html#abc.ABC)

Base class for feature extraction functions.

Feature extractors transform raw sensor data into meaningful features.
They consume dicts from sensors and output dicts with extracted features.

#### *abstractmethod* extract(\*\*kwargs)

Extract features from sensor data.

* **Parameters:**
  **\*\*kwargs** – Sensor data (matched by parameter names)
* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]
* **Returns:**
  Dictionary with extracted features

### *class* theremin.framework.FeatureMapper

Bases: [`ABC`](https://docs.python.org/3/library/abc.html#abc.ABC)

Base class for feature mapping functions (knobs).

Feature mappers transform extracted features into synthesis parameters.
They define the creative mapping between input features and sound.

#### *abstractmethod* map(\*\*kwargs)

Map features to synthesis parameters.

* **Parameters:**
  **\*\*kwargs** – Extracted features (matched by parameter names)
* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]
* **Returns:**
  Dictionary with synthesis parameters

### *class* theremin.framework.Pipeline(functions, name='theremin_pipeline', validate=True)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Theremin processing pipeline using meshed DAG for auto-wiring.

The Pipeline composes sensor reading, feature extraction, feature mapping,
and synthesis into a single callable that automatically wires functions
based on parameter name matching.

### Example

```pycon
>>> from meshed import DAG
>>>
>>> def read_video(device_id: int) -> dict:
>>>     return {'video_frame': frame, 'timestamp': time.time()}
>>>
>>> def extract_hands(video_frame, timestamp) -> dict:
>>>     return {'hand_x': 0.5, 'hand_y': 0.3, 'timestamp': timestamp}
>>>
>>> def map_to_audio(hand_x, hand_y) -> dict:
>>>     return {'frequency': 200 + hand_x * 1800, 'amplitude': 1 - hand_y}
>>>
>>> def synth(frequency, amplitude):
>>>     return generate_audio(frequency, amplitude)
>>>
>>> pipeline = Pipeline([read_video, extract_hands, map_to_audio, synth])
>>> audio = pipeline(device_id=0)
```

#### validate_wiring()

Validate that functions wire together correctly.

* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]
* **Returns:**
  Dictionary with validation results

### *class* theremin.framework.PresetStore(base_path='./data/presets')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Store for pipeline presets and configurations.

### Example

```pycon
>>> store = PresetStore('./data/presets')
>>> store['my_theremin'] = {
>>>     'pipeline': 'theremin',
>>>     'frequency_range': [200, 2000],
>>>     'amplitude_range': [0, 1]
>>> }
>>> preset = store['my_theremin']
```

#### keys()

Get all preset names.

### *class* theremin.framework.SensorReader

Bases: [`ABC`](https://docs.python.org/3/library/abc.html#abc.ABC)

Base class for sensor reading functions.

Sensor readers capture raw input and return dictionaries with sensor data.
All sensor readers should output dicts with descriptive keys.

#### *abstractmethod* read()

Read sensor data.

* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]
* **Returns:**
  Dictionary with sensor data and metadata (e.g., timestamp)

### *class* theremin.framework.StreamPlayer(feature_file)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Replay feature streams from JSON for deterministic testing.

This enables testing audio synthesis without camera/video hardware
by using pre-recorded feature streams.

### Example

```pycon
>>> player = StreamPlayer('test_features.json')
>>> for features in player:
>>>     audio_params = map_features_to_audio(features)
>>>     audio = synthesize(audio_params)
```

### *class* theremin.framework.Synthesizer

Bases: [`ABC`](https://docs.python.org/3/library/abc.html#abc.ABC)

Base class for synthesis functions.

Synthesizers generate audio from synthesis parameters.
They consume parameter dicts and produce audio output.

#### *abstractmethod* synthesize(\*\*kwargs)

Generate audio from parameters.

* **Parameters:**
  **\*\*kwargs** – Synthesis parameters (matched by parameter names)
* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)
* **Returns:**
  Audio data (format depends on synthesizer)

### Modules

| [`base`](_autosummary/theremin.framework.base.html.md#module-theremin.framework.base)       | Base abstractions for theremin framework.                   |
|--------------------------------------------------------------------------------------------|-------------------------------------------------------------|
| [`storage`](_autosummary/theremin.framework.storage.html.md#module-theremin.framework.storage) | Storage abstractions using dol for calibration and presets. |
| [`testing`](_autosummary/theremin.framework.testing.html.md#module-theremin.framework.testing) | Testing utilities for pipeline validation.                  |


# _autosummary/theremin.framework.base.html.md

# theremin.framework.base

Base abstractions for theremin framework.

### Classes

| [`FeatureExtractor`](_autosummary/theremin.framework.base.html.md#theremin.framework.base.FeatureExtractor)()                    | Base class for feature extraction functions.                   |
|----------------------------------------------------------------------------------------|----------------------------------------------------------------|
| [`FeatureMapper`](_autosummary/theremin.framework.base.html.md#theremin.framework.base.FeatureMapper)()                       | Base class for feature mapping functions (knobs).              |
| [`Pipeline`](_autosummary/theremin.framework.base.html.md#theremin.framework.base.Pipeline)(functions[, name, validate]) | Theremin processing pipeline using meshed DAG for auto-wiring. |
| [`SensorReader`](_autosummary/theremin.framework.base.html.md#theremin.framework.base.SensorReader)()                        | Base class for sensor reading functions.                       |
| [`Synthesizer`](_autosummary/theremin.framework.base.html.md#theremin.framework.base.Synthesizer)()                         | Base class for synthesis functions.                            |

### *class* theremin.framework.base.FeatureExtractor

Bases: [`ABC`](https://docs.python.org/3/library/abc.html#abc.ABC)

Base class for feature extraction functions.

Feature extractors transform raw sensor data into meaningful features.
They consume dicts from sensors and output dicts with extracted features.

#### *abstractmethod* extract(\*\*kwargs)

Extract features from sensor data.

* **Parameters:**
  **\*\*kwargs** – Sensor data (matched by parameter names)
* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]
* **Returns:**
  Dictionary with extracted features

### *class* theremin.framework.base.FeatureMapper

Bases: [`ABC`](https://docs.python.org/3/library/abc.html#abc.ABC)

Base class for feature mapping functions (knobs).

Feature mappers transform extracted features into synthesis parameters.
They define the creative mapping between input features and sound.

#### *abstractmethod* map(\*\*kwargs)

Map features to synthesis parameters.

* **Parameters:**
  **\*\*kwargs** – Extracted features (matched by parameter names)
* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]
* **Returns:**
  Dictionary with synthesis parameters

### *class* theremin.framework.base.Pipeline(functions, name='theremin_pipeline', validate=True)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Theremin processing pipeline using meshed DAG for auto-wiring.

The Pipeline composes sensor reading, feature extraction, feature mapping,
and synthesis into a single callable that automatically wires functions
based on parameter name matching.

### Example

```pycon
>>> from meshed import DAG
>>>
>>> def read_video(device_id: int) -> dict:
>>>     return {'video_frame': frame, 'timestamp': time.time()}
>>>
>>> def extract_hands(video_frame, timestamp) -> dict:
>>>     return {'hand_x': 0.5, 'hand_y': 0.3, 'timestamp': timestamp}
>>>
>>> def map_to_audio(hand_x, hand_y) -> dict:
>>>     return {'frequency': 200 + hand_x * 1800, 'amplitude': 1 - hand_y}
>>>
>>> def synth(frequency, amplitude):
>>>     return generate_audio(frequency, amplitude)
>>>
>>> pipeline = Pipeline([read_video, extract_hands, map_to_audio, synth])
>>> audio = pipeline(device_id=0)
```

#### validate_wiring()

Validate that functions wire together correctly.

* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]
* **Returns:**
  Dictionary with validation results

### *class* theremin.framework.base.SensorReader

Bases: [`ABC`](https://docs.python.org/3/library/abc.html#abc.ABC)

Base class for sensor reading functions.

Sensor readers capture raw input and return dictionaries with sensor data.
All sensor readers should output dicts with descriptive keys.

#### *abstractmethod* read()

Read sensor data.

* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]
* **Returns:**
  Dictionary with sensor data and metadata (e.g., timestamp)

### *class* theremin.framework.base.Synthesizer

Bases: [`ABC`](https://docs.python.org/3/library/abc.html#abc.ABC)

Base class for synthesis functions.

Synthesizers generate audio from synthesis parameters.
They consume parameter dicts and produce audio output.

#### *abstractmethod* synthesize(\*\*kwargs)

Generate audio from parameters.

* **Parameters:**
  **\*\*kwargs** – Synthesis parameters (matched by parameter names)
* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)
* **Returns:**
  Audio data (format depends on synthesizer)


# _autosummary/theremin.framework.storage.html.md

# theremin.framework.storage

Storage abstractions using dol for calibration and presets.

### Classes

| [`CalibrationStore`](_autosummary/theremin.framework.storage.html.md#theremin.framework.storage.CalibrationStore)([base_path])   | Store for sensor calibration data using dict-like interface.   |
|----------------------------------------------------------------------------------|----------------------------------------------------------------|
| [`PresetStore`](_autosummary/theremin.framework.storage.html.md#theremin.framework.storage.PresetStore)([base_path])        | Store for pipeline presets and configurations.                 |

### *class* theremin.framework.storage.CalibrationStore(base_path='./data/calibration')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Store for sensor calibration data using dict-like interface.

Uses dol for uniform storage abstraction, but falls back to simple
file-based storage if dol is not available.

### Example

```pycon
>>> store = CalibrationStore('./data/calibration')
>>> store['camera_0'] = {'offset_x': 0.1, 'offset_y': 0.2}
>>> calibration = store['camera_0']
```

#### keys()

Get all sensor names with calibration.

### *class* theremin.framework.storage.PresetStore(base_path='./data/presets')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Store for pipeline presets and configurations.

### Example

```pycon
>>> store = PresetStore('./data/presets')
>>> store['my_theremin'] = {
>>>     'pipeline': 'theremin',
>>>     'frequency_range': [200, 2000],
>>>     'amplitude_range': [0, 1]
>>> }
>>> preset = store['my_theremin']
```

#### keys()

Get all preset names.


# _autosummary/theremin.framework.testing.html.md

# theremin.framework.testing

Testing utilities for pipeline validation.

### Classes

| [`AudioVerifier`](_autosummary/theremin.framework.testing.html.md#theremin.framework.testing.AudioVerifier)()            | Verify audio output quality and correctness.                |
|-----------------------------------------------------------------------------|-------------------------------------------------------------|
| [`StreamPlayer`](_autosummary/theremin.framework.testing.html.md#theremin.framework.testing.StreamPlayer)(feature_file) | Replay feature streams from JSON for deterministic testing. |

### *class* theremin.framework.testing.AudioVerifier

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Verify audio output quality and correctness.

Provides utilities for testing audio generation:

- Frequency content verification
- Silence detection
- Amplitude checks
- Spectral analysis

### Example

```pycon
>>> verifier = AudioVerifier()
>>> audio = generate_audio(frequency=440, amplitude=0.5)
>>> assert verifier.verify_frequency_content(audio, 44100, 440)
>>> assert verifier.verify_not_silent(audio)
```

#### *static* has_no_nan_or_inf(audio)

Check that audio has no NaN or infinite values.

* **Parameters:**
  **audio** (`ndarray`) – Audio samples
* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)
* **Returns:**
  True if audio is valid

#### *static* measure_rms(audio)

Measure RMS amplitude of audio.

* **Parameters:**
  **audio** (`ndarray`) – Audio samples
* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)
* **Returns:**
  RMS amplitude

#### *static* verify_amplitude_range(audio, min_amp=0.0, max_amp=1.0)

Verify audio amplitude is within expected range.

* **Parameters:**
  * **audio** (`ndarray`) – Audio samples
  * **min_amp** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Minimum expected amplitude
  * **max_amp** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Maximum expected amplitude
* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)
* **Returns:**
  True if amplitude is within range

#### *static* verify_frequency_content(audio, sample_rate, expected_freq, tolerance=10.0)

Check if expected frequency is present in audio.

* **Parameters:**
  * **audio** (`ndarray`) – Audio samples (NumPy array)
  * **sample_rate** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Sample rate in Hz
  * **expected_freq** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Expected frequency in Hz
  * **tolerance** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Tolerance in Hz
* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)
* **Returns:**
  True if expected frequency is present

#### *static* verify_not_silent(audio, min_std=0.01)

Ensure audio has variation (not silent).

* **Parameters:**
  * **audio** (`ndarray`) – Audio samples
  * **min_std** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Minimum standard deviation
* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)
* **Returns:**
  True if audio has variation

### *class* theremin.framework.testing.StreamPlayer(feature_file)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Replay feature streams from JSON for deterministic testing.

This enables testing audio synthesis without camera/video hardware
by using pre-recorded feature streams.

### Example

```pycon
>>> player = StreamPlayer('test_features.json')
>>> for features in player:
>>>     audio_params = map_features_to_audio(features)
>>>     audio = synthesize(audio_params)
```


# _autosummary/theremin.main.html.md

# theremin.main

Command-line interface for the theremin application.

This script provides a CLI wrapper around the run_theremin function, allowing all
parameters to be controlled via command-line arguments.

### Examples

# Run with default settings (theremin_knobs + theremin_synth)
theremin

# List what is available for any of –pipeline/–synth/–knobs/–video-features/–scale
# by passing the flag with no value
theremin –synth

### Run with two-hand knobs and two-voice synth

theremin –knobs two_hand_freq_and_volume_knobs –synth two_voice_synth_func

### Enable logging of extracted video features

theremin –log-video-features

### Save recording to a custom file

theremin –record-to-file my_performance.wav

### Run with chorused sine synth

theremin –synth chorused_sine_synth –window-name “Chorused Sine Theremin”

### Functions

| [`dispatched_theremin_cli`](_autosummary/theremin.main.html.md#theremin.main.dispatched_theremin_cli)()   | Run the theremin CLI, exiting with the code the command line produced.   |
|------------------------------------------------------------------------------|--------------------------------------------------------------------------|

### theremin.main.dispatched_theremin_cli()

Run the theremin CLI, exiting with the code the command line produced.

`cw.dispatch` *returns* the exit code where `argh.dispatch_command` raised
`SystemExit` itself, so the `raise` here is what keeps a usage error exiting 2
instead of 0.


# _autosummary/theremin.script_utils.html.md

# theremin.script_utils

Utility functions for running the theremin scripts.

This module focuses on fast CLI startup by deferring all heavy imports (cv2, mediapipe,
pyo, theremin.audio, etc.) until they are actually needed (lazy import pattern).
Only lightweight stdlib / small packages are imported at module import time so
`theremin -h` remains responsive.

### Functions

| [`keyboard_feature_vector`](_autosummary/theremin.script_utils.html.md#theremin.script_utils.keyboard_feature_vector)(key_code)                 | Convert a raw key code into a small feature dict; raise if it's a break key.   |
|----------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------|
| [`list_components`](_autosummary/theremin.script_utils.html.md#theremin.script_utils.list_components)(param_value, ...[, ...])          | If the user passed the literal string 'list', print available component names. |
| [`print_json_if_possible`](_autosummary/theremin.script_utils.html.md#theremin.script_utils.print_json_if_possible)(x)                         | Print object as JSON if serializable; fall back to raw `repr`; add blank line. |
| [`print_plus_newline`](_autosummary/theremin.script_utils.html.md#theremin.script_utils.print_plus_newline)(x)                             | Print value plus an extra blank line (simple pretty printing helper).          |
| [`read_camera`](_autosummary/theremin.script_utils.html.md#theremin.script_utils.read_camera)(cap)                                  | Read and horizontally flip a camera frame; raise on failure.                   |
| [`read_keyboard`](_autosummary/theremin.script_utils.html.md#theremin.script_utils.read_keyboard)([wait_time])                        | Return last key code (or -1) using cv2.waitKey, importing cv2 lazily.          |
| [`run_theremin`](_autosummary/theremin.script_utils.html.md#theremin.script_utils.run_theremin)(\*[, video_features, pipeline, ...]) | Run the realtime theremin loop.                                                |
| [`theremin_cli`](_autosummary/theremin.script_utils.html.md#theremin.script_utils.theremin_cli)([pipeline, video_features, ...])     | Run the theremin: map video/keyboard input to synthesized audio.               |

### Exceptions

| [`CameraReadError`](_autosummary/theremin.script_utils.html.md#theremin.script_utils.CameraReadError)     | Raised when a frame cannot be read from the camera.                        |
|----------------------------------------------------------------------|----------------------------------------------------------------------------|
| [`KeyboardBreakSignal`](_autosummary/theremin.script_utils.html.md#theremin.script_utils.KeyboardBreakSignal) | Raised internally to break the main loop when a designated key is pressed. |

### *exception* theremin.script_utils.CameraReadError

Bases: [`Exception`](https://docs.python.org/3/builtins/exceptions.html#Exception)

Raised when a frame cannot be read from the camera.

### *exception* theremin.script_utils.KeyboardBreakSignal

Bases: [`Exception`](https://docs.python.org/3/builtins/exceptions.html#Exception)

Raised internally to break the main loop when a designated key is pressed.

### theremin.script_utils.keyboard_feature_vector(key_code)

Convert a raw key code into a small feature dict; raise if it’s a break key.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### theremin.script_utils.list_components(param_value, components_dict, description, component_describer=<class 'i2.signatures.Sig'>)

If the user passed the literal string ‘list’, print available component names.

Returns True if listing was performed so caller can early-return.

### theremin.script_utils.print_json_if_possible(x)

Print object as JSON if serializable; fall back to raw `repr`; add blank line.

### theremin.script_utils.print_plus_newline(x)

Print value plus an extra blank line (simple pretty printing helper).

### theremin.script_utils.read_camera(cap)

Read and horizontally flip a camera frame; raise on failure.

### theremin.script_utils.read_keyboard(wait_time=5)

Return last key code (or -1) using cv2.waitKey, importing cv2 lazily.

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### theremin.script_utils.run_theremin(`*`, video_features='many_video_features', pipeline=None, knobs=None, synth=None, log_video_features=None, log_knobs=None, record_to_file='theremin_recording.wav', window_name='Hand Gesture Recognition with Theremin', draw_on_screen=None, only_keep_new_freqs=True, freq_trans_override='_\_USE_DEFAULT_\_')

Run the realtime theremin loop.

Lazy-loads heavy dependencies (cv2, mediapipe, pyo, pipelines) only if actually
executing the loop (i.e. not when just requesting CLI help). Handles:

> - Resolving named registry entries (video features, knobs/pipelines, synth)
> - Video capture + hand feature extraction
> - Mapping features to audio parameters (knobs)
> - Optional logging & drawing
> - Synth control & (optionally) recording, filtering unchanged freqs

### theremin.script_utils.theremin_cli(pipeline='theremin', video_features='many_video_features', knobs='theremin_knobs', synth='theremin_synth', log_video_features=False, log_knobs=False, record_to_file='theremin_recording.wav', no_recording=False, window_name='Theremin with Hand Tracking', scale=None)

Run the theremin: map video/keyboard input to synthesized audio.

Architecture Overview:

Input: Video/Keyboard
: <br/>
  <br/>
  v

> <br/>

> v
> <br/>

> v
> <br/>

> v
> > <br/>

> > v

> [Audio Output + Recording]

#### NOTE
–pipeline combines steps 2-4 in pre-configured packages

> (e.g. “theremin”, “two_voice”, “simple_sine”)

* **Parameters:**
  * **pipeline** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Pre-configured pipeline name or ‘list’ to show available
  * **video_features** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Feature extraction function or ‘list’ to show available
  * **knobs** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Audio parameter mapping function or ‘list’ to show available
  * **synth** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Synthesizer function or ‘list’ to show available
  * **log_video_features** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Enable logging of extracted video features
  * **log_knobs** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Enable logging of audio parameters
  * **record_to_file** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Filename for audio recording (default: theremin_recording.wav)
  * **no_recording** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Disable audio recording
  * **window_name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Title for the video display window
  * **scale** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Musical scale for frequency snapping or ‘list’ to show available scales


# _autosummary/theremin.util.html.md

# theremin.util

Utils for theremin.

### Functions

| [`annotate_with`](_autosummary/theremin.util.html.md#theremin.util.annotate_with)(annotation_type)               | Decorator to annotate a function with a specified type and store the annotation in the correct scope's `__annotations__` dictionary.   |
|-----------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------|
| [`current_time_string_with_milliseconds`](_autosummary/theremin.util.html.md#theremin.util.current_time_string_with_milliseconds)()      | Get the current time with milliseconds, as a string.                                                                                   |
| [`ensure_plain_types`](_autosummary/theremin.util.html.md#theremin.util.ensure_plain_types)(obj)                      | Recursively convert numpy numbers/arrays in common containers to builtin types.                                                        |
| [`format_dict_values`](_autosummary/theremin.util.html.md#theremin.util.format_dict_values)(input_dict[, max_digits]) | Formats all numerical values in a dictionary to strings with a specified number of significant digits.                                 |
| `format_float`(value[, ndigits])                                                              |                                                                                                                                        |
| [`format_label_xyz`](_autosummary/theremin.util.html.md#theremin.util.format_label_xyz)(label, x, y, z, \*[, ...])  | Format the label and coordinates with customizable widths.                                                                             |
| [`format_milliseconds_time`](_autosummary/theremin.util.html.md#theremin.util.format_milliseconds_time)(timestamp)          | Format milliseconds as a string.                                                                                                       |
| [`json_lines`](_autosummary/theremin.util.html.md#theremin.util.json_lines)(string_or_path_to_string)         | Parse a file or string containing JSON-like dictionaries on each line.                                                                 |
| [`obfuscate_args`](_autosummary/theremin.util.html.md#theremin.util.obfuscate_args)(func, keep_args)              | Creates a new function with only the specified arguments, with other arguments fixed to their defaults.                                |
| [`return_none`](_autosummary/theremin.util.html.md#theremin.util.return_none)(\*args, \*\*kwargs)              | An empty function that returns None no matter the arguments.                                                                           |
| [`to_builtin_number`](_autosummary/theremin.util.html.md#theremin.util.to_builtin_number)(x)                         | Convert numpy numeric scalars to builtin numbers; leave others unchanged.                                                              |

### Classes

| [`AllZerosDict`](_autosummary/theremin.util.html.md#theremin.util.AllZerosDict)(\*args, \*\*kwargs)   | A dict that only returns 0.0 for all keys.   |
|-------------------------------------------------------------------------------------|----------------------------------------------|
| `HandLandmarkIndex`()                                                               |                                              |

### *class* theremin.util.AllZerosDict(\*args, \*\*kwargs)

Bases: [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

A dict that only returns 0.0 for all keys.

```pycon
>>> all_zeros_dict = AllZerosDict()
>>> all_zeros_dict['anything']
0.0
```

### theremin.util.annotate_with(annotation_type)

Decorator to annotate a function with a specified type and store the annotation
in the correct scope’s `__annotations__` dictionary.

* **Parameters:**
  **annotation_type** (*Any*) – The type to annotate the function with.
* **Returns:**
  The original function with the annotation added.
* **Return type:**
  function

### Examples

```pycon
>>> @annotate_with('int')
... def global_func():
...     pass
...
>>> global_func()
>>> __annotations__['global_func']
'int'
```

### theremin.util.current_time_string_with_milliseconds()

Get the current time with milliseconds, as a string.

### theremin.util.ensure_plain_types(obj)

Recursively convert numpy numbers/arrays in common containers to builtin types.

Supports dicts, lists, tuples, sets; leaves other types unchanged.

* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

### theremin.util.format_dict_values(input_dict, max_digits=8)

Formats all numerical values in a dictionary to strings with a specified number of significant digits.

* **Parameters:**
  * **input_dict** ([*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)) – The dictionary whose numerical values will be formatted.
  * **max_digits** ([*int*](https://docs.python.org/3/builtins/functions.html#int)) – The maximum number of significant digits to use in the formatting.
* **Returns:**
  A new dictionary with the same keys as input_dict, but with numerical values replaced by formatted strings.
* **Return type:**
  [*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)

### Example

```pycon
>>> original_dict = {'a': 123456789, 'b': 1234.56789, 'c': 12.345789, 'd': 0.0012345789}
>>> format_dict_values(original_dict, 5)
{'a': '1.2346e+08', 'b': '1234.6', 'c': '12.346', 'd': '0.0012346'}
```

#### NOTE
Non-numeric values are left unchanged.

### theremin.util.format_label_xyz(label, x, y, z, `*`, label_width=15, coord_width=8)

Format the label and coordinates with customizable widths.

* **Parameters:**
  * **label** ([*str*](https://docs.python.org/3/builtins/stdtypes.html#str)) – The label for the coordinates (e.g., “Right Wrist:”).
  * **x** ([*float*](https://docs.python.org/3/builtins/functions.html#float)) – The coordinates to format.
  * **y** ([*float*](https://docs.python.org/3/builtins/functions.html#float)) – The coordinates to format.
  * **z** ([*float*](https://docs.python.org/3/builtins/functions.html#float)) – The coordinates to format.
  * **label_width** ([*int*](https://docs.python.org/3/builtins/functions.html#int)) – The width of the label field.
  * **coord_width** ([*int*](https://docs.python.org/3/builtins/functions.html#int)) – The width of the coordinate fields.
* **Returns:**
  The formatted string.
* **Return type:**
  [*str*](https://docs.python.org/3/builtins/stdtypes.html#str)

```pycon
>>> format_label_xyz('Right Wrist:', 1.2, 3.4, 5.6)
'Right Wrist:    x=     1.2 y=     3.4 z=     5.6'
>>> format_label_xyz('Right Wrist:', 1.2, 3.4, 5.6, label_width=10, coord_width=4)
'Right Wrist: x= 1.2 y= 3.4 z= 5.6'
```

### theremin.util.format_milliseconds_time(timestamp)

Format milliseconds as a string.

### theremin.util.json_lines(string_or_path_to_string)

Parse a file or string containing JSON-like dictionaries on each line.
Yields only the lines that can be deserialized to dictionaries.

* **Parameters:**
  **string_or_path_to_string** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)) – A file path or the content as a string
* **Yields:**
  *dict* – Each successfully parsed dictionary
* **Return type:**
  [*Iterator*](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterator)[[*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)[[*str*](https://docs.python.org/3/builtins/stdtypes.html#str), [*Any*](https://docs.python.org/3/library/typing.html#typing.Any)]]

### theremin.util.obfuscate_args(func, keep_args)

Creates a new function with only the specified arguments,
with other arguments fixed to their defaults.

### theremin.util.return_none(\*args, \*\*kwargs)

An empty function that returns None no matter the arguments.
Often used as a “do nothing” general callback function.

### theremin.util.to_builtin_number(x)

Convert numpy numeric scalars to builtin numbers; leave others unchanged.

- numpy floating -> float
- numpy integer -> int
- python numbers.Number -> unchanged
- numpy arrays -> x.tolist() if 0-d array then recurse to scalar
- other types -> unchanged

* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)


# _autosummary/theremin.video_features.html.md

# theremin.video_features

Hand gesture recognition and feature extraction for theremin.

### Functions

| [`calculate_angle`](_autosummary/theremin.video_features.html.md#theremin.video_features.calculate_angle)(p1, p2, p3)                      | Calculate the angle between three points (p2 is the vertex).            |
|---------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------|
| [`calculate_euclidean_distance`](_autosummary/theremin.video_features.html.md#theremin.video_features.calculate_euclidean_distance)(point1, point2)     | Calculate the Euclidean distance between two 3D points.                 |
| [`many_single_hand_features`](_autosummary/theremin.video_features.html.md#theremin.video_features.many_single_hand_features)(hand_landmarks[, ...]) | Extracts multiple hand features from a MediaPipe hand_landmarks object. |
| [`many_video_features`](_autosummary/theremin.video_features.html.md#theremin.video_features.many_video_features)(hand_detection[, ...])       | Calls many_single_hand_features for each hand in the detection.         |

### Classes

| [`HandGestureRecognizer`](_autosummary/theremin.video_features.html.md#theremin.video_features.HandGestureRecognizer)([mode, max_hands, ...])   | A class to detect hand gestures using MediaPipe's GestureRecognizer.   |
|--------------------------------------------------------------------------------------------------|------------------------------------------------------------------------|

### *class* theremin.video_features.HandGestureRecognizer(mode=False, `*`, max_hands=2, detection_con=0.5, track_con=0.5, gesture_recognizer_path='/home/runner/work/theremin/theremin/theremin/data/gesture_recognizer.task')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A class to detect hand gestures using MediaPipe’s GestureRecognizer.

#### mode

Mode for the hand detection.

* **Type:**
  [*bool*](https://docs.python.org/3/builtins/functions.html#bool)

#### max_hands

Maximum number of hands to detect.

* **Type:**
  [*int*](https://docs.python.org/3/builtins/functions.html#int)

#### detection_con

Minimum detection confidence threshold.

* **Type:**
  [*float*](https://docs.python.org/3/builtins/functions.html#float)

#### track_con

Minimum tracking confidence threshold.

* **Type:**
  [*float*](https://docs.python.org/3/builtins/functions.html#float)

#### find_hands(img)

Detects hands in the provided image.

* **Parameters:**
  **img** – The input image.
* **Returns:**
  The hand detection results

### theremin.video_features.calculate_angle(p1, p2, p3)

Calculate the angle between three points (p2 is the vertex).

### theremin.video_features.calculate_euclidean_distance(point1, point2)

Calculate the Euclidean distance between two 3D points.

### theremin.video_features.many_single_hand_features(hand_landmarks, include=frozenset({'finger_directions', 'gesture', 'gesture_score', 'handedness', 'index_finger_extension_angle1', 'index_finger_extension_angle2', 'is_pinching', 'openness', 'palm_center', 'palm_normal', 'thumb_index_distance', 'wrist_position'}), exclude=())

Extracts multiple hand features from a MediaPipe hand_landmarks object.

* **Parameters:**
  * **hand_landmarks** – MediaPipe hand landmarks
  * **include** – Set of features to include
  * **exclude** – Set of features to exclude
* **Returns:**
  Dictionary of extracted features
* **Return type:**
  [*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)

### theremin.video_features.many_video_features(hand_detection, include=frozenset({'finger_directions', 'gesture', 'gesture_score', 'handedness', 'index_finger_extension_angle1', 'index_finger_extension_angle2', 'is_pinching', 'openness', 'palm_center', 'palm_normal', 'thumb_index_distance', 'wrist_position'}), exclude=())

Calls many_single_hand_features for each hand in the detection.
Returns a dictionary corresponding to the many_single_hand_features output,
but with `l_` and `r_` prefixes for left and right hands.

* **Parameters:**
  * **hand_detection** – MediaPipe hand detection results
  * **include** – Set of features to include
  * **exclude** – Set of features to exclude
* **Returns:**
  Dictionary of extracted features with hand prefixes
* **Return type:**
  [*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-22 04:51 UTC** from commit f8335e7 on branch main, for **theremin 0.0.8** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.8) is behind the latest release on PyPI (0.0.9): `pip install theremin` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | f8335e7557b295df65ad1bd48f41eb85fe1e764b |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/theremin   |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/theremin                                                           |
| Run          | 50975260120                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | f8335e7557b295df65ad1bd48f41eb85fe1e764b (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.26  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                           |
|---------------|---------------------------|
| theme         | auto (Sphinx theme furo)  |
| accent        | #0e6a27                   |
| api_generator | autosummary               |
| ignore        | tests/, scrap/, examples/ |
| agent_outputs | true                      |
| aggregates    | md                        |
| ai_artifacts  | true                      |

## Package on PyPI

Latest release: 0.0.9, newer than the documented version (0.0.8).

## Reproduce

```bash
git clone https://github.com/thorwhalen/theremin && cd theremin
git checkout f8335e7557b295df65ad1bd48f41eb85fe1e764b
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).



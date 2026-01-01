import numpy as np
import simpleaudio as sa


def play_beep(frequency=440, duration=1.0, sample_rate=44100):
    """
    Play a beep sound.

    Args:
    frequency (int): Frequency of the beep in Hz (default 440 Hz).
    duration (float): Duration of the beep in seconds (default 1.0 seconds).
    sample_rate (int): Samples per second (default 44100 Hz).
    """
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    tone = 0.5 * np.sin(2 * np.pi * frequency * t)
    audio = (tone * 32767).astype(np.int16)
    play_obj = sa.play_buffer(audio, 1, 2, sample_rate)
    play_obj.wait_done()

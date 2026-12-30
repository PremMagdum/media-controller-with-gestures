"""
Read and set the Windows master volume (used by the volume dial).

pycaw talks to Windows' audio system ("Core Audio") through COM, Windows'
way of letting programs call each other. We only need two things from it:
read the master volume and set it, as a number from 0.0 (mute) to 1.0 (max).

SystemVolume  the real thing: changes what you hear.
FakeVolume    same methods, but only remembers the value: for --dry-run and tests.
"""


class SystemVolume:
    """The Windows master volume, as a scalar from 0.0 to 1.0 (same as the taskbar slider / 100)."""

    def __init__(self) -> None:
        from pycaw.pycaw import AudioUtilities  # imported here: Windows-only package

        self._endpoint = AudioUtilities.GetSpeakers().EndpointVolume

    def get(self) -> float:
        return float(self._endpoint.GetMasterVolumeLevelScalar())

    def set(self, level: float) -> None:
        """Set the volume. Values outside 0-1 are clamped (never an error)."""
        level = min(1.0, max(0.0, level))
        self._endpoint.SetMasterVolumeLevelScalar(level, None)  # None = no event context


class FakeVolume:
    """Pretends to be SystemVolume: remembers the level and counts how often it was set."""

    def __init__(self, level: float = 0.5) -> None:
        self.level = level
        self.set_calls = 0  # how many times set() was called (each one is a real system call when live)

    def get(self) -> float:
        return self.level

    def set(self, level: float) -> None:
        self.level = min(1.0, max(0.0, level))
        self.set_calls += 1

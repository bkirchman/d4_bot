from d4_bot.state import GameState


class WhisperCompletion:
    def __init__(self, confirm_reads: int) -> None:
        if type(confirm_reads) is not int or confirm_reads < 1:
            raise ValueError("confirm_reads must be a positive integer")
        self.confirm_reads = confirm_reads
        self.reads = 0
        self.last_frame_id: int | None = None

    def update(self, state: GameState) -> bool:
        frame_id = state.whisper_silenced_frame_id
        if state.whisper_silenced is not None and frame_id is not None and (
            self.last_frame_id is None or frame_id > self.last_frame_id
        ):
            self.last_frame_id = frame_id
            self.reads = self.reads + 1 if state.whisper_silenced else 0
        return self.reads >= self.confirm_reads

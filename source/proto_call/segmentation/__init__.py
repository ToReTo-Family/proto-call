"""Инструмент для разделения общего аудио потока на чанки с помощью VAD."""
def main() -> None:
    from .cli import main as cli_main
    cli_main()

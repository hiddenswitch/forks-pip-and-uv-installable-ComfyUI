

def run_conversion(convert, description):
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("source", type=Path)
    parser.add_argument("--destination", type=Path, default=Path("models/audio_encoders"))
    args = parser.parse_args()
    convert(args.source, args.destination)

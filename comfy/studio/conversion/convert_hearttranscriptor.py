"""Package a pinned HeartMuLa/HeartTranscriptor-oss snapshot for offline recognition."""


from safetensors.torch import load_file, save_file
from .convert_stem_fission import verify


def convert(source, destination):
    weights = source / "model.safetensors"
    tokenizer = source / "tokenizer.json"
    config = source / "generation_config.json"
    verify(weights, "9e09145b687c26330da96ad2d7ca1fe542d46247700a43a3156b924a6b6e6a07")
    verify(tokenizer, "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566")
    verify(config, "4b7ebbbe7a99573c12749a53e5d119e56a4110d6c44c4336ce33d1fd405ca846")
    destination.mkdir(parents=True, exist_ok=True)
    save_file(
        {k.removeprefix("model."): v for k, v in load_file(weights).items()},
        destination / "hearttranscriptor.safetensors",
        metadata={
            "hearttranscriptor": "oss",
            "tokenizer": tokenizer.read_text(encoding="utf8"),
            "generation": config.read_text(encoding="utf8"),
        },
    )


if __name__ == "__main__":
    from . import run_conversion

    run_conversion(convert, __doc__)

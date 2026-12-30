"""Source manifests for the built-in audio checkpoint converters."""

from functools import partial

from ...model_downloader_types import ConvertedFile, HuggingFile, UrlFile

_BIGVGAN_V2_44KHZ_128BAND_512X = partial(
    HuggingFile, "nvidia/bigvgan_v2_44khz_128band_512x", revision="95a9d1dcb12906c03edd938d77b9333d6ded7dfb"
)
_CAMPPLUS = partial(HuggingFile, "funasr/campplus", revision="4fabf087b172c8d3c2e461a824025321bfab0240")
_DEFORMER = partial(HuggingFile, "facebook/DeFormer", revision="5e8783ca563f997dc697bc10c0241a1e42d63ee7")
_HEARTCODEC_OSS_20260123 = partial(
    HuggingFile, "HeartMuLa/HeartCodec-oss-20260123", revision="58ec14fd02a123316e4fdaa9fe49fa7a902d1a6f"
)
_HEARTMULA_OSS_3B_HAPPY_NEW_YEAR = partial(
    HuggingFile, "HeartMuLa/HeartMuLa-oss-3B-happy-new-year", revision="0fb70412833981ee706a7254c18c538f9b2dc150"
)
_HEARTTRANSCRIPTOR_OSS = partial(
    HuggingFile, "HeartMuLa/HeartTranscriptor-oss", revision="938790159503acdc0d13f040fa38df84bb7d0d91"
)
_MAGENTA_REALTIME_3 = partial(
    HuggingFile, "google/magenta-realtime-3", revision="d432ee581d834114ee99e1b11cca1b1d91f5b61b"
)
_MOSS_MUSIC_8B_INSTRUCT = partial(
    HuggingFile, "OpenMOSS-Team/MOSS-Music-8B-Instruct", revision="bf0bacb6ef934296b3cea5d0dd36b2dfbf719c3a"
)
_MOSS_SOUNDEFFECT_V2_0 = partial(
    HuggingFile, "OpenMOSS-Team/MOSS-SoundEffect-v2.0", revision="517659da401f2702565ddafda9379efc7ccfc6ab"
)
_MULACOVER = partial(HuggingFile, "HeartMuLa/MuLaCover", revision="0f36fb401ac0c7f40412d7b423fc4dc2684d6cf3")
_QWEN3_EMBEDDING_0_6B = partial(
    HuggingFile, "Qwen/Qwen3-Embedding-0.6B", revision="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
)
_SOULX_SINGER = partial(HuggingFile, "Soul-AILab/SoulX-Singer", revision="6a2191717ed90cc1e33e10a34f40b4f4952261a0")
_SOULX_SINGER_PREPROCESS = partial(
    HuggingFile, "Soul-AILab/SoulX-Singer-Preprocess", revision="83dc50289d22a81b1e9998f5b9e111aef7c1fdcd"
)
_STEM_FISSION = partial(HuggingFile, "facebook/stem-fission", revision="ae009a93ae9a4eeecc05568b55ce9f13056ca335")
_T5_BASE = partial(HuggingFile, "google-t5/t5-base", revision="a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1")
_WHISPER_SMALL = partial(HuggingFile, "openai/whisper-small", revision="973afd24965f72e36ca33b3055d56a652f456b4d")

MELBAND_FP16 = HuggingFile(
    "Kijai/MelBandRoFormer_comfy",
    "MelBandRoformer_fp16.safetensors",
    revision="7dc5fa7824f1f3089a5c4b130d767004ccc1ed12",
    size=456479072,
    alternate_filenames=("MelRoFormer/MelBandRoformer_fp16.safetensors", "MelBandRoFormer/MelBandRoformer_fp16.safetensors"),
)

AUDIO_MODELS = (
    ConvertedFile(
        "stem-fission-v1-Large.safetensors",
        "stem_fission",
        (
            _STEM_FISSION("stem-fission-v1-Large-bass-ebeedc44.pt", size=259293690),
            _STEM_FISSION("stem-fission-v1-Large-drums-d6cba0a7.pt", size=259293975),
            _STEM_FISSION("stem-fission-v1-Large-encoder-8045edcd.pt", size=3358700595),
            _STEM_FISSION("stem-fission-v1-Large-vocals-9b7b98a7.pt", size=259305076),
        ),
    ),
    ConvertedFile(
        "stem-fission-v1-Small.safetensors",
        "stem_fission",
        (
            _STEM_FISSION("stem-fission-v1-Small-encoder-da2aaa09.pt", size=1612655987),
            _STEM_FISSION("stem-fission-v1-Small-separator-967e9642.pt", size=161745483),
        ),
    ),
    ConvertedFile(
        "stem-fission-dereverb-v1-Large.safetensors",
        "stem_fission",
        (
            _STEM_FISSION("stem-fission-dereverb-v1-Large-encoder-1b0c2502.pt", size=3358700595),
            _STEM_FISSION("stem-fission-dereverb-v1-Large-separator-c089cc9b.pt", size=275979659),
        ),
    ),
    ConvertedFile(
        "deformer_s.safetensors",
        "stem_fission",
        (_DEFORMER("deformer_s.pt", size=184163829),),
    ),
    ConvertedFile(
        "deformer_m.safetensors",
        "stem_fission",
        (_DEFORMER("deformer_m.pt", size=610106807),),
    ),
    ConvertedFile(
        "deformer_paper.safetensors",
        "stem_fission",
        (_DEFORMER("deformer_paper.pt", size=623316505),),
    ),
    ConvertedFile(
        "deformer_paper_adv.safetensors",
        "stem_fission",
        (_DEFORMER("deformer_paper_adv.pt", size=623319872),),
    ),
    ConvertedFile(
        "htdemucs.safetensors",
        "stem_fission",
        (UrlFile("https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th"),),
    ),
    ConvertedFile(
        "htdemucs_ft.safetensors",
        "stem_fission",
        (
            UrlFile("https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/f7e0c4bc-ba3fe64a.th"),
            UrlFile("https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/d12395a8-e57c48e6.th"),
            UrlFile("https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/92cfc3b6-ef3bcb9c.th"),
            UrlFile("https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/04573f0d-f3cf25b2.th"),
        ),
    ),
    ConvertedFile(
        "htdemucs_6s.safetensors",
        "stem_fission",
        (UrlFile("https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/5c90dfd2-34c22ccb.th"),),
    ),
    ConvertedFile(
        "roformer_bs_317.safetensors",
        "stem_fission",
        (
            UrlFile(
                "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt"
            ),
        ),
    ),
    ConvertedFile(
        "roformer_karaoke.safetensors",
        "stem_fission",
        (
            HuggingFile(
                "becruily/mel-band-roformer-karaoke",
                "mel_band_roformer_karaoke_becruily.ckpt",
                revision="e72a04155780f42da902736369f19bfded189fe8",
                size=1719139254,
            ),
        ),
    ),
    ConvertedFile(
        "roformer_instrumental.safetensors",
        "stem_fission",
        (
            HuggingFile(
                "becruily/mel-band-roformer-instrumental",
                "mel_band_roformer_instrumental_becruily.ckpt",
                revision="3d8243b43c3174b1307e750c0ecbe2037b26784d",
                size=913106900,
            ),
        ),
    ),
    ConvertedFile(
        "roformer_dereverb.safetensors",
        "stem_fission",
        (
            HuggingFile(
                "anvuew/dereverb_mel_band_roformer",
                "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
                revision="cef05ad2b5b3145ea5c149d3ad5d1f8439b34d06",
                size=913107578,
            ),
        ),
    ),
    ConvertedFile(
        "roformer_duality_v2.safetensors",
        "stem_fission",
        (
            HuggingFile(
                "pcunwa/Mel-Band-Roformer-InstVoc-Duality",
                "melband_roformer_instvox_duality_v2.ckpt",
                revision="87d482fb6a1f9d10792fa598451bb16942cc1c92",
                size=1719116358,
            ),
        ),
    ),
    ConvertedFile(
        "sam-audio-large.safetensors",
        "stem_fission",
        (
            HuggingFile(
                "facebook/sam-audio-large",
                "checkpoint.pt",
                revision="5f2cd3a9471a08c7282c06036be6893e18de8b70",
                size=14861356211,
            ),
            _T5_BASE("model.safetensors", size=891646390),
            _T5_BASE("tokenizer.json", size=1389353),
        ),
    ),
    ConvertedFile(
        "sam-audio-base.safetensors",
        "stem_fission",
        (
            HuggingFile(
                "facebook/sam-audio-base",
                "checkpoint.pt",
                revision="81f64008f9f957c2b57a45923fb5299c66e9d186",
                size=7725405659,
            ),
            _T5_BASE("model.safetensors", size=891646390),
            _T5_BASE("tokenizer.json", size=1389353),
        ),
    ),
    ConvertedFile(
        "sam-audio-small.safetensors",
        "stem_fission",
        (
            HuggingFile(
                "facebook/sam-audio-small",
                "checkpoint.pt",
                revision="20b65f56888142eebe7c37448c6f6b3b32600e9b",
                size=5100547943,
            ),
            _T5_BASE("model.safetensors", size=891646390),
            _T5_BASE("tokenizer.json", size=1389353),
        ),
    ),
    ConvertedFile(
        "beat_this_final0.safetensors",
        "stem_fission",
        (UrlFile("https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt"),),
    ),
    ConvertedFile(
        "beat_this_final1.safetensors",
        "stem_fission",
        (UrlFile("https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final1.ckpt"),),
    ),
    ConvertedFile(
        "beat_this_final2.safetensors",
        "stem_fission",
        (UrlFile("https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final2.ckpt"),),
    ),
    ConvertedFile(
        "apollo.safetensors",
        "stem_fission",
        (
            HuggingFile(
                "JusperLee/Apollo",
                "pytorch_model.bin",
                revision="c68bd80fdd9c0d93d2f4a833cb154624f660a561",
                size=66541845,
            ),
        ),
    ),
    ConvertedFile(
        "basic_pitch.safetensors",
        "basic_pitch",
        (
            UrlFile(
                "https://raw.githubusercontent.com/spotify/basic-pitch/fa5997af0a8210982619003269994a1be25eddf3/basic_pitch/saved_models/icassp_2022/nmp.onnx"
            ),
        ),
    ),
    ConvertedFile(
        "heartmula_3b_hny.safetensors",
        "heartcodec",
        (
            _HEARTMULA_OSS_3B_HAPPY_NEW_YEAR("model-00001-of-00004.safetensors", size=4933188000),
            _HEARTMULA_OSS_3B_HAPPY_NEW_YEAR("model-00002-of-00004.safetensors", size=4932808592),
            _HEARTMULA_OSS_3B_HAPPY_NEW_YEAR("model-00003-of-00004.safetensors", size=4935901576),
            _HEARTMULA_OSS_3B_HAPPY_NEW_YEAR("model-00004-of-00004.safetensors", size=950588000),
            HuggingFile(
                "HeartMuLa/HeartMuLaGen",
                "tokenizer.json",
                revision="1f9ce19c1b55ccbee30eb6f964ed799c299837ba",
                size=9085657,
            ),
        ),
    ),
    ConvertedFile(
        "heartcodec_20260123.safetensors",
        "heartcodec",
        (
            _HEARTCODEC_OSS_20260123("model-00001-of-00002.safetensors", size=4930472472),
            _HEARTCODEC_OSS_20260123("model-00002-of-00002.safetensors", size=1707911436),
        ),
    ),
    ConvertedFile(
        "mulacover.safetensors",
        "heartcodec",
        (
            _MULACOVER("model-00001-of-00005.safetensors", size=1994713352),
            _MULACOVER("model-00002-of-00005.safetensors", size=1981941248),
            _MULACOVER("model-00003-of-00005.safetensors", size=1963054632),
            _MULACOVER("model-00004-of-00005.safetensors", size=1999477480),
            _MULACOVER("model-00005-of-00005.safetensors", size=809619536),
            _MULACOVER("tokenizer.json", size=9085657),
            _QWEN3_EMBEDDING_0_6B("model.safetensors", size=1191586416),
            _QWEN3_EMBEDDING_0_6B("tokenizer.json", size=11423705),
        ),
    ),
    ConvertedFile(
        "hearttranscriptor.safetensors",
        "hearttranscriptor",
        (
            _HEARTTRANSCRIPTOR_OSS("model.safetensors", size=3055544304),
            _HEARTTRANSCRIPTOR_OSS("generation_config.json", size=3727),
            _HEARTTRANSCRIPTOR_OSS("tokenizer.json", size=2480466),
        ),
    ),
    ConvertedFile(
        "magenta_rt3.safetensors",
        "magenta_rt",
        (
            _MAGENTA_REALTIME_3("checkpoints/mrt3_base.safetensors", size=9473004112),
            _MAGENTA_REALTIME_3("resources/spectrostream/encoder.safetensors", size=37013392),
        ),
    ),
    ConvertedFile(
        "moss_music_8b.safetensors",
        "moss_music",
        (
            _MOSS_MUSIC_8B_INSTRUCT("model-00001-of-00004.safetensors", size=4931219872),
            _MOSS_MUSIC_8B_INSTRUCT("model-00002-of-00004.safetensors", size=4983069688),
            _MOSS_MUSIC_8B_INSTRUCT("model-00003-of-00004.safetensors", size=4999847576),
            _MOSS_MUSIC_8B_INSTRUCT("model-00004-of-00004.safetensors", size=3190899504),
        ),
    ),
    ConvertedFile(
        "moss_sfx_v2.safetensors",
        "moss_sfx",
        (
            _MOSS_SOUNDEFFECT_V2_0("text_encoder/model-00001-of-00002.safetensors", size=3441185608),
            _MOSS_SOUNDEFFECT_V2_0("text_encoder/model-00002-of-00002.safetensors", size=622329984),
            _MOSS_SOUNDEFFECT_V2_0("transformer/diffusion_pytorch_model.safetensors", size=5664274560),
            _MOSS_SOUNDEFFECT_V2_0("vae/vae_128d_48k.pth", size=1486465965),
            _MOSS_SOUNDEFFECT_V2_0("tokenizer/tokenizer.json", size=11422654),
        ),
    ),
    ConvertedFile(
        "rmvpe.safetensors",
        "rmvpe",
        (
            HuggingFile(
                "lj1995/VoiceConversionWebUI",
                "rmvpe.pt",
                revision="e6d0c1a17da07c33557852f9dfa2bd44cc75737d",
                size=181184272,
            ),
        ),
    ),
    ConvertedFile(
        "rosvot.safetensors",
        "rosvot",
        (
            _SOULX_SINGER_PREPROCESS("rosvot/rosvot/model.pt", size=144674420),
            _SOULX_SINGER_PREPROCESS("rosvot/rwbd/model.pt", size=119897457),
            _SOULX_SINGER_PREPROCESS("rosvot/rmvpe/model.pt", size=368492925),
        ),
    ),
    ConvertedFile(
        "soulx_svs.safetensors",
        "soulx",
        (
            _SOULX_SINGER("model.pt", size=2818092278),
            UrlFile(
                "https://raw.githubusercontent.com/Soul-AILab/SoulX-Singer/e7cb72478bfd7fa67156db53bfc9a691cfcab314/soulxsinger/utils/phoneme/phone_set.json"
            ),
        ),
    ),
    ConvertedFile(
        "soulx_svc.safetensors",
        "soulx",
        (
            _SOULX_SINGER("model-svc.pt", size=2793965154),
            HuggingFile(
                "openai/whisper-base",
                "model.safetensors",
                revision="e37978b90ca9030d5170a5c07aadb050351a65bb",
                size=290403936,
            ),
        ),
    ),
    ConvertedFile(
        "seed_vc.safetensors",
        "singer_transfer",
        (
            HuggingFile(
                "Plachta/Seed-VC",
                "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
                revision="257283f9f41585055e8f858fba4fd044e5caed6e",
                size=820865494,
            ),
            _WHISPER_SMALL("model.safetensors", size=966995080),
            _CAMPPLUS("campplus_cn_common.bin", size=28036335),
            _BIGVGAN_V2_44KHZ_128BAND_512X("bigvgan_generator.pt", size=489041291),
        ),
    ),
    ConvertedFile(
        "yingmusic.safetensors",
        "singer_transfer",
        (
            HuggingFile(
                "GiantAILab/YingMusic-SVC",
                "YingMusic-SVC-full.pt",
                revision="da6b73938afeb7ede4c8d93ef007af2abb04ef49",
                size=731683240,
            ),
            _WHISPER_SMALL("model.safetensors", size=966995080),
            _CAMPPLUS("campplus_cn_common.bin", size=28036335),
            _BIGVGAN_V2_44KHZ_128BAND_512X("bigvgan_generator.pt", size=489041291),
        ),
    ),
    ConvertedFile(
        "sonicmaster.safetensors",
        "sonicmaster",
        (
            HuggingFile(
                "amaai-lab/SonicMaster",
                "model.safetensors",
                revision="93c7fa73c4dd446c9e656af34524b5f6a416afda",
                size=3452039648,
            ),
            HuggingFile(
                "stabilityai/stable-audio-open-1.0",
                "vae/diffusion_pytorch_model.safetensors",
                revision="f21265c1e2710b3bd2386596943f0007f55f802e",
                size=624490240,
            ),
            HuggingFile(
                "google/flan-t5-large",
                "tokenizer.json",
                revision="0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a",
                size=2424064,
            ),
        ),
    ),
    HuggingFile(
        "MuScriptor/muscriptor-large",
        "model.safetensors",
        save_with_filename="muscriptor_large.safetensors",
        revision="8809fdfbed2affa7ade94a7059e746e3880720e7",
        size=5465642136,
    ),
    MELBAND_FP16,
    HuggingFile(
        "denisbalon/melbandroformer-fp32.safetensors",
        "MelBandRoformer_fp32.safetensors",
        alternate_filenames=("MelBandRoFormer/MelBandRoformer_fp32.safetensors",),
        revision="420e7970f8f03716453952ba6a9bc179f0318651",
        size=912885656,
    ),
)

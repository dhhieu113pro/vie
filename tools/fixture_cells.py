# Fixture battery (docs/plan Task 7) — embedded verbatim into the Colab notebook.
# Implements INVENTORY.md §Fixture recipe exactly against the pinned SDK 3.7.1
# torch-free engine (onnx_runtime_lite.OnnxV3LiteEngine). Deterministic: greedy
# (temperature=0.0), babble guard cleared, no sampling RNG reachable.
#
# Voice pack embedded verbatim from models/voices/minh_quan_pro (§Voice equality:
# normative parity voice; speaker.emb.txt sha embroidered below). The notebook
# environment has no files/ dir — literals beat downloads.
import hashlib
import json
import os
import pathlib

import numpy as np
import onnxruntime

from huggingface_hub import hf_hub_download
from vieneu._v3_turbo_engine.onnx_runtime_lite import (
    OnnxV3LiteEngine, _GRAPH_FILES, _CODEC_FILES, _V3_REPO, _CODEC_REPO)
from vieneu._v3_turbo_engine.rep_history import RepetitionHistory
from vieneu_utils.core_utils import max_expected_frames
from vieneu_utils.phonemize_text import phonemize_text_with_emotions

VOICE_DIR = "models/voices/minh_quan_pro"
VOICE_SHA256 = {
    "speaker.emb.txt": "f7bdb7235f5e3c14f9a45e60da8700df9b05eb6f880adf1cc143458c3c12b281",
    "ref_codes.txt": "3e4e64aaaf657e68e906e16fdb7955e596f5b4ff94ef77dbd2313469312e5b2d",
}
CODEC_GRAPH = "moss_audio_tokenizer_decode_full.onnx"
REP_PENALTY = 1.2
REP_WINDOW = 64
MAX_FRAMES = 300

SPEAKER_EMB = [
    -0.21035901, 1.53283405, -0.89442301, -0.23184501,
    -0.11614200, -0.53039300, -1.14921999, -0.75798202,
    0.22678000, -0.75769001, 0.96322799, 1.59443498,
    0.59174901, 1.13632798, 0.00150500, -2.91593599,
    1.26635003, 0.80826902, 0.91390401, -0.83628500,
    1.03049004, -0.30511001, 0.56179303, 0.97863501,
    -1.15068901, -0.33359200, -0.52383298, 0.71083403,
    -0.45625499, 0.15211700, -0.09906700, -1.01215100,
    -0.47125399, 0.52026200, -0.14199600, -1.12570500,
    -0.67739600, 0.19571400, 0.42960200, 1.14080095,
    0.74584198, -0.28428301, -0.90524900, -1.03824496,
    -0.47765699, 0.07818700, 0.86638200, -1.16823995,
    0.23898201, -0.70369202, 0.82401502, -0.90741098,
    1.41060305, -0.48575601, 0.08672100, -0.86017102,
    1.34767795, -1.27865398, 0.32383800, -1.89242601,
    0.35225201, -0.01599700, -0.20521601, -0.76668400,
    -1.75166595, 0.87685400, -0.03701400, 0.03291000,
    -0.71727502, 0.12473300, 0.55975300, 2.32039404,
    -0.14166400, 0.82359600, -1.25633204, 0.32868901,
    0.26954299, -1.06643200, 1.41226196, 0.37000400,
    -0.03500400, 1.37803304, 0.41966301, 0.89158303,
    -0.80802900, -1.47507501, -0.50701600, -0.40143800,
    -1.43736005, -0.71924901, 0.08250700, 0.62971902,
    0.53492397, 0.91360998, -0.62527400, 0.27340999,
    0.05306400, 0.51342100, 0.94543201, 1.20980096,
    0.91926402, -0.73498499, 0.57390201, 0.01347300,
    -1.83332300, -0.79449302, -0.21647400, 1.27160001,
    -0.42286599, 0.19566400, -0.63027197, 0.02668200,
    -1.24996400, -0.90590101, 0.40984899, 0.83216399,
    -1.34449601, -0.41538501, 0.90581602, 0.73556799,
    0.39545399, -0.82880503, -0.65580100, -0.46321201,
    -1.39788306, -0.18974701, -0.58981800, 0.53809202,
    -1.23534203, -1.44028294, 0.57861102, -0.25541100,
    0.69289303, 1.02794504, -0.47347200, 0.67602497,
    1.83878398, 0.30771399, 0.32715800, 0.57108802,
    0.82788497, 0.18349800, 0.42871600, -0.30952400,
    -0.46359399, -0.06991100, 0.58779901, -1.31456602,
    0.63765103, -0.85153103, -1.55864298, 0.20695500,
    0.39596000, 0.08023500, 0.54905301, -0.66687202,
    0.58084601, -0.58574301, -0.11983700, 0.88976598,
    0.58352798, 0.34868601, 0.86868501, -0.50072199,
    0.48732501, 0.70806003, 0.67881399, -0.68478203,
    -0.41973299, -0.05628100, -0.18546200, -0.09397400,
    1.97953904, 0.02553500, 0.71925199, 0.64039201,
    0.80059201, -0.65312099, -0.75673199, -0.43033999,
    -0.57462001, -0.76166302, -0.94356400, 0.72788203,
    0.59990001, -0.93701297, 0.41736501, -0.69373697,
    -1.29196501, -0.18467601, 0.24697401, -0.28381699,
]
REF_CODES = [
    [879, 704, 502, 738, 629, 434, 512, 704, 372, 564, 849, 864, 597, 395, 441, 513],
    [547, 31, 181, 82, 62, 485, 750, 783, 842, 666, 195, 111, 633, 656, 224, 741],
    [586, 905, 154, 583, 284, 970, 46, 299, 523, 324, 254, 630, 669, 654, 695, 579],
    [79, 897, 674, 845, 964, 731, 332, 236, 106, 194, 358, 526, 880, 133, 98, 142],
    [363, 167, 234, 541, 113, 424, 808, 801, 1013, 791, 96, 771, 777, 685, 237, 707],
    [360, 156, 476, 623, 827, 186, 155, 331, 373, 925, 388, 569, 633, 158, 502, 168],
    [360, 666, 132, 483, 581, 64, 498, 601, 263, 748, 920, 204, 750, 475, 1011, 221],
    [496, 116, 268, 192, 722, 68, 653, 225, 995, 576, 17, 683, 575, 814, 239, 483],
    [496, 666, 672, 709, 770, 0, 356, 743, 777, 453, 100, 249, 850, 821, 737, 696],
    [482, 419, 71, 470, 740, 990, 326, 724, 703, 469, 634, 773, 851, 785, 858, 397],
    [482, 194, 670, 241, 909, 406, 417, 404, 171, 675, 501, 533, 112, 570, 272, 49],
    [482, 194, 670, 241, 909, 406, 124, 404, 171, 334, 501, 533, 112, 689, 1012, 47],
    [685, 20, 976, 944, 988, 65, 696, 164, 823, 873, 545, 655, 30, 225, 21, 937],
    [571, 674, 470, 955, 929, 530, 930, 651, 922, 945, 707, 92, 323, 771, 717, 857],
    [868, 287, 861, 680, 805, 290, 366, 689, 185, 349, 184, 944, 524, 13, 763, 671],
    [513, 214, 826, 463, 883, 862, 1003, 159, 463, 897, 867, 5, 887, 189, 981, 234],
    [284, 382, 983, 411, 616, 803, 494, 828, 622, 461, 781, 450, 337, 417, 622, 76],
    [182, 424, 208, 129, 161, 822, 213, 151, 742, 1022, 646, 345, 956, 538, 315, 489],
    [731, 267, 706, 404, 743, 138, 382, 180, 157, 794, 412, 584, 836, 361, 83, 495],
    [400, 424, 710, 737, 125, 394, 939, 5, 107, 773, 543, 258, 108, 736, 343, 387],
    [167, 224, 840, 675, 131, 429, 666, 622, 290, 115, 795, 827, 115, 340, 614, 1001],
    [910, 887, 865, 909, 1019, 203, 676, 525, 377, 891, 447, 522, 627, 407, 940, 839],
    [70, 136, 619, 859, 762, 573, 537, 745, 709, 312, 858, 548, 199, 72, 964, 101],
    [844, 877, 941, 41, 657, 570, 430, 842, 480, 328, 838, 978, 336, 873, 667, 490],
    [815, 957, 689, 659, 1011, 696, 121, 166, 53, 641, 141, 980, 985, 958, 773, 164],
    [167, 10, 419, 655, 111, 211, 1023, 72, 545, 426, 731, 964, 207, 829, 228, 822],
    [156, 573, 988, 850, 990, 952, 400, 185, 335, 255, 641, 517, 59, 447, 238, 910],
    [305, 814, 485, 605, 512, 940, 845, 510, 262, 804, 311, 715, 341, 848, 96, 410],
    [642, 355, 663, 817, 749, 944, 163, 875, 959, 860, 976, 798, 907, 122, 385, 944],
    [483, 403, 150, 391, 655, 872, 701, 151, 629, 769, 917, 527, 703, 869, 841, 239],
    [606, 475, 977, 491, 112, 844, 887, 65, 697, 769, 225, 465, 964, 972, 110, 475],
    [500, 85, 388, 416, 377, 611, 439, 829, 680, 919, 572, 597, 522, 12, 282, 527],
    [11, 1014, 224, 556, 30, 452, 965, 847, 86, 293, 119, 491, 668, 691, 725, 798],
    [344, 19, 543, 184, 387, 330, 236, 468, 401, 903, 493, 620, 226, 59, 669, 340],
    [360, 927, 359, 943, 62, 399, 679, 329, 473, 236, 306, 254, 50, 782, 762, 141],
    [783, 847, 56, 34, 1019, 35, 279, 435, 604, 94, 866, 49, 712, 166, 829, 420],
    [784, 811, 612, 38, 596, 450, 213, 371, 336, 28, 661, 154, 668, 907, 600, 782],
    [584, 216, 939, 69, 819, 125, 565, 864, 347, 1016, 713, 359, 232, 72, 809, 293],
    [10, 216, 425, 755, 460, 249, 256, 514, 833, 206, 696, 112, 218, 434, 818, 729],
    [957, 752, 392, 788, 863, 714, 856, 935, 338, 976, 775, 154, 831, 577, 1005, 827],
    [935, 179, 208, 7, 439, 585, 452, 179, 657, 686, 323, 290, 967, 912, 509, 125],
    [570, 410, 487, 876, 635, 150, 441, 322, 396, 954, 176, 360, 771, 618, 788, 608],
    [804, 821, 605, 2, 883, 52, 922, 577, 487, 643, 242, 639, 225, 302, 637, 920],
    [958, 248, 543, 650, 805, 69, 426, 853, 406, 583, 853, 10, 220, 338, 635, 306],
    [882, 744, 516, 713, 139, 478, 504, 1002, 566, 61, 234, 523, 837, 814, 784, 333],
    [110, 358, 115, 693, 688, 729, 681, 954, 1002, 295, 330, 210, 6, 288, 918, 825],
    [133, 262, 132, 384, 132, 158, 251, 560, 473, 193, 700, 744, 813, 864, 670, 954],
    [498, 452, 214, 31, 141, 249, 176, 523, 724, 367, 622, 63, 962, 522, 428, 766],
    [680, 451, 491, 677, 837, 103, 1009, 14, 392, 655, 441, 252, 898, 525, 937, 504],
    [753, 765, 813, 594, 620, 956, 294, 671, 982, 248, 193, 566, 127, 88, 562, 178],
    [211, 78, 467, 1004, 963, 970, 182, 761, 793, 797, 465, 95, 557, 269, 683, 495],
    [128, 996, 510, 327, 427, 67, 246, 721, 803, 313, 1008, 1014, 343, 367, 617, 419],
    [313, 187, 1020, 745, 62, 3, 456, 320, 846, 668, 295, 778, 935, 429, 487, 174],
    [713, 905, 712, 409, 633, 497, 731, 540, 312, 562, 952, 418, 951, 477, 2, 5],
    [775, 262, 435, 218, 951, 807, 713, 950, 316, 670, 412, 833, 232, 738, 931, 294],
    [1009, 652, 369, 243, 619, 259, 525, 563, 19, 448, 184, 130, 6, 91, 735, 938],
    [524, 346, 378, 680, 452, 471, 761, 834, 583, 655, 957, 549, 867, 200, 578, 380],
    [850, 853, 663, 228, 932, 215, 644, 594, 820, 845, 270, 127, 128, 289, 416, 197],
    [407, 696, 893, 82, 440, 772, 875, 589, 716, 805, 553, 431, 824, 50, 338, 404],
    [245, 410, 1021, 830, 618, 140, 210, 549, 835, 515, 124, 380, 153, 432, 773, 976],
    [244, 952, 921, 841, 701, 492, 417, 464, 382, 458, 245, 132, 124, 294, 616, 734],
    [305, 472, 305, 123, 463, 640, 1006, 315, 653, 487, 792, 383, 768, 447, 310, 641],
    [467, 331, 789, 438, 30, 664, 760, 440, 382, 135, 574, 351, 918, 573, 1022, 419],
    [402, 241, 305, 42, 969, 871, 41, 385, 396, 827, 204, 202, 859, 962, 443, 447],
    [595, 490, 6, 147, 490, 146, 152, 31, 887, 507, 685, 87, 623, 497, 813, 520],
    [1005, 969, 582, 276, 837, 771, 431, 1, 139, 280, 491, 125, 366, 875, 199, 42],
    [474, 300, 594, 882, 130, 873, 960, 880, 173, 406, 107, 79, 731, 292, 334, 365],
    [167, 946, 727, 651, 554, 598, 305, 281, 464, 751, 285, 674, 511, 764, 25, 178],
]

BATTERY = [
    ("battery-01", "Xin chào thế giới. Đây là bản thử nghiệm."),
    ("battery-02", "Giá SP500 hôm nay là 4.200,5 điểm."),
    ("battery-03", "Nghe hay quá đi [cười]. Để mình nói tiếp [hắng giọng]."),
    ("battery-04", "Hãy gửi email đến support@example.com."),
    ("battery-05", "Tỉ lệ giải ngân đầu tư công đạt 68,5% kế hoạch năm."),
    ("battery-06", "Tỉ lệ giải ngân đạt 68,5% kế hoạch năm. Hãy gửi email đến support@example.com [cười]. Giá SP500 hôm nay là 4.200,5 điểm."),
]

assert len(SPEAKER_EMB) == 192 and all(isinstance(v, float) for v in SPEAKER_EMB)
assert len(REF_CODES) == 68
assert all(len(frame) == 16 for frame in REF_CODES)


def greedy_codes_and_prompt(eng, phonemes, speaker_emb=None, ref_codes=None):
    """§Fixture recipe (b)+(c): replicate onnx_runtime_lite._gen_once verbatim,
    greedy: temperature=0.0 makes _sample a plain argmax (rep-penalty first)."""
    cap = min(MAX_FRAMES, max_expected_frames(phonemes))
    speaker_emb = np.asarray(
        SPEAKER_EMB if speaker_emb is None else speaker_emb, dtype=np.float32)
    ref_codes = np.asarray(
        REF_CODES if ref_codes is None else ref_codes, dtype=np.int64)
    anchor = eng._speaker_anchor(speaker_emb)
    rows = eng._build_rows(phonemes, ref_codes, eng._resolve_style_id())
    prompt_ids = rows[:, 0].tolist()
    prompt_embeds = eng._embed_rows(rows, anchor)
    Tprompt = prompt_embeds.shape[1]
    with eng._lock:
        pre = eng.sess_pre.run(None, {"inputs_embeds": prompt_embeds})
        past_k = [pre[1 + i] for i in range(eng.L)]
        past_v = [pre[1 + eng.L + i] for i in range(eng.L)]
        h = pre[0][:, -1]
        # projection checksum over pre[0] (float32 bytes) for meta.json
        hidden_sha = hashlib.sha256(np.ascontiguousarray(pre[0], dtype=np.float32).tobytes()).hexdigest()
        hist = RepetitionHistory(eng.n_vq, REP_WINDOW)
        frames = []
        for t in range(cap):
            codes, eos = eng._acoustic_frame(h, 0.0, 25, 0.95, REP_PENALTY, hist)
            frames.append(np.asarray(codes, dtype=np.int64))
            if eos:
                break
            slot = np.full((1, 1, eng.n_vq + 1), eng.audio_pad, dtype=np.int64)
            slot[:, :, 0] = eng.sgs
            slot[0, 0, 1:] = codes
            se = eng._embed_rows(slot[0], anchor)
            feed = {"inputs_embeds": se, "position_ids": np.array([[Tprompt + t]], np.int64)}
            for i in range(eng.L):
                feed[f"past_k_{i}"] = past_k[i]
                feed[f"past_v_{i}"] = past_v[i]
            out = eng.sess_dec.run(None, feed)
            h = out[0][:, 0]
            past_k = [out[1 + i] for i in range(eng.L)]
            past_v = [out[1 + eng.L + i] for i in range(eng.L)]
    assert frames, "generation produced no frames"
    # prefill hidden values (Task 10 ruling): value-level parity fixture for
    # battery-01 — the device compares max|Δ| instead of the x86 byte sha256.
    return frames, prompt_ids, hidden_sha, pre[0]


def write_wav_f32(path, wav, sr):
    """Minimal WAV writer: 1 ch, float32, no external deps."""
    data = wav.astype(np.float32).tobytes()
    with open(path, "wb") as f:
        f.write(b"RIFF"); f.write((36 + len(data)).to_bytes(4, "little")); f.write(b"WAVE")
        f.write(b"fmt "); f.write((16).to_bytes(4, "little"))
        f.write((3).to_bytes(2, "little"))     # IEEE float32 format tag
        f.write((1).to_bytes(2, "little"))     # mono
        f.write(int(sr).to_bytes(4, "little"))
        f.write(int(sr * 4).to_bytes(4, "little"))
        f.write((4).to_bytes(2, "little")); f.write((32).to_bytes(2, "little"))
        f.write(b"data"); f.write(len(data).to_bytes(4, "little")); f.write(data)


_ORT_V = "1.31.1"                 # pinned V, INVENTORY.md §Pinning (Task 3)
print("ort", onnxruntime.__version__, "(pinned V =", _ORT_V, ")")
assert onnxruntime.__version__ == _ORT_V, "onnxruntime version drift"

_ONNX_DIR = pathlib.Path("assets/vieneu") / "onnx_update"
_CODEC_DIR = pathlib.Path("assets/moss")


def _grab(repo, files, subfolder, d):
    # hf_hub_download(local_dir=...) puts the .onnx and its external
    # `<name>.data` in the SAME folder. The SDK's cache-blob loading fails
    # ORT 1.31 external-data validation ("escapes model directory") because
    # blobs cache stores each hash in its own subdirectory.
    for fn in files:
        try:
            hf_hub_download(repo, fn, repo_type="model", subfolder=subfolder, local_dir=str(d))
        except Exception:
            if fn.endswith(".json"):
                continue  # optional meta may live elsewhere (engine _fetch semantics)
            raise


_grab(_V3_REPO, _GRAPH_FILES, "onnx_update", _ONNX_DIR.parent)
_grab(_CODEC_REPO, _CODEC_FILES, None, _CODEC_DIR)


def _make_engine():
    e = OnnxV3LiteEngine(onnx_dir=str(_ONNX_DIR), codec_dir=str(_CODEC_DIR))
    e.babble_retries = 0            # deterministic below
    return e


eng = _make_engine()

os.makedirs("fixtures", exist_ok=True)

battery_01_reference = None

for name, text in BATTERY:
    ph = phonemize_text_with_emotions(text)
    if name == "battery-06":
        # ≤ 200 phoneme-chars after normalization; shrink if exceeded
        if len(ph) > 200:
            text = "Giá SP500 hôm nay là 4.200,5 điểm [cười]. Hãy gửi email đến support@example.com."
            ph = phonemize_text_with_emotions(text)
        assert len(ph) <= 200, f"battery-06 phonemes too long: {len(ph)}"
    frames, prompt_ids, hidden_sha, prefill_hidden = greedy_codes_and_prompt(eng, ph)
    codes_arr = np.stack(frames)
    wav = eng._decode_codes(codes_arr).astype(np.float32)
    d = os.path.join("fixtures", name)
    os.makedirs(d, exist_ok=True)
    if name == "battery-01":
        np.save(os.path.join(d, "prefill_hidden.npy"), np.ascontiguousarray(prefill_hidden, dtype=np.float32))
    with open(os.path.join(d, "text.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(d, "phonemes.txt"), "w", encoding="utf-8") as f:
        f.write(ph)
    with open(os.path.join(d, "prompt_ids.txt"), "w", encoding="ascii") as f:
        f.write("".join(f"{i}\n" for i in prompt_ids))
    with open(os.path.join(d, "greedy_codes.txt"), "w", encoding="ascii") as f:
        for frame in codes_arr:
            f.write(" ".join(str(int(v)) for v in frame) + "\n")
    write_wav_f32(os.path.join(d, "out.wav"), wav, 48000)
    with open(os.path.join(d, "out.sample_rate"), "w", encoding="ascii") as f:
        f.write("48000\n")
    meta = {
        "codec_graph": CODEC_GRAPH,
        "voice_pack": VOICE_DIR,
        "voice_pack_sha256": VOICE_SHA256,
        "prefill_hidden_sha256": hidden_sha,
        "ort_version": onnxruntime.__version__,
        "n_frames": int(len(frames)),
        "greedy": True,
    }
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
        f.write("\n")
    if name == "battery-01":
        battery_01_reference = (codes_arr.copy(), wav.tobytes())
    print(name, ph[:48], f"frames={len(frames)} wav={wav.shape}")

# Determinism sanity (§ plan Task 7): battery-01 re-run, fresh session, byte-identical.
eng2 = _make_engine()
ph01 = phonemize_text_with_emotions(BATTERY[0][1])
frames2, _, _, _ = greedy_codes_and_prompt(eng2, ph01)
assert np.array_equal(np.stack(frames2), battery_01_reference[0]), "battery-01 codes differ across fresh sessions"
wav2 = eng2._decode_codes(np.stack(frames2)).astype(np.float32)
assert wav2.tobytes() == battery_01_reference[1], "battery-01 wav differs across fresh sessions"
print("battery-01 determinism: fresh-session re-run byte-identical")

# ── Phase 2: enrollment batteries (docs/plans/…-phase2-enroll.md Task 7;
# INVENTORY.md §Enrollment). Artifacts dumped at each prepare_reference
# boundary (onnx_runtime_lite.py:366-378), step-by-step, not one black box.
from vieneu._v3_turbo_engine.speaker.audio_utils import extract_fbank, high_quality_resample

CODEC_SAMPLES_PER_FRAME = 3840          # 48 kHz / 12.5 fps (core_utils.py:98)
ENROLL_CLIPS = [
    ("enroll-01", "fixtures/battery-01/out.wav", BATTERY[0][1]),
    ("enroll-02", "fixtures/battery-05/out.wav", BATTERY[4][1]),
]

# Phase-2 graphs sit at the HF repo ROOT (denoiser.onnx, speaker_encoder.onnx).
# Built directly from the local assets dir — deterministic, no _resolve_root_file
# HF-cache dependency.
from vieneu._v3_turbo_engine.onnx_denoiser import OnnxDenoiser
from vieneu._v3_turbo_engine.speaker.onnx_extractor import OnnxSpeakerEncoder

import onnxruntime as ort          # codec-encode session; module already imported above

_ROOT = pathlib.Path("assets/vieneu")
_grab(_V3_REPO, ["denoiser.onnx", "speaker_encoder.onnx"], None, _ROOT)
denoiser = OnnxDenoiser(str(_ROOT / "denoiser.onnx"), sess_options=eng._so)
spk_enc = OnnxSpeakerEncoder.from_pretrained(
    str(_ROOT), filename="speaker_encoder.onnx", device="cpu", sess_options=eng._so)

for ename, clip, text in ENROLL_CLIPS:
    d = os.path.join("fixtures", ename)
    os.makedirs(d, exist_ok=True)
    # boundary 0 — mono load + head-trim (onnx_runtime_lite.py:614-630, :370-371)
    wav, sr = eng._load_mono(clip, None)
    n_ref = int(8.0 * sr)                         # _MAX_REF_SECONDS, onnx_runtime_lite.py:52
    if len(wav) > n_ref:
        wav = wav[: n_ref]                        # FIRST 8 s at the source rate
    meta = {"clip": clip, "ort_version": onnxruntime.__version__, "src_sample_rate": int(sr),
            "src_samples": int(len(wav))}
    # boundary 1 — denoise (onnx_denoiser.py:124-138): -> float32 mono @44100
    clean = denoiser.denoise(wav, sr)
    sr = 44100
    write_wav_f32(os.path.join(d, "denoised.wav"), clean, sr)
    # boundary 2 — speaker fbank @16 kHz, dumped pre- AND post-mean-norm
    # (speaker/fbank.py:13-31 + audio_utils.py:66-79)
    res16 = high_quality_resample(clean, sr, 16000)
    fbank_raw = extract_fbank(res16, sample_rate=16000, n_mels=80, dither=0.0, mean_norm=False)
    fbank_norm = fbank_raw - fbank_raw.mean(axis=0, keepdims=True)
    np.save(os.path.join(d, "fbank.npy"), fbank_raw.astype(np.float32))
    np.save(os.path.join(d, "fbank_norm.npy"), fbank_norm.astype(np.float32))
    # boundary 3 — speaker embed via the precomputed fbank (onnx_extractor.py:106-108)
    emb = spk_enc.embed_fbank(fbank_norm)
    assert emb.shape == (192,) and np.abs(emb).max() > 1e-10, "speaker emb degenerate"
    with open(os.path.join(d, "speaker_emb.txt"), "w", encoding="ascii") as f:
        f.write(",".join(repr(np.float32(v)) for v in emb))
    # boundary 4 — codec encode: resample 48 kHz, ZERO-PAD to whole frames + cut
    # (the documented #198 fix — the encode graph otherwise returns ONE constant
    # artifact frame [455,82,1015,...]; bytes-identical whatever the input holds)
    wav48 = high_quality_resample(clean, sr, 48000)
    pad = (CODEC_SAMPLES_PER_FRAME - len(wav48) % CODEC_SAMPLES_PER_FRAME) % CODEC_SAMPLES_PER_FRAME
    wav48 = np.pad(wav48, (0, pad))
    n_frames = len(wav48) // CODEC_SAMPLES_PER_FRAME
    stereo = np.stack([wav48, wav48])[None].astype(np.float32)      # (1, 2, n)
    lens = np.array([stereo.shape[-1]], dtype=np.int32)
    sess_enc = ort.InferenceSession(
        str(_CODEC_DIR / "moss_audio_tokenizer_encode.onnx"), eng._so, providers=["CPUExecutionProvider"])
    out = sess_enc.run(None, {"waveform": stereo, "input_lengths": lens})
    codes = np.asarray(out[0][0], dtype=np.int64)[:n_frames]        # (T, 16)
    assert codes.shape[1] == 16, f"ref codes shape {codes.shape}"
    with open(os.path.join(d, "ref_codes.txt"), "w", encoding="ascii") as f:
        for frame in codes:
            f.write(" ".join(str(int(v)) for v in frame) + "\n")
    # boundary 5 — greedy synth WITH the enrolled voice (the actual gate)
    ph = phonemize_text_with_emotions(BATTERY[0][1])
    frames_s, _, _, _ = greedy_codes_and_prompt(eng, ph, speaker_emb=emb, ref_codes=codes)
    codes_arr = np.stack(frames_s)
    with open(os.path.join(d, "synth_codes.txt"), "w", encoding="ascii") as f:
        for frame in codes_arr:
            f.write(" ".join(str(int(v)) for v in frame) + "\n")
    wav_s = eng._decode_codes(codes_arr).astype(np.float32)
    write_wav_f32(os.path.join(d, "synth_out.wav"), wav_s, 48000)
    meta.update({"denoised_sample_rate": 44100, "n_ref_frames": int(codes.shape[0]),
                 "emb_max_abs": float(np.abs(emb).max()),
                 "n_synth_frames": int(len(frames_s))})
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(ename, f"ref={codes.shape[0]} frames synth={len(frames_s)} emb_max={float(np.abs(emb).max()):.3f}")

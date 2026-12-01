from src import retime


def w(word, s, e):
    return {"word": word, "start": s, "end": e}


OLD = [w("Hello", 0.0, 0.4), w("there,", 0.5, 0.9), w("brave", 2.0, 2.4), w("new", 2.5, 2.8),
       w("world.", 2.9, 3.4), w("Bye", 5.0, 5.4)]


def beats():
    return [{"id": i, "start_time": a, "end_time": b, "duration": b - a, "media_end": None}
            for i, (a, b) in enumerate([(0, 1.5), (1.5, 3.0), (3.0, 4.2), (4.2, 5.6)])]


def test_alignment_ignores_case_and_punctuation():
    new = [w("hello", 0, 0.4), w("there", 0.5, 0.9), w("brave", 2.2, 2.6), w("new", 2.7, 3.0),
           w("world", 3.1, 3.6), w("bye", 5.3, 5.7)]
    assert len(retime.align_words(OLD, new)) == 6


def test_beats_follow_a_shifted_voice_and_end_with_the_audio():
    new = [w(x["word"], x["start"] + 0.3, x["end"] + 0.3) for x in OLD]
    out, rep = retime.remap_beats(beats(), OLD, new, 5.9)
    assert out[0]["start_time"] == 0 and abs(out[-1]["end_time"] - 5.9) < 1e-6
    assert all(abs(out[i]["end_time"] - out[i + 1]["start_time"]) < 1e-6 for i in range(3))
    assert 0.2 < rep["mean_shift"] < 0.4 and rep["match_ratio"] == 1.0


def test_cut_inside_a_word_snaps_to_its_edge():
    new = [w(x["word"], x["start"], x["end"]) for x in OLD]
    bs = beats()
    bs[1]["end_time"], bs[2]["start_time"] = 3.1, 3.1       # inside "world."
    out, _ = retime.remap_beats(bs, OLD, new, 5.6)
    assert out[1]["end_time"] in (2.9, 3.4)


def test_dropped_phrase_and_misplaced_word_do_not_drag_the_cuts():
    old = [w(f"w{i}", float(i), i + 0.5) for i in range(30)]
    new = [w(x["word"], x["start"] + 0.3, x["end"] + 0.3) for x in old if x["word"] not in ("w10", "w11", "w12")]
    for x in new:
        if x["word"] == "w13":                       # Whisper pinned a lone word far away
            x["start"], x["end"] = 16.0, 16.5
    bs = [{"id": i, "start_time": a, "end_time": b, "duration": b - a, "media_end": None}
          for i, (a, b) in enumerate([(0, 5), (5, 10.5), (10.5, 20), (20, 30)])]
    out, rep = retime.remap_beats(bs, old, new, 30.3)
    assert rep["matched_words"] == 26                # w13 rejected as an outlier
    assert abs(out[1]["end_time"] - 10.8) < 0.4 and abs(out[2]["end_time"] - 20.3) < 0.05
    assert abs(out[-1]["end_time"] - 30.3) < 1e-6

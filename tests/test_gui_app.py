"""
Tests that drive the real GUI window with a fake pipeline: the stage checklist follows
a run, the finished song is listed and selected, cancelling stops the run, the chosen
options come back after a restart, and the tempo editor and the drum corrections change a
score. Skipped where no window can be opened.
"""

import os
import sys
import tempfile
import time
import unittest
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    import tkinter as tk
    import customtkinter  # noqa: F401
except ImportError as e:
    raise unittest.SkipTest(f"no Tk GUI toolkit: {e}")

import app_gui
from src.cancellation import PipelineCancelled


def fake_pipeline(input_audio, output_dir, parts=None, style="tab", vram=None, lyrics_language=None,
                  log=print, progress=None, stage=None, cancel=None):
    """Announces the stages a file run goes through and writes a score and its PDF."""
    for i, key in enumerate(["separate", "split", "transcribe"] + (["lyrics"] if "vocals" in parts else []) + ["score"]):
        if cancel.is_set():
            raise PipelineCancelled()
        stage(key)
        progress(f"{key}...", 0.2 * (i + 1))
        log(f"[*] {key}")
        time.sleep(0.05)
    song_dir = os.path.join(output_dir, "Test Song")
    score = os.path.join(song_dir, "scores", "Test Song.musicxml")
    os.makedirs(os.path.dirname(score), exist_ok=True)
    for path in (score, score.replace(".musicxml", "_TAB.pdf")):
        open(path, "w").close()
    return {"song_title": "Test Song", "song_dir": song_dir, "score_xml": score,
            "pdf_path": score.replace(".musicxml", "_TAB.pdf"), "elapsed": 0.3}


def endless_pipeline(input_audio, output_dir, log=print, progress=None, stage=None, cancel=None, **options):
    """Stays in the first stage until cancelled."""
    stage("separate")
    while not cancel.is_set():
        log("   working")
        time.sleep(0.02)
    raise PipelineCancelled()


class TestGuiApp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.audio = os.path.join(self.tmp.name, "song.wav")
        open(self.audio, "w").close()
        self.saved = (app_gui.SETTINGS_PATH, app_gui.OUTPUT_ROOT, app_gui.run_pipeline)
        app_gui.SETTINGS_PATH = os.path.join(self.tmp.name, "gui_settings.json")
        app_gui.OUTPUT_ROOT = os.path.join(self.tmp.name, "output")
        self.addCleanup(self.restore)
        self.app = self.open_app()

    def restore(self):
        app_gui.SETTINGS_PATH, app_gui.OUTPUT_ROOT, app_gui.run_pipeline = self.saved

    def open_app(self):
        """Opens the window. Skips where there is no display; any other failure to open is
        retried (Tk on Windows now and then fails to start a further interpreter) and
        reported, so a window that cannot open is never passed over silently."""
        app = None
        for attempt in range(3):
            try:
                app = app_gui.BandTranscriberApp()
                break
            except tk.TclError as e:
                if "display" in str(e).lower():
                    self.skipTest(f"no display: {e}")
                warnings.warn(f"the window did not open (attempt {attempt + 1}): {e}")
                if attempt == 2:
                    raise
                time.sleep(0.5)
        self.addCleanup(self.close_app, app)
        app.update()
        return app

    @staticmethod
    def close_app(app):
        try:
            app.destroy()
        except tk.TclError:
            pass

    def pump(self, until, timeout=15.0):
        """Runs the window's event loop until `until()` holds."""
        deadline = time.time() + timeout
        while not until():
            self.assertLess(time.time(), deadline, "the window did not get there in time")
            self.app.update()
            time.sleep(0.01)

    def start(self, pipeline):
        app_gui.run_pipeline = pipeline
        self.app.entry_input.insert(0, self.audio)
        self.app._start_pipeline_thread()
        self.assertTrue(self.app.is_running)

    def test_run_fills_the_checklist_and_selects_the_song(self):
        self.start(fake_pipeline)
        self.assertEqual(list(self.app.stage_state), ["separate", "split", "transcribe", "score"])  # no vocals, no URL
        self.assertEqual(self.app.btn_cancel.cget("state"), "normal")
        self.pump(lambda: not self.app.is_running)
        self.assertEqual(set(self.app.stage_state.values()), {"done"})
        self.assertEqual(self.app.prog_bar.get(), 1.0)
        self.assertEqual([s["name"] for s in self.app.songs], ["Test Song"])
        self.assertEqual(self.app.lbl_song_title.cget("text"), "Test Song")
        self.assertTrue(self.app.last_pdf_path.endswith("Test Song_TAB.pdf"))
        self.assertEqual(self.app.btn_open_pdf.cget("state"), "normal")
        self.assertEqual(self.app.btn_run.cget("state"), "normal")
        self.assertEqual(self.app.btn_cancel.cget("state"), "disabled")
        self.assertIn("[*] score", self.app.txt_log.get("1.0", "end"))

    def test_vocals_add_the_lyrics_stage(self):
        self.app._set_part("vocals", True)
        self.start(fake_pipeline)
        self.assertIn("lyrics", self.app.stage_state)
        self.pump(lambda: not self.app.is_running)
        self.assertEqual(self.app.stage_state["lyrics"], "done")

    def test_cancel_stops_the_run(self):
        self.start(endless_pipeline)
        self.pump(lambda: self.app.stage_state["separate"] == "now")
        self.app._cancel_pipeline()
        self.pump(lambda: not self.app.is_running)
        self.assertEqual(self.app.stage_state["separate"], "stopped")
        self.assertEqual(self.app.stage_state["score"], "todo")
        self.assertIn("취소", self.app.lbl_status.cget("text"))
        self.assertEqual(self.app.btn_run.cget("state"), "normal")
        self.assertEqual(self.app.songs, [])

    def test_choices_come_back_after_a_restart(self):
        self.app._set_part("drums", False)
        self.app._set_part("vocals", True)
        self.app.opt_lyrics_lang.set("한국어")
        self.app.seg_style.set(app_gui.STYLE_LABELS["both"])
        self.app._on_close()  # saves, then closes (no run in progress)
        again = self.open_app()
        self.assertEqual(again._selected_parts(), ["bass", "rhythm", "lead", "vocals"])
        self.assertEqual(again.opt_lyrics_lang.get(), "한국어")
        self.assertEqual(again._selected_style(), "both")

    def test_search_filters_the_song_list(self):
        for name in ("Hotel California", "Wonderwall"):
            score = os.path.join(app_gui.OUTPUT_ROOT, name, "scores", f"{name}.musicxml")
            os.makedirs(os.path.dirname(score))
            open(score, "w").close()
        self.app.entry_output.delete(0, "end")
        self.app.entry_output.insert(0, app_gui.OUTPUT_ROOT)
        self.app._refresh_songs()
        self.assertEqual(len(self.app.song_list.winfo_children()), 2)
        self.app.entry_search.insert(0, "wonder")
        self.app._render_songs()
        self.assertEqual(len(self.app.song_list.winfo_children()), 1)
        self.app._select_song(next(s for s in self.app.songs if s["name"] == "Wonderwall"))
        self.assertEqual(self.app.lbl_song_title.cget("text"), "Wonderwall")
        self.assertEqual(self.app.btn_open_pdf.cget("state"), "disabled")  # no PDF was made for it

    def test_tempo_editor_corrects_the_selected_score(self):
        """x2, a later first beat and bars of 3 reach the score only when it is built again;
        a tempo no score can use is refused with a message."""
        from src import retime
        from tests.test_retime import timing
        score = os.path.join(self.tmp.name, "Song_score.musicxml")
        with open(score, "w") as f:
            f.write("<score-partwise/>")
        state = {"title": "Song", "parts": ["lead"], "audio": "", "lyrics": None, "midi": {},
                 "timing": timing(bpm=70.0), "first": timing(bpm=70.0), "score_sha1": retime._digest(score)}
        retime.save_state(score, state)
        self.app._set_score(score)
        self.app._open_tempo_editor()
        editor = next(w for w in self.app.winfo_children() if type(w).__name__ == "TempoEditorDialog")
        self.pump(lambda: not editor.busy)
        self.assertIn("70 BPM", editor.lbl_now.cget("text"))
        editor.btn_double.invoke()
        editor.btn_later.invoke()
        editor.seg_meter.set("3박")
        editor.seg_meter.cget("command")("3박")
        self.assertEqual(editor.lbl_now.cget("text"), "140 BPM  ·  한 마디 3박")
        editor.btn_double.invoke()
        editor.btn_double.invoke()  # 560 BPM: refused
        self.assertIn("300", editor.lbl_status.cget("text"))
        self.assertIn("280 BPM", editor.lbl_now.cget("text"))
        editor.btn_half.invoke()
        self.assertEqual(retime.load_state(score)["timing"]["bpm"], 70.0)  # nothing saved so far

        built = []

        def rebuild(path, state, style):
            built.append((path, state["timing"]["bpm"], state["timing"]["beats_per_bar"]))
            return {"score_xml": path, "pdf_path": path.replace(".musicxml", "_TAB.pdf"), "backup": None}
        original, retime.rebuild = retime.rebuild, rebuild
        self.addCleanup(setattr, retime, "rebuild", original)
        editor.btn_build.invoke()
        self.pump(lambda: built and not editor.busy)
        self.assertEqual(built, [(score, 140.0, 3)])
        self.assertTrue(self.app.last_pdf_path.endswith("Song_score_TAB.pdf"))

    def test_drum_corrections_reach_the_selected_score(self):
        """A choice for the crashes and "no drums" are saved only when the score is built again;
        a drum the song has none of cannot be chosen; both can be taken back."""
        import pretty_midi
        from src import retime
        from tests.test_drum_fix import groove, CRASH, RIDE, TOM
        from tests.test_retime import timing
        folder = os.path.join(self.tmp.name, "Song", "scores")
        os.makedirs(folder)
        midi = pretty_midi.PrettyMIDI()
        midi.instruments.append(pretty_midi.Instrument(program=0, is_drum=True))
        midi.instruments[0].notes = [n for n in groove() if n.pitch != TOM]
        midi.write(os.path.join(folder, "drums.mid"))
        score = os.path.join(folder, "Song_score.musicxml")
        with open(score, "w") as f:
            f.write("<score-partwise/>")
        retime.save_state(score, {"title": "Song", "parts": ["drums", "bass"], "audio": "", "lyrics": None,
                                  "midi": {"drums": "drums.mid"}, "timing": timing(), "first": timing(),
                                  "score_sha1": retime._digest(score)})
        self.app._set_score(score)
        self.app.btn_drum_fix.invoke()
        window = next(w for w in self.app.winfo_children() if type(w).__name__ == "DrumFixDialog")
        self.pump(lambda: not window.busy)
        self.assertEqual(window.count_labels["crash"].cget("text"), f"{sum(n.pitch == CRASH for n in groove())}개")
        self.assertEqual(window.count_labels["tom"].cget("text"), "없음")
        self.assertEqual(window.choices["tom"].cget("state"), "disabled")
        self.assertEqual(window.choices["crash"].cget("state"), "normal")

        def choose(group, value):
            window.choices[group].set(value)
            window.choices[group].cget("command")(value)
        choose("crash", "라이드로")
        choose("hat", "지우기")
        self.assertEqual(window.state_data["drum_fixes"], {"crash": "ride", "hat": "drop"})
        window.switch_none.toggle()
        self.assertEqual(window.choices["crash"].cget("state"), "disabled")
        window.switch_none.toggle()
        self.assertEqual(window.choices["crash"].cget("state"), "normal")
        self.assertNotIn("drum_fixes", retime.load_state(score))  # nothing saved so far

        built = []

        def rebuild(path, state, style):
            built.append(dict(state["drum_fixes"]))
            retime.save_state(path, state)
            return {"score_xml": path, "pdf_path": path.replace(".musicxml", "_TAB.pdf"), "backup": None}
        original, retime.rebuild = retime.rebuild, rebuild
        self.addCleanup(setattr, retime, "rebuild", original)
        window.btn_build.invoke()
        self.pump(lambda: built and not window.busy)
        self.assertEqual(built, [{"crash": "ride", "hat": "drop"}])
        self.assertTrue(self.app.last_pdf_path.endswith("Song_score_TAB.pdf"))

        window.destroy()
        self.app.btn_drum_fix.invoke()  # opened again, it shows what was chosen
        window = next(w for w in self.app.winfo_children() if type(w).__name__ == "DrumFixDialog" and w.winfo_exists())
        self.pump(lambda: not window.busy)
        self.assertEqual(window.choices["crash"].get(), "라이드로")
        window.btn_reset.invoke()
        self.assertEqual(window.state_data["drum_fixes"], {})


if __name__ == "__main__":
    unittest.main()

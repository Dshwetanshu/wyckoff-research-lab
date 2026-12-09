"""Read answers aloud with the browser's built-in Web Speech API (no extra packages, nothing sent to a server).

Streamlit cannot run JavaScript directly, so each call renders a 1-pixel st.iframe with a short script.
The script uses window.parent: speech then belongs to the main page, keeps playing when Streamlit reruns,
and can be stopped later by stop_speaking().
"""
import json
import time

import streamlit as st


def run_in_browser(js):
    """Run a bit of JavaScript in the page. The timestamp makes every call new, so Streamlit always runs it
    (even the same Stop twice)."""
    st.iframe(f"<script>/* {time.time()} */ try {{ const w = window.parent; {js} }} "
              f"catch (e) {{ console.log('speech:', e); }}</script>", width=1, height=1)   # 1 px: invisible


def speak(text):
    """Read `text` aloud (stops any earlier answer first).
    The text goes in only as a JSON string with every "<" escaped, so it can never become HTML or script."""
    text_js = json.dumps(text).replace("<", "\\u003c")
    run_in_browser("w.speechSynthesis.cancel(); "
                   f"const u = new w.SpeechSynthesisUtterance({text_js}); u.lang = 'en-US'; w.speechSynthesis.speak(u);")


def stop_speaking():
    run_in_browser("w.speechSynthesis.cancel();")

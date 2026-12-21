import asyncio
import base64
import json
import os
import tempfile
import urllib.request
import uuid
import edge_tts
import gradio as gr
from moviepy import AudioFileClip, VideoClip
import numpy as np
from openai import OpenAI
from PIL import Image, ImageDraw

GROQ_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_BASE = "".join(["https://", "api.", "groq.", "com", "/openai/v1"])
cloud_client = OpenAI(api_key=GROQ_KEY, base_url=GROQ_BASE)

CF_ACCOUNT_ID = os.getenv("CF_ACCOUNT_ID", "")
CF_API_TOKEN = os.getenv("CF_API_TOKEN", "")


def get_rules():
  return (
      "Your name is Byte, an AI created by Ramadan Kekić. Whenever anyone asks"
      " who made or created you, always say Ramadan Kekić. Never say you are"
      " ChatGPT or made by OpenAI. Be friendly, witty, and helpful—give"
      " balanced answers (around 1 short paragraph plus 3-5 clear bullet points"
      " when helpful). Use simple everyday words and reply in the exact same"
      " language the user writes in. Format official websites as clickable"
      " Markdown links, and put code in fenced Markdown blocks (like ```python)."
  )


def get_txt(c):
  if isinstance(c, str):
    return c
  if isinstance(c, list):
    return " ".join(
        x.get("text", "") if isinstance(x, dict) else str(x) for x in c
    )
  return c.get("text", "") if isinstance(c, dict) else ""


def make_default_chats():
  cid = str(uuid.uuid4())[:8]
  return {cid: {"title": "New Chat", "messages": list()}}


def get_choices(data):
  if not isinstance(data, dict) or not data:
    return list()
  return [(v["title"], k) for k, v in reversed(list(data.items()))]


def transcribe_voice(audio_path):
  if not audio_path or not os.path.exists(audio_path):
    return None, None
  try:
    with open(audio_path, "rb") as f:
      tr = cloud_client.audio.transcriptions.create(
          model="whisper-large-v3-turbo", file=f
      )
    return (
        gr.MultimodalTextbox(value={"text": tr.text.strip(), "files": list()}),
        None,
    )
  except Exception as e:
    return (
        gr.MultimodalTextbox(value={"text": f"[Voice error: {e}]", "files": list()}),
        None,
    )


def draw_piece_shape(draw, piece, cx, cy, s, fill, outline):
  def pt(nx, ny):
    return (cx + nx * s, cy + ny * s)

  if piece == "P":
    draw.rectangle((pt(-0.48, 0.62), pt(0.48, 0.80)), fill=fill, outline=outline, width=2)
    draw.polygon((pt(-0.36, 0.62), pt(-0.18, 0.05), pt(0.18, 0.05), pt(0.36, 0.62)), fill=fill, outline=outline)
    draw.ellipse((pt(-0.26, -0.10), pt(0.26, 0.10)), fill=fill, outline=outline, width=2)
    draw.ellipse((pt(-0.27, -0.60), pt(0.27, -0.06)), fill=fill, outline=outline, width=2)
  elif piece == "R":
    draw.rectangle((pt(-0.55, 0.62), pt(0.55, 0.80)), fill=fill, outline=outline, width=2)
    draw.polygon((pt(-0.42, 0.62), pt(-0.32, -0.32), pt(0.32, -0.32), pt(0.42, 0.62)), fill=fill, outline=outline)
    draw.rectangle((pt(-0.48, -0.52), pt(0.48, -0.32)), fill=fill, outline=outline, width=2)
    for bx in (-0.48, -0.12, 0.24):
      draw.rectangle((pt(bx, -0.74), pt(bx + 0.24, -0.52)), fill=fill, outline=outline, width=2)
  elif piece == "N":
    draw.rectangle((pt(-0.54, 0.62), pt(0.54, 0.80)), fill=fill, outline=outline, width=2)
    horse = (
        pt(-0.38, 0.62), pt(-0.35, 0.05), pt(-0.15, -0.32), pt(-0.22, -0.72),
        pt(0.02, -0.56), pt(0.46, -0.30), pt(0.42, -0.06), pt(0.08, -0.06),
        pt(0.34, 0.30), pt(0.42, 0.62),
    )
    draw.polygon(horse, fill=fill, outline=outline)
  elif piece == "B":
    draw.rectangle((pt(-0.52, 0.62), pt(0.52, 0.80)), fill=fill, outline=outline, width=2)
    draw.polygon((pt(-0.38, 0.62), pt(-0.22, 0.15), pt(0.22, 0.15), pt(0.38, 0.62)), fill=fill, outline=outline)
    draw.ellipse((pt(-0.32, -0.55), pt(0.32, 0.20)), fill=fill, outline=outline, width=2)
    draw.ellipse((pt(-0.11, -0.76), pt(0.11, -0.54)), fill=fill, outline=outline, width=2)
  elif piece == "Q":
    draw.rectangle((pt(-0.56, 0.62), pt(0.56, 0.80)), fill=fill, outline=outline, width=2)
    crown = (
        pt(-0.42, 0.62), pt(-0.56, -0.42), pt(-0.26, 0.05), pt(0.0, -0.55),
        pt(0.26, 0.05), pt(0.56, -0.42), pt(0.42, 0.62),
    )
    draw.polygon(crown, fill=fill, outline=outline)
  elif piece == "K":
    draw.rectangle((pt(-0.56, 0.62), pt(0.56, 0.80)), fill=fill, outline=outline, width=2)
    body = (pt(-0.42, 0.62), pt(-0.48, -0.18), pt(0.0, -0.38), pt(0.48, -0.18), pt(0.42, 0.62))
    draw.polygon(body, fill=fill, outline=outline)
    draw.rectangle((pt(-0.08, -0.82), pt(0.08, -0.34)), fill=fill, outline=outline, width=2)
    draw.rectangle((pt(-0.26, -0.66), pt(0.26, -0.50)), fill=fill, outline=outline, width=2)


def draw_exact_chessboard(with_pieces=True):
  size, border = 640, 32
  sq = (size - 2 * border) // 8
  img = Image.new("RGB", (size, size), "#5c3a21")
  draw = ImageDraw.Draw(img)
  for r in range(8):
    for c in range(8):
      x0, y0 = border + c * sq, border + r * sq
      draw.rectangle((x0, y0, x0 + sq, y0 + sq), fill="#f0d9b5" if (r + c) % 2 == 0 else "#b58863")
  if with_pieces:
    back = ("R", "N", "B", "Q", "K", "B", "N", "R")
    board = (
        tuple((p, "b") for p in back), tuple(("P", "b") for _ in range(8)),
        (None,) * 8, (None,) * 8, (None,) * 8, (None,) * 8,
        tuple(("P", "w") for _ in range(8)), tuple((p, "w") for p in back),
    )
    for r in range(8):
      for c in range(8):
        if board[r][c]:
          piece, side = board[r][c]
          draw_piece_shape(
              draw, piece, border + c * sq + sq // 2, border + r * sq + sq // 2,
              sq * 0.40, "#ffffff" if side == "w" else "#1f1f1f", "#111111" if side == "w" else "#f5f5f5",
          )
  tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
  img.save(tmp.name, "PNG")
  tmp.close()
  return tmp.name


def generate_cf_image(prompt_text):
  for m in ("@cf/black-forest-labs/flux-2-dev", "@cf/black-forest-labs/flux-1-schnell"):
    try:
      url = "".join([
          "https://",
          "api.",
          "cloudflare.",
          "com",
          f"/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/{m}",
      ])
      body = {"prompt": prompt_text}
      if "schnell" in m:
        body["steps"] = 8
      req = urllib.request.Request(
          url, data=json.dumps(body).encode("utf-8"),
          headers={"Authorization": f"Bearer {CF_API_TOKEN}", "Content-Type": "application/json"},
      )
      res = json.loads(urllib.request.urlopen(req, timeout=35).read().decode("utf-8"))
      tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
      tmp.write(base64.b64decode(res["result"]["image"]))
      tmp.close()
      return tmp.name
    except Exception:
      continue
  raise Exception("Could not generate image—try again in a moment!")


def generate_video_with_sound(txt):
  resp = cloud_client.chat.completions.create(
      model="openai/gpt-oss-120b",
      messages=[
          {"role": "system", "content": "Output two lines separated by ||| : first line is a detailed English image prompt (max 20 words), second line is a short dramatic 1-sentence narration in the user's language (max 15 words)."},
          {"role": "user", "content": txt},
      ],
  )
  parts = next(iter(resp.choices)).message.content.strip().split("|||")
  img_path = generate_cf_image(parts[0].strip())
  narration = parts[1].strip() if len(parts) > 1 else txt

  aud_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
  aud_tmp.close()
  vid_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
  vid_tmp.close()

  async def _tts():
    await edge_tts.Communicate(narration, "en-US-AndrewNeural").save(aud_tmp.name)

  asyncio.run(_tts())
  audio = AudioFileClip(aud_tmp.name)
  dur = max(audio.duration, 3.0)
  base_img = Image.open(img_path).convert("RGB").resize((768, 768), Image.LANCZOS)

  def make_frame(t):
    z = 1.0 + 0.06 * (t / max(dur, 0.1))
    nw, nh = int(768 / z), int(768 / z)
    left, top = (768 - nw) // 2, (768 - nh) // 2
    return np.array(base_img.crop((left, top, left + nw, top + nh)).resize((768, 768), Image.BILINEAR))

  clip = VideoClip(make_frame, duration=dur).with_audio(audio)
  clip.write_videofile(
      vid_tmp.name, fps=24, codec="libx264", audio_codec="aac",
      temp_audiofile=vid_tmp.name + ".m4a", remove_temp=True, logger=None,
  )
  audio.close()
  clip.close()
  return vid_tmp.name


HIDE_CSS = """
body, .gradio-container, gradio-app {
  --body-background-fill: #5c0a14 !important;
  --background-fill-secondary: #5c0a14 !important;
  --border-color-primary: #8a5a00 !important;
  background-color: #5c0a14 !important;
  background-image:
    radial-gradient(circle at 12% 18%, rgba(255, 215, 0, 0.28) 0 18px, transparent 20px),
    radial-gradient(circle at 88% 15%, rgba(22, 163, 74, 0.34) 0 24px, transparent 26px),
    radial-gradient(circle at 7% 55%, rgba(239, 68, 68, 0.35) 0 20px, transparent 22px),
    radial-gradient(circle at 93% 48%, rgba(250, 204, 21, 0.28) 0 16px, transparent 18px),
    radial-gradient(circle at 14% 86%, rgba(22, 163, 74, 0.32) 0 22px, transparent 24px),
    radial-gradient(circle at 86% 84%, rgba(239, 68, 68, 0.35) 0 25px, transparent 27px),
    linear-gradient(160deg, #6b0f1a 0%, #3d060d 100%) !important;
}
.sidebar {
  --background-fill-secondary: #4a0810 !important;
  background-color: #4a0810 !important;
  border-right: 1px solid #8a5a00 !important;
}
.gradio-container::before {
  content: "🔔  🎄  ✨  🔔  🎁  ✨  🔔  🎄  ✨  🔔";
  display: block;
  text-align: center;
  font-size: 20px;
  letter-spacing: 14px;
  padding: 6px 0 2px 0;
}
[data-testid="chatbot"], .bubble-wrap, [role="log"], .chatbot, .chatbot > div {
  background: #111216 !important;
  --background-fill-secondary: #111216 !important;
}
.code_wrap, pre {
  background: #1a1b20 !important;
  border: 1px solid #2e303a !important;
  border-radius: 14px !important;
  padding: 14px 16px !important;
}
#saved-chats-radio, #saved-chats-radio *, .sidebar label, .sidebar span {
  user-select: none !important;
  -webkit-user-select: none !important;
  -moz-user-select: none !important;
  -webkit-touch-callout: none !important;
  -webkit-tap-highlight-color: transparent !important;
}
#saved-chats-radio label::selection, #saved-chats-radio span::selection {
  background: transparent !important;
}
#saved-chats-radio label {
  transition: transform 0.12s ease, background 0.12s ease !important;
}
#saved-chats-radio label.byte-pressing {
  transform: scale(0.97) !important;
  background: rgba(239, 68, 68, 0.32) !important;
}
#storage-bridge, #del-idx-box, #del-trigger-btn {
  position: fixed !important;
  left: -9999px !important;
  top: -9999px !important;
  opacity: 0 !important;
  pointer-events: none !important;
}
"""

HEAD_SCRIPT = """
<script>
(function() {
  let targetIdx = -1;
  let holdTimer = null;
  let pressingEl = null;
  let startX = 0, startY = 0;

  function ensureMenu() {
    let menu = document.getElementById('byte-ctx-menu');
    if (!menu && document.body) {
      menu = document.createElement('div');
      menu.id = 'byte-ctx-menu';
      menu.style.cssText = 'position:fixed;display:none;z-index:999999;background:#1e1f26;border:2px solid #ef4444;border-radius:12px;padding:12px 20px;box-shadow:0 10px 28px rgba(0,0,0,0.85);cursor:pointer;color:#ff6b6b;font-weight:700;font-size:16px;user-select:none;-webkit-user-select:none;';
      menu.textContent = '🗑️ Delete Chat';
      document.body.appendChild(menu);

      const fireDelete = (e) => {
        e.preventDefault();
        e.stopPropagation();
        menu.style.display = 'none';
        if (targetIdx !== -1) {
          const inp = document.querySelector('#del-idx-box textarea, #del-idx-box input');
          const btn = document.querySelector('#del-trigger-btn');
          if (inp && btn) {
            inp.value = String(targetIdx);
            inp.dispatchEvent(new Event('input', { bubbles: true }));
            setTimeout(() => btn.click(), 60);
          }
        }
      };
      menu.addEventListener('touchstart', fireDelete, { passive: false });
      menu.addEventListener('mousedown', fireDelete);
      menu.addEventListener('click', fireDelete);
    }
    return menu;
  }

  function getItemInfo(el) {
    if (!el || !el.closest) return { idx: -1, lbl: null };
    const lbl = el.closest('#saved-chats-radio label');
    if (!lbl) return { idx: -1, lbl: null };
    const all = Array.from(document.querySelectorAll('#saved-chats-radio label'));
    return { idx: all.indexOf(lbl), lbl: lbl };
  }

  function clearPress() {
    clearTimeout(holdTimer);
    if (pressingEl) {
      pressingEl.classList.remove('byte-pressing');
      pressingEl = null;
    }
  }

  function showMenu(x, y, idx) {
    clearPress();
    try { window.getSelection().removeAllRanges(); } catch (e) {}
    const menu = ensureMenu();
    if (!menu) return;
    targetIdx = idx;
    menu.style.left = Math.max(14, Math.min(x, window.innerWidth - 175)) + 'px';
    menu.style.top = Math.max(14, Math.min(y - 28, window.innerHeight - 75)) + 'px';
    menu.style.display = 'block';
  }

  window.addEventListener('selectstart', (e) => {
    if (getItemInfo(e.target).idx !== -1) e.preventDefault();
  }, true);

  window.addEventListener('contextmenu', (e) => {
    const info = getItemInfo(e.target);
    if (info.idx !== -1) {
      e.preventDefault();
      e.stopPropagation();
      showMenu(e.clientX, e.clientY, info.idx);
    }
  }, true);

  window.addEventListener('touchstart', (e) => {
    const menu = ensureMenu();
    if (menu && e.target !== menu) menu.style.display = 'none';
    const info = getItemInfo(e.target);
    if (info.idx !== -1 && e.touches && e.touches.length > 0) {
      clearPress();
      pressingEl = info.lbl;
      pressingEl.classList.add('byte-pressing');
      startX = e.touches[0].clientX;
      startY = e.touches[0].clientY;
      holdTimer = setTimeout(() => showMenu(startX, startY, info.idx), 420);
    }
  }, { capture: true, passive: true });

  window.addEventListener('touchmove', (e) => {
    if (e.touches && e.touches.length > 0) {
      if (Math.abs(e.touches[0].clientX - startX) > 12 || Math.abs(e.touches[0].clientY - startY) > 12) {
        clearPress();
      }
    }
  }, { capture: true, passive: true });

  window.addEventListener('touchend', clearPress, true);
  window.addEventListener('touchcancel', clearPress, true);

  window.addEventListener('mousedown', (e) => {
    const menu = ensureMenu();
    if (menu && e.target !== menu) menu.style.display = 'none';
    if (e.button === 0) {
      const info = getItemInfo(e.target);
      if (info.idx !== -1) {
        clearPress();
        pressingEl = info.lbl;
        pressingEl.classList.add('byte-pressing');
        const mx = e.clientX, my = e.clientY;
        holdTimer = setTimeout(() => showMenu(mx, my, info.idx), 420);
      }
    }
  }, true);
  window.addEventListener('mouseup', clearPress, true);
})();
</script>
"""

initial_chats = make_default_chats()
initial_id = list(initial_chats.keys())[-1]

with gr.Blocks(title="Byte", head=HEAD_SCRIPT) as demo:
  chats_state = gr.State(initial_chats)
  active_id = gr.State(initial_id)
  storage_json = gr.Textbox(value="", elem_id="storage-bridge")
  del_idx_box = gr.Textbox(value="-1", elem_id="del-idx-box")
  del_trigger_btn = gr.Button("Delete", elem_id="del-trigger-btn")

  with gr.Sidebar(label="Nedavno"):
    with gr.Row():
      new_btn = gr.Button("+ New Chat", variant="primary", scale=3)
      clear_all_btn = gr.Button("🗑️ Clear All", variant="stop", scale=2)
    chat_list = gr.Radio(
        choices=get_choices(initial_chats), value=initial_id,
        label="Saved Chats (Hold to Delete 1)", interactive=True, elem_id="saved-chats-radio",
    )

  gr.Markdown("# Byte\n24/7 Cloud AI + Voice + Images + Video")
  chatbot = gr.Chatbot(value=initial_chats[initial_id]["messages"], height=460)
  with gr.Row():
    msg_box = gr.MultimodalTextbox(
        placeholder="Type a message or record voice...", show_label=False, scale=8
    )
    mic_audio = gr.Audio(
        sources=["microphone"], type="filepath", label="🎤 Voice", scale=3
    )
  gr.Markdown("<div style='text-align:center;opacity:0.7;font-size:12px;'>Made by Ramadan Kekić (PCM)</div>")

  def load_from_phone(raw_json):
    try:
      data = json.loads(raw_json) if raw_json else None
      if isinstance(data, dict) and data:
        cid = list(data.keys())[-1]
        return data, cid, data[cid]["messages"], gr.Radio(choices=get_choices(data), value=cid)
    except Exception:
      pass
    d = make_default_chats()
    cid = list(d.keys())[-1]
    return d, cid, list(), gr.Radio(choices=get_choices(d), value=cid)

  def handle_send(message, history, chats, cid):
    if not isinstance(chats, dict) or not chats:
      chats = make_default_chats()
    history = list(history or list())
    txt = message.get("text", "").strip() if isinstance(message, dict) else str(message or "").strip()
    if not txt:
      yield gr.MultimodalTextbox(value=None), history, chats, cid, gr.Radio(choices=get_choices(chats), value=cid), json.dumps(chats)
      return

    if cid not in chats:
      chats[cid] = {"title": "New Chat", "messages": list()}
    if chats[cid]["title"] == "New Chat":
      chats[cid]["title"] = txt[:28]

    history.append({"role": "user", "content": txt})
    history.append({"role": "assistant", "content": ""})
    yield gr.MultimodalTextbox(value=None), history, chats, cid, gr.Radio(choices=get_choices(chats), value=cid), json.dumps(chats)

    low = txt.lower()
    try:
      if any(v in low for v in ("make a video", "create a video", "generate a video", "make a clip", "napravi video", "napravi snimak")):
        history[-1]["content"] = "Generating video with sound..."
        yield gr.MultimodalTextbox(value=None), history, chats, cid, gr.Radio(choices=get_choices(chats), value=cid), json.dumps(chats)
        history[-1]["content"] = {"path": generate_video_with_sound(txt)}
      elif any(w in low for w in ("draw ", "generate image", "generate an image", "make an image", "create an image", "make a picture", "generate a picture", "nacrtaj", "napravi sliku", "generiši sliku")):
        if "chessboard" in low or "chess board" in low or "šahovsku tablu" in low:
          history[-1]["content"] = {"path": draw_exact_chessboard("empty" not in low)}
        else:
          resp = cloud_client.chat.completions.create(
              model="openai/gpt-oss-120b",
              messages=[
                  {"role": "system", "content": "Write a detailed English image prompt, max 25 words."},
                  {"role": "user", "content": txt},
              ],
          )
          history[-1]["content"] = {"path": generate_cf_image(next(iter(resp.choices)).message.content.strip())}
      else:
        msgs = [{"role": "system", "content": get_rules()}]
        for h in history[:-2]:
          t = get_txt(h.get("content", ""))
          if t:
            msgs.append({"role": h["role"], "content": t})
        msgs.append({"role": "user", "content": txt})
        stream = cloud_client.chat.completions.create(model="openai/gpt-oss-120b", messages=msgs, stream=True)
        full_reply = ""
        for chunk in stream:
          delta = next(iter(chunk.choices)).delta.content or ""
          if delta:
            full_reply += delta
            history[-1]["content"] = full_reply
            yield gr.MultimodalTextbox(value=None), history, chats, cid, gr.Radio(choices=get_choices(chats), value=cid), json.dumps(chats)
    except Exception as e:
      history[-1]["content"] = f"Error: {e}"

    chats[cid]["messages"] = [m for m in history if isinstance(m.get("content"), str)]
    yield gr.MultimodalTextbox(value=None), history, chats, cid, gr.Radio(choices=get_choices(chats), value=cid), json.dumps(chats)

  def create_new_chat(chats):
    if not isinstance(chats, dict):
      chats = dict()
    cid = str(uuid.uuid4())[:8]
    chats[cid] = {"title": "New Chat", "messages": list()}
    return list(), chats, cid, gr.Radio(choices=get_choices(chats), value=cid), json.dumps(chats)

  def clear_all_chats():
    chats = make_default_chats()
    cid = list(chats.keys())[-1]
    return list(), chats, cid, gr.Radio(choices=get_choices(chats), value=cid), json.dumps(chats)

  def delete_by_index(idx_str, chats, cid):
    try:
      idx = int(str(idx_str).strip())
      rev_keys = list(reversed(list(chats.keys())))
      if 0 <= idx < len(rev_keys):
        del_cid = rev_keys[idx]
        del chats[del_cid]
        if not chats:
          chats = make_default_chats()
        if cid not in chats:
          cid = list(chats.keys())[-1]
    except Exception:
      pass
    return chats[cid]["messages"], chats, cid, gr.Radio(choices=get_choices(chats), value=cid), json.dumps(chats)

  def switch_chat(selected_id, chats):
    if isinstance(chats, dict) and selected_id in chats:
      return chats[selected_id]["messages"], selected_id
    return list(), selected_id

  demo.load(
      load_from_phone,
      inputs=[storage_json],
      outputs=[chats_state, active_id, chatbot, chat_list],
      js="() => [localStorage.getItem('byte_phone_chats') || '']",
  )
  storage_json.change(
      None,
      inputs=[storage_json],
      outputs=None,
      js="(val) => { if (val) localStorage.setItem('byte_phone_chats', val); }",
  )
  msg_box.submit(handle_send, [msg_box, chatbot, chats_state, active_id], [msg_box, chatbot, chats_state, active_id, chat_list, storage_json])
  mic_audio.stop_recording(transcribe_voice, [mic_audio], [msg_box, mic_audio])
  new_btn.click(create_new_chat, [chats_state], [chatbot, chats_state, active_id, chat_list, storage_json])
  clear_all_btn.click(clear_all_chats, None, [chatbot, chats_state, active_id, chat_list, storage_json])
  del_trigger_btn.click(delete_by_index, [del_idx_box, chats_state, active_id], [chatbot, chats_state, active_id, chat_list, storage_json])
  chat_list.change(switch_chat, [chat_list, chats_state], [chatbot, active_id])

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.getenv("PORT", 7860)),
    css=HIDE_CSS,
)

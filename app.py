"""
MoodLens - Emotion Analysis Web App
====================================
Run this file to start the website.
Then open your browser at: http://localhost:5000
"""

from flask import Flask, request, jsonify, render_template_string
import pickle, os, numpy as np

# Always find models relative to this file, not the working directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
def _p(name): return os.path.join(BASE_DIR, name)

app = Flask(__name__)

# ── Load your 4 model files ──────────────────────────────────────────────────
# These must all be in the SAME folder as this app.py file.

nlp_model  = None
vectorizer = None
hrv_model  = None
le         = None
model_error = None

try:
    nlp_model  = pickle.load(open(_p("nlp_model.pkl"),   "rb"))
    vectorizer = pickle.load(open(_p("vectorizer.pkl"),   "rb"))
    hrv_model  = pickle.load(open(_p("hrv_model.pkl"),    "rb"))
    le         = pickle.load(open(_p("label_encoder.pkl"), "rb"))
    print("✅ All 4 models loaded successfully.")
except FileNotFoundError as e:
    model_error = f"Model file not found: {e} — looked in folder: {BASE_DIR}"
    print(f"⚠️  {model_error}")
except Exception as e:
    model_error = f"Error loading models: {e}"
    print(f"⚠️  {model_error}")


# ── Prediction function (your original code, unchanged) ───────────────────────
def predict_mood(text, SD1, SD2, sampen, higuci):
    # text probs
    text_vec   = vectorizer.transform([text])
    text_probs = nlp_model.predict_proba(text_vec)[0]

    # hrv probs
    hrv_probs  = hrv_model.predict_proba([[SD1, SD2, sampen, higuci]])[0]

    # fusion (60% text, 40% HRV)
    final_probs = 0.6 * text_probs + 0.4 * hrv_probs

    idx = np.argmax(final_probs)
    emotion = le.inverse_transform([idx])[0]

    confidence = float(final_probs[idx])
    return emotion, confidence


# ── Emotion display config ────────────────────────────────────────────────────
EMOTION_CONFIG = {
    "happy":    {"emoji": "😊", "color": "#C4893A", "bg": "#FDF6E7", "bar": "#E8A838", "tip": "You're in a great state. Channel this energy into something meaningful."},
    "sad":      {"emoji": "😔", "color": "#6685A8", "bg": "#EEF3F9", "bar": "#6685A8", "tip": "It's okay to feel this way. Try a short walk or talk to someone you trust."},
    "surprise": {"emoji": "😲", "color": "#8A6DB8", "bg": "#F4EFFA", "bar": "#8A6DB8", "tip": "Something unexpected caught your attention. Take a breath and process it slowly."},
    "angry":    {"emoji": "😠", "color": "#B5624A", "bg": "#FAF0EB", "bar": "#B5624A", "tip": "High energy state detected. Try 5 deep breaths before reacting to anything."},
    "anxious":  {"emoji": "😰", "color": "#5A8A50", "bg": "#EFF5EC", "bar": "#7A9E6A", "tip": "Ground yourself: name 5 things you can see right now. You're safe."},
    "afraid":   {"emoji": "😨", "color": "#A87A6A", "bg": "#F7F0EE", "bar": "#A87A6A", "tip": "Fear is a signal. Identify what's triggering it and take one small safe step."},
}


# ── HTML (entire website in one string) ───────────────────────────────────────
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>MoodLens — Emotion Analysis</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Fraunces:ital,wght@0,300;0,400;0,600;1,300;1,400&family=DM+Sans:wght@300;400;500&display=swap" rel="stylesheet">
<style>
  :root {
    --cream: #FAF8F4;
    --white: #FFFFFF;
    --stone: #E8E4DC;
    --ink: #1C1B18;
    --muted: #6A6860;
    --faint: #A8A59E;
    --accent: #5C8C78;
    --radius: 14px;
    --shadow: 0 2px 20px rgba(0,0,0,0.06);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'DM Sans', sans-serif; background: var(--cream); color: var(--ink); min-height: 100vh; -webkit-font-smoothing: antialiased; }

  .page { max-width: 660px; margin: 0 auto; padding: 48px 24px 80px; }

  /* Header */
  .header { text-align: center; margin-bottom: 48px; }
  .logo { display: inline-flex; align-items: center; gap: 10px; margin-bottom: 26px; }
  .logo-dot { width: 34px; height: 34px; border-radius: 50%; background: linear-gradient(135deg,#6B9E8A,#3D7A65); display:flex; align-items:center; justify-content:center; font-size:17px; }
  .logo-name { font-family:'Fraunces',serif; font-size:21px; font-weight:600; letter-spacing:-0.5px; }
  .header h1 { font-family:'Fraunces',serif; font-size:clamp(32px,6vw,50px); font-weight:300; font-style:italic; line-height:1.15; letter-spacing:-1.5px; margin-bottom:12px; }
  .header h1 strong { font-weight:600; font-style:normal; }
  .header p { font-size:15px; color:var(--muted); line-height:1.7; max-width:400px; margin:0 auto; }

  /* Warning */
  .warning { background:#FEF6EC; border:1px solid #F5D9B0; border-radius:var(--radius); padding:16px 20px; font-size:13px; color:#7A4A1A; line-height:1.65; margin-bottom:24px; }
  .warning strong { display:block; margin-bottom:3px; font-size:14px; }

  /* Cards */
  .card { background:var(--white); border:1px solid var(--stone); border-radius:var(--radius); padding:26px 28px; margin-bottom:14px; box-shadow:var(--shadow); }
  .card-title { font-size:11px; font-weight:500; letter-spacing:1px; color:var(--faint); text-transform:uppercase; margin-bottom:18px; }

  /* Fields */
  .field { margin-bottom:18px; }
  .field:last-child { margin-bottom:0; }
  .field label { display:block; font-size:12px; font-weight:500; color:var(--muted); margin-bottom:6px; letter-spacing:0.3px; }
  .hint { font-size:11px; color:var(--faint); margin-top:4px; }

  textarea, input[type=number] { width:100%; border:1.5px solid var(--stone); border-radius:10px; padding:11px 13px; font-family:'DM Sans',sans-serif; font-size:14px; color:var(--ink); background:var(--cream); outline:none; transition:border-color .2s, box-shadow .2s; }
  textarea { resize:vertical; min-height:84px; line-height:1.6; }
  textarea:focus, input[type=number]:focus { border-color:var(--accent); box-shadow:0 0 0 3px rgba(92,140,120,.12); background:#fff; }

  .hrv-grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  @media(max-width:460px){ .hrv-grid { grid-template-columns:1fr; } }

  /* Slider */
  .slider-row { display:flex; align-items:center; gap:10px; margin-bottom:5px; }
  input[type=range] { -webkit-appearance:none; flex:1; height:4px; border-radius:2px; outline:none; cursor:pointer; background:var(--stone); border:none; padding:0; }
  input[type=range]::-webkit-slider-thumb { -webkit-appearance:none; width:15px; height:15px; border-radius:50%; background:var(--accent); cursor:pointer; box-shadow:0 1px 4px rgba(0,0,0,.2); }
  .sval { min-width:42px; text-align:right; font-size:13px; font-weight:500; }

  /* Button */
  .btn { width:100%; background:var(--ink); color:#fff; border:none; border-radius:12px; padding:16px; font-family:'DM Sans',sans-serif; font-size:15px; font-weight:500; cursor:pointer; transition:opacity .15s, transform .1s; display:flex; align-items:center; justify-content:center; gap:10px; letter-spacing:-0.2px; }
  .btn:hover { opacity:.85; }
  .btn:active { transform:scale(.99); }
  .btn:disabled { opacity:.6; cursor:not-allowed; }

  /* Spinner */
  .spin { width:17px; height:17px; border:2px solid rgba(255,255,255,.3); border-top:2px solid #fff; border-radius:50%; animation:spin .7s linear infinite; display:none; }
  @keyframes spin { to { transform:rotate(360deg); } }

  /* Result */
  #result { display:none; animation:rise .45s cubic-bezier(.22,1,.36,1); }
  @keyframes rise { from{opacity:0;transform:translateY(14px)} to{opacity:1;transform:translateY(0)} }
  .result-inner { border-radius:var(--radius); padding:26px 28px; border:1.5px solid transparent; }
  .result-top { display:flex; align-items:center; gap:18px; margin-bottom:18px; }
  .result-emoji { font-size:54px; line-height:1; filter:drop-shadow(0 2px 8px rgba(0,0,0,.1)); }
  .rlabel { font-size:10px; font-weight:500; letter-spacing:1px; text-transform:uppercase; margin-bottom:3px; }
  .rmood { font-family:'Fraunces',serif; font-size:38px; font-weight:600; line-height:1; letter-spacing:-1px; text-transform:capitalize; }
  .rconf { font-size:13px; color:var(--muted); margin-top:4px; }
  .track { height:6px; border-radius:3px; margin-bottom:16px; background:rgba(0,0,0,.08); }
  .fill { height:100%; border-radius:3px; transition:width 1.1s cubic-bezier(.22,1,.36,1); }
  .tip-label { font-size:10px; font-weight:500; letter-spacing:.8px; text-transform:uppercase; color:var(--faint); margin-bottom:5px; }
  .tip { font-size:13px; color:var(--muted); line-height:1.65; }

  /* History */
  #hist-section { display:none; }
  .hrow { display:flex; align-items:center; gap:12px; padding:10px 0; border-bottom:1px solid var(--stone); animation:rise .3s ease; }
  .hrow:last-child { border-bottom:none; }
  .hemoji { font-size:22px; flex-shrink:0; }
  .hinfo { flex:1; overflow:hidden; }
  .hmood { font-size:13px; font-weight:500; text-transform:capitalize; }
  .htext { font-size:11px; color:var(--faint); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .hright { text-align:right; flex-shrink:0; }
  .hconf { font-size:12px; font-weight:500; }
  .htime { font-size:10px; color:var(--faint); }

  .footer { text-align:center; margin-top:36px; font-size:12px; color:var(--faint); }
</style>
</head>
<body>
<div class="page">

  <div class="header">
    <div class="logo">
      <div class="logo-dot">🌿</div>
      <span class="logo-name">MoodLens</span>
    </div>
    <h1>How are you <strong>feeling</strong><br>right now?</h1>
    <p>Enter your biometric readings and a short note — your emotion is predicted instantly.</p>
  </div>

  {% if model_error %}
  <div class="warning">
    <strong>⚠️ Model files not found</strong>
    {{ model_error }}
  </div>
  {% endif %}

  <!-- Text input -->
  <div class="card">
    <div class="card-title">How you're feeling</div>
    <div class="field">
      <label for="txt">Write a few words about your current state</label>
      <textarea id="txt" placeholder="e.g. I feel anxious and my mind won't stop racing…" rows="3"></textarea>
      <div class="hint">Tip: the more you write, the better the prediction</div>
    </div>
  </div>

  <!-- HRV inputs -->
  <div class="card">
    <div class="card-title">Biometric readings (HRV)</div>
    <div class="hrv-grid">

      <div class="field">
        <label>SD1 — short-term variability</label>
        <div class="slider-row">
          <input type="range" id="sd1s" min="0" max="100" step="0.1" value="30" oninput="sync('sd1',this.value,1)">
          <span class="sval" id="sd1v">30.0</span>
        </div>
        <input type="number" id="sd1" value="30" step="0.1" min="0" oninput="syncN('sd1',this.value,1)" placeholder="e.g. 30.5">
        <div class="hint">Poincaré SD1 (ms)</div>
      </div>

      <div class="field">
        <label>SD2 — long-term variability</label>
        <div class="slider-row">
          <input type="range" id="sd2s" min="0" max="150" step="0.1" value="60" oninput="sync('sd2',this.value,1)">
          <span class="sval" id="sd2v">60.0</span>
        </div>
        <input type="number" id="sd2" value="60" step="0.1" min="0" oninput="syncN('sd2',this.value,1)" placeholder="e.g. 60.2">
        <div class="hint">Poincaré SD2 (ms)</div>
      </div>

      <div class="field">
        <label>SampEn — sample entropy</label>
        <div class="slider-row">
          <input type="range" id="sampens" min="0" max="3" step="0.01" value="1.2" oninput="sync('sampen',this.value,2)">
          <span class="sval" id="sampenv">1.20</span>
        </div>
        <input type="number" id="sampen" value="1.2" step="0.01" min="0" oninput="syncN('sampen',this.value,2)" placeholder="e.g. 1.20">
        <div class="hint">Sample Entropy (0 – 3)</div>
      </div>

      <div class="field">
        <label>Higuchi FD — signal complexity</label>
        <div class="slider-row">
          <input type="range" id="higuicis" min="1" max="2" step="0.001" value="1.5" oninput="sync('higuici',this.value,3)">
          <span class="sval" id="higuiciv">1.500</span>
        </div>
        <input type="number" id="higuici" value="1.5" step="0.001" min="1" oninput="syncN('higuici',this.value,3)" placeholder="e.g. 1.500">
        <div class="hint">Higuchi Fractal Dimension (1 – 2)</div>
      </div>

    </div>
  </div>

  <button class="btn" id="btn" onclick="analyze()">
    <span id="btntxt">Analyze my emotion</span>
    <div class="spin" id="spin"></div>
  </button>

  <!-- Result card -->
  <div id="result" class="card" style="margin-top:14px;padding:0;">
    <div class="result-inner" id="rinner">
      <div class="result-top">
        <div class="result-emoji" id="remoji"></div>
        <div>
          <div class="rlabel" id="rlabel">Detected Emotion</div>
          <div class="rmood" id="rmood">—</div>
          <div class="rconf" id="rconf"></div>
        </div>
      </div>
      <div class="track"><div class="fill" id="rfill" style="width:0%"></div></div>
      <div class="tip-label">Insight</div>
      <div class="tip" id="rtip"></div>
    </div>
  </div>

  <!-- History -->
  <div id="hist-section" class="card" style="margin-top:14px;">
    <div class="card-title">Recent analyses</div>
    <div id="hlist"></div>
  </div>

  <div class="footer">MoodLens · running locally on your PC</div>
</div>

<script>
const CFG = {{ emotion_config | tojson }};
const hist = [];

function sync(key, val, dp) {
  document.getElementById(key).value = parseFloat(val).toFixed(dp);
  document.getElementById(key+'v').textContent = parseFloat(val).toFixed(dp);
}
function syncN(key, val, dp) {
  document.getElementById(key+'s').value = val;
  document.getElementById(key+'v').textContent = parseFloat(val||0).toFixed(dp);
}

async function analyze() {
  const btn = document.getElementById('btn');
  const spin = document.getElementById('spin');
  const btntxt = document.getElementById('btntxt');

  const sd1     = parseFloat(document.getElementById('sd1').value);
  const sd2     = parseFloat(document.getElementById('sd2').value);
  const sampen  = parseFloat(document.getElementById('sampen').value);
  const higuici = parseFloat(document.getElementById('higuici').value);
  const text    = document.getElementById('txt').value.trim();

  if ([sd1,sd2,sampen,higuici].some(v => isNaN(v))) {
    alert('Please fill in all four biometric values.'); return;
  }

  btn.disabled = true;
  spin.style.display = 'block';
  btntxt.textContent = 'Analyzing…';

  try {
    const res  = await fetch('/predict', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({text, sd1, sd2, sampen, higuici})
    });
    const data = await res.json();
    if (data.error) { alert('Prediction error: ' + data.error); return; }
    showResult(data, text);
  } catch(e) {
    alert('Cannot reach the server. Make sure app.py is still running.');
  } finally {
    btn.disabled = false;
    spin.style.display = 'none';
    btntxt.textContent = 'Analyze again';
  }
}

function showResult(data, text) {
  const mood = data.emotion.toLowerCase().trim();
  const cfg  = CFG[mood] || {emoji:'🤔', color:'#888', bg:'#F5F5F2', bar:'#888', tip:'Analysis complete.'};
  const conf = Math.round((data.confidence || 0.8) * 100);
  const now  = new Date().toLocaleTimeString('en',{hour:'2-digit',minute:'2-digit'});

  document.getElementById('remoji').textContent = cfg.emoji;
  document.getElementById('rmood').textContent  = mood.charAt(0).toUpperCase()+mood.slice(1);
  document.getElementById('rconf').textContent  = conf+'% confidence';
  document.getElementById('rtip').textContent   = cfg.tip;
  document.getElementById('rlabel').style.color = cfg.color;

  const ri = document.getElementById('rinner');
  ri.style.background   = cfg.bg;
  ri.style.borderColor  = cfg.bar+'55';

  const fill = document.getElementById('rfill');
  fill.style.background = cfg.bar;
  fill.style.width = '0%';
  setTimeout(() => fill.style.width = conf+'%', 60);

  document.getElementById('result').style.display = 'block';
  document.getElementById('result').scrollIntoView({behavior:'smooth', block:'nearest'});

  hist.unshift({mood, emoji:cfg.emoji, color:cfg.color, conf, text:text||'(no text)', time:now});
  renderHist();
}

function renderHist() {
  const sec  = document.getElementById('hist-section');
  const list = document.getElementById('hlist');
  if (!hist.length) { sec.style.display='none'; return; }
  sec.style.display = 'block';
  list.innerHTML = hist.slice(0,8).map(e=>`
    <div class="hrow">
      <div class="hemoji">${e.emoji}</div>
      <div class="hinfo">
        <div class="hmood" style="color:${e.color}">${e.mood.charAt(0).toUpperCase()+e.mood.slice(1)}</div>
        <div class="htext">${e.text}</div>
      </div>
      <div class="hright">
        <div class="hconf" style="color:${e.color}">${e.conf}%</div>
        <div class="htime">${e.time}</div>
      </div>
    </div>`).join('');
}

document.addEventListener('keydown', e => { if(e.ctrlKey && e.key==='Enter') analyze(); });
</script>
</body>
</html>
"""


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def home():
    return render_template_string(HTML, model_error=model_error, emotion_config=EMOTION_CONFIG)


@app.route("/predict", methods=["POST"])
def predict():
    if None in (nlp_model, vectorizer, hrv_model, le):
        return jsonify({"error": model_error or "One or more model files failed to load."})

    data = request.get_json()
    try:
        text    = str(data.get("text", ""))
        sd1     = float(data["sd1"])
        sd2     = float(data["sd2"])
        sampen  = float(data["sampen"])
        higuici = float(data["higuici"])
    except (KeyError, ValueError) as e:
        return jsonify({"error": f"Invalid input: {e}"})

    try:
        emotion, confidence = predict_mood(text, sd1, sd2, sampen, higuici)
        return jsonify({"emotion": str(emotion), "confidence": round(confidence, 3)})
    except Exception as e:
        return jsonify({"error": str(e)})


# ── Start ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print()
    print("=" * 52)
    print("   🌿  MoodLens is starting...")
    print("=" * 52)
    if None not in (nlp_model, vectorizer, hrv_model, le):
        print("   ✅  All 4 models loaded")
    else:
        print("   ⚠️   One or more models missing — check file names")
    print()
    print("   🌐  Website: http://localhost:5000")
    print("   🛑  To stop: press Ctrl+C or close this window")
    print("=" * 52)
    print()

    import webbrowser, threading
    threading.Timer(1.2, lambda: webbrowser.open("http://localhost:5000")).start()
    app.run(debug=False, port=5000)
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="MuuPredict · Peso Bovino", page_icon="🐄", layout="centered")
art = joblib.load("modelo_bovino.joblib")
modelo, rmse = art["modelo"], art["rmse"]

# ---------- Estilo: fondo de manchas de vaca ----------
MANCHAS = (
    "url(\"data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='420' height='420'>"
    "<rect width='420' height='420' fill='%23fbf8f1'/>"
    "<path fill='%23222' d='M40 30c40-25 95-5 90 35s-40 30-55 55-60 10-55-30 0-45 20-60z'/>"
    "<path fill='%23222' d='M260 20c45-10 90 20 80 55s-55 20-70 45-50-5-45-40 5-50 35-60z'/>"
    "<path fill='%23222' d='M170 170c30-30 90-20 95 20s-25 45-55 65-75 5-70-35 10-30 30-50z'/>"
    "<path fill='%23222' d='M20 270c30-15 70 0 65 30s-30 40-55 35-35-50-10-65z'/>"
    "<path fill='%23222' d='M320 260c35-15 85 10 80 50s-45 55-80 45-40-75 0-95z'/>"
    "<path fill='%23222' d='M150 360c25-10 55 5 50 25s-30 30-50 25-25-40 0-50z'/>"
    "</svg>\")"
)
st.markdown(f"""
<style>
.stApp {{ background-image: {MANCHAS}; background-size: 420px; }}
.block-container {{
  background: rgba(255,255,255,.94); border-radius: 22px; padding: 2rem 2.2rem 2.5rem;
  margin-top: 2rem; box-shadow: 0 10px 35px rgba(0,0,0,.25); border: 3px solid #2b2b2b;
}}
h1, h2, h3 {{ color: #3b2a1a !important; }}
.block-container label, .block-container label p, [data-testid="stWidgetLabel"] p,
[data-testid="stMarkdownContainer"] p, .stRadio div[role="radiogroup"] p,
[data-testid="stTickBarMin"], [data-testid="stTickBarMax"] {{ color: #2b2b2b !important; }}
.stSelectbox div[data-baseweb="select"] > div, .stNumberInput input {{
  background:#ffffff !important; color:#2b2b2b !important; }}
.hero {{ text-align:center; margin-bottom: .5rem; }}
.hero .emoji {{ font-size: 4rem; line-height: 1; }}
.hero h1 {{ margin: .2rem 0 0; font-size: 2.3rem; }}
.hero p {{ color:#6b5a48; margin:.3rem 0 0; }}
.badge {{ display:inline-block; background:#f4c7c3; color:#7a2e2a; border-radius:999px;
  padding:.2rem .8rem; font-size:.8rem; font-weight:600; margin:.6rem .2rem 0; }}
[data-testid="stForm"] {{ border: 2px dashed #c9b8a3; border-radius: 16px; background:#fffdf8; }}
.stButton button, [data-testid="stFormSubmitButton"] button {{
  background:#2b2b2b !important; color:#fff !important; border-radius:999px !important;
  font-size:1.1rem !important; padding:.6rem 1.4rem !important; width:100%; border:none !important; }}
[data-testid="stFormSubmitButton"] button:hover {{ background:#e07a73 !important; }}
.resultado, .resultado * {{ color:#2b2b2b !important; }}
.resultado {{ text-align:center; background:linear-gradient(135deg,#fff4e6,#fde2df);
  border:3px solid #2b2b2b; border-radius:20px; padding:1.4rem; margin-top:1rem; }}
.resultado .kg {{ font-size:3.4rem; font-weight:800; color:#2b2b2b; line-height:1.1; }}
.resultado .rango {{ color:#6b5a48; font-size:1.05rem; }}
.chips span {{ display:inline-block; background:#f1ebe1; color:#2b2b2b !important; border-radius:10px; padding:.3rem .7rem;
  margin:.2rem; font-size:.85rem; }}
.aviso {{ border-radius:14px; padding:.9rem 1.1rem; margin-top:.8rem; color:#2b2b2b !important;
  border:2px solid #2b2b2b; font-size:1rem; }}
.aviso b {{ color:#2b2b2b !important; }}
.aviso.san {{ background:#fff3cd; }}
.aviso.ali {{ background:#e3f2e1; }}
.pie, .pie * {{ color:#6b5a48 !important; font-size:.85rem; text-align:center; margin-top:1.2rem; }}
.hero p {{ color:#6b5a48 !important; }}
.stApp, .stApp p, .stApp span, .stApp label {{ color-scheme: light; }}
</style>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="hero">
  <div class="emoji">🐄</div>
  <h1>MuuPredict</h1>
  <p>Proyecta el peso de tu ternero a los 18 meses desde el día en que nace</p>
  <span class="badge">🤖 {art['nombre']}</span>
  <span class="badge">🎯 Error ±{rmse:.0f} kg</span>
  <span class="badge">📊 R² {art['r2']:.2f}</span>
</div>
""", unsafe_allow_html=True)

RAZAS_PADRE = ["Brahman", "Charolais", "Angus", "Nelore", "Simmental", "Gyr", "Girolando"]
RAZAS_MADRE = ["Brahman", "Pardo Suizo", "Criollo", "Mestizo", "Gyr", "Girolando"]

with st.form("datos"):
    st.markdown("### 🧬 Genética de los padres")
    c1, c2 = st.columns(2)
    raza_p = c1.selectbox("🐂 Raza del padre", RAZAS_PADRE)
    raza_m = c2.selectbox("🐄 Raza de la madre", RAZAS_MADRE)
    peso_p = c1.slider("Peso del padre (kg)", 650, 950, 800, 10)
    peso_m = c2.slider("Peso de la madre (kg)", 400, 600, 490, 10)
    partos = st.slider("Número de partos de la madre", 1, 10, 3)

    st.markdown("### 🍼 Datos al nacer")
    c1, c2 = st.columns(2)
    sexo = c1.radio("Sexo de la cría", ["♀ Hembra", "♂ Macho"], horizontal=True)
    parto = c2.radio("Tipo de parto", ["Normal", "Asistido"], horizontal=True)
    peso_n = c1.number_input("Peso al nacer (kg)", 26.0, 42.0, 31.0, 0.5)
    alt = c2.number_input("Altura a la cruz (cm)", 65.0, 82.0, 67.0, 0.5)

    st.markdown("### 🌿 Manejo y nutrición")
    alim = st.select_slider("Sistema de alimentación", [1, 2, 3], 2, format_func={
        1: "🌾 Pasto nativo", 2: "🌱 Pasto mejorado", 3: "🌱 + 🥣 Concentrado"}.get)
    c1, c2 = st.columns(2)
    gdp = c1.number_input("Ganancia diaria, primeros 60 días (kg/día)", 0.25, 1.0, 0.6, 0.01)
    san = c2.radio("💉 Control sanitario", ["Estricto", "Irregular"], horizontal=True)
    enviar = st.form_submit_button("🔮 Predecir peso")

if enviar:
    x = pd.DataFrame([{
        "Raza_Padre": raza_p, "Raza_Madre": raza_m,
        "Peso_Padre_Kg": peso_p, "Peso_Madre_Kg": peso_m, "Edad_Madre_Partos": partos,
        "Sexo_Cria": int("Macho" in sexo), "Peso_Nacimiento_Kg": peso_n,
        "Altura_Cruz_Nac_Cm": alt, "Tipo_Parto": int(parto == "Asistido"),
        "Sistema_Alimentacion": alim, "Ganancia_Diaria_Est": gdp,
        "Control_Sanitario": int(san == "Estricto"),
    }])
    p = float(modelo.predict(x)[0])
    st.markdown(f"""
    <div class="resultado">
      <div>Peso estimado a los 18 meses</div>
      <div class="kg">{p:.0f} kg</div>
      <div class="rango">Rango probable: <b>{p - rmse:.0f} – {p + rmse:.0f} kg</b></div>
      <div class="chips"><span>🐂 {raza_p}</span><span>🐄 {raza_m}</span>
      <span>{sexo}</span><span>🍼 {peso_n:.1f} kg al nacer</span></div>
    </div>""", unsafe_allow_html=True)
    if san == "Irregular":
        p2 = float(modelo.predict(x.assign(Control_Sanitario=1))[0])
        st.markdown(f'<div class="aviso san">💉 Con control sanitario estricto podría llegar a '
                    f'<b>{p2:.0f} kg</b> (+{p2 - p:.0f} kg).</div>', unsafe_allow_html=True)
    if alim < 3:
        p3 = float(modelo.predict(x.assign(Sistema_Alimentacion=3))[0])
        st.markdown(f'<div class="aviso ali">🥣 Con pasto mejorado + concentrado se estimarían '
                    f'<b>{p3:.0f} kg</b> (+{p3 - p:.0f} kg).</div>', unsafe_allow_html=True)

st.markdown('<div class="pie">Proyecto de Inteligencia Artificial · UNAH Campus Comayagua · '
            'Modelo entrenado con datos simulados calibrados con parámetros zootécnicos.</div>',
            unsafe_allow_html=True)

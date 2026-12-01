"""Medellín Housing Lab: inferencia únicamente, sin reentrenamiento."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Medellín Housing Lab', page_icon='🏠', layout='wide')
MODEL_PATH = Path(__file__).resolve().parent / 'modelo_regresion.joblib'
FEATURES = ['area_construida', 'estrato', 'habitaciones', 'banos', 'parqueaderos', 'antiguedad',
            'piso', 'ascensor', 'balcon', 'piscina', 'vigilancia', 'administracion', 'distancia_metro',
            'tipo_propiedad', 'sector', 'estado_propiedad']

# 1. Diseño visual
st.markdown('''
<style>
.stApp { background: #F1F5F9; color: #0F172A; }
.block-container { max-width: 1150px; padding-top: 2rem; padding-bottom: 2rem; }
.hero {
    background: linear-gradient(120deg, #0F172A 0%, #1E3A8A 60%, #0D9488 130%);
    border-radius: 22px; padding: clamp(22px, 4vw, 42px); color: white;
    margin-bottom: 20px; box-shadow: 0 12px 30px rgba(15,23,42,.12);
}
.hero h1 { color: white !important; font-size: clamp(2rem, 4vw, 3rem); margin: 6px 0; padding: 0; }
.hero p { color: #DBEAFE; font-size: 1.05rem; margin: 8px 0 18px; }
.hero-kicker { color: #BFDBFE; font-size: .76rem; letter-spacing: 2px; font-weight: 700; }
.chip { display: inline-block; background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.2);
    color: white; border-radius: 30px; padding: 6px 12px; margin: 3px 5px 3px 0; font-size: .8rem; }
[data-testid="stForm"] { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 18px;
    padding: 22px; box-shadow: 0 5px 18px rgba(15,23,42,.05); }
.section-label { color: #0F172A; font-size: 1.05rem; font-weight: 750; padding-bottom: 10px;
    margin-bottom: 12px; border-bottom: 2px solid #DBEAFE; }
[data-testid="stWidgetLabel"] p { font-weight: 600; }
[data-testid="stFormSubmitButton"] button { background: linear-gradient(100deg,#1D4ED8,#2563EB);
    border: none; border-radius: 12px; min-height: 52px; color: white; font-weight: 700;
    box-shadow: 0 5px 12px rgba(37,99,235,.22); }
[data-testid="stFormSubmitButton"] button:hover { background: #1E40AF; color: white; }
[data-testid="stFormSubmitButton"] button:focus-visible { outline: 3px solid #0D9488; outline-offset: 3px; }
.result-card { color: white; border-radius: 18px; padding: 24px; min-height: 150px;
    box-shadow: 0 8px 22px rgba(15,23,42,.12); margin-bottom: 8px; overflow-wrap: anywhere; }
.result-main { background: linear-gradient(135deg,#0F172A,#1E3A8A); }
.result-secondary { background: linear-gradient(135deg,#115E59,#0D9488); }
.result-label { font-size: .8rem; font-weight: 700; letter-spacing: 1px; color: #E0F2FE; }
.result-value { font-size: clamp(1.55rem,3vw,2.5rem); font-weight: 800; margin: 12px 0 5px; line-height: 1.2; }
.result-note { color: #E2E8F0; font-size: .85rem; }
.footer { text-align: center; font-size: .83rem; color: #475569; padding: 10px 0; }
</style>
''', unsafe_allow_html=True)

# 2. Carga del modelo
@st.cache_resource
def cargar_modelo(ruta, modificacion):
    # Cargar exclusivamente el archivo confiable exportado en Colab.
    return joblib.load(ruta)

st.markdown('''
<div class="hero">
    <div class="hero-kicker">REAL ESTATE · DATA SCIENCE</div>
    <h1>🏙️ Medellín Housing Lab</h1>
    <p>Estima el valor de una vivienda a partir de sus características.</p>
    <span class="chip">📊 Regresión lineal múltiple</span>
    <span class="chip">🤖 Machine Learning</span>
    <span class="chip">📍 Medellín, Colombia</span>
</div>
''', unsafe_allow_html=True)

st.info('ℹ️ Proyecto educativo con datos sintéticos. Las estimaciones no son avalúos ni precios reales del mercado inmobiliario.')

if not MODEL_PATH.is_file():
    st.error('Falta modelo_regresion.joblib. Ejecuta la sección 15 del notebook en Colab, descarga el archivo y súbelo a la raíz del repositorio junto con app.py.')
    st.stop()

try:
    modelo = cargar_modelo(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    if list(modelo.feature_names_in_) != FEATURES:
        raise ValueError('Las columnas del modelo no coinciden con la aplicación.')
except Exception as exc:
    st.error('No se pudo cargar el modelo. Comprueba el archivo exportado y las versiones de requirements.txt.')
    st.caption(str(exc))
    st.stop()

# 3. Información general (fuera del formulario para actualizar campos condicionales)
st.subheader('📍 Información de la propiedad')
c1, c2 = st.columns(2)
with c1:
    tipo = st.selectbox('🏢 Tipo de propiedad', ['Apartamento', 'Casa'])
    sector = st.selectbox('📍 Sector', ['Belén', 'El Poblado', 'Laureles-Estadio', 'Robledo', 'Buenos Aires', 'La América'])
with c2:
    estado = st.selectbox('✨ Estado de conservación', ['Bueno', 'Nuevo', 'Por remodelar'])
    estrato = st.selectbox('🏘️ Estrato socioeconómico', list(range(1, 7)), index=4)

# 4. Formulario de características
with st.form('vivienda'):
    st.subheader('🏠 Características de la vivienda')
    a, b, c = st.columns(3, gap='medium')
    with a:
        st.markdown('<div class="section-label">📐 Dimensiones y espacios</div>', unsafe_allow_html=True)
        area = st.number_input('📏 Área construida (m²)', 30.0, 320.0, 150.0, step=5.0)
        habitaciones = st.number_input('🛏️ Habitaciones', 1, 6, 3)
        banos = st.number_input('🚿 Baños', 1, 5, 2)
        parqueaderos = st.number_input('🚗 Parqueaderos', 0, 3, 1)
    with b:
        st.markdown('<div class="section-label">🏗️ Edificación y ubicación</div>', unsafe_allow_html=True)
        antiguedad = st.number_input('📅 Antigüedad (años)', 0, 50, 0 if estado == 'Nuevo' else 10,
                                     key=f'antiguedad_{estado}')
        piso = 0 if tipo == 'Casa' else st.number_input('🏢 Piso', 1, 18, 4)
        administracion = 0 if tipo == 'Casa' else st.number_input('💳 Administración mensual (COP)', 0, 2_000_000, 400_000, step=10_000)
        distancia = st.number_input('🚇 Distancia al metro (km)', .1, 4.5, 1.2, step=.1)
    with c:
        st.markdown('<div class="section-label">✨ Servicios y comodidades</div>', unsafe_allow_html=True)
        ascensor = False if tipo == 'Casa' else st.checkbox('🛗 Ascensor', value=True)
        balcon = st.checkbox('🌇 Balcón', value=True)
        piscina = False if tipo == 'Casa' else st.checkbox('🏊 Piscina')
        vigilancia = False if tipo == 'Casa' else st.checkbox('🛡️ Vigilancia', value=True)
        if tipo == 'Casa':
            st.caption('🏡 En casas se asigna cero a piso, administración y servicios comunes, según el escenario simulado.')
    st.markdown('---')
    enviar = st.form_submit_button('🔍 Calcular precio estimado', type='primary', use_container_width=True)

# 5. Inferencia y presentación del resultado
def cop(valor):
    return '$' + f'{valor:,.0f}'.replace(',', '.')

if enviar:
    if estado == 'Nuevo' and antiguedad > 1:
        st.warning('Una vivienda nueva tiene máximo un año de antigüedad en el escenario de entrenamiento. Revisa la entrada.')
        st.stop()

    entrada = pd.DataFrame([{
        'area_construida': area, 'estrato': estrato, 'habitaciones': habitaciones,
        'banos': banos, 'parqueaderos': parqueaderos, 'antiguedad': antiguedad,
        'piso': piso, 'ascensor': int(ascensor), 'balcon': int(balcon),
        'piscina': int(piscina), 'vigilancia': int(vigilancia),
        'administracion': administracion, 'distancia_metro': distancia,
        'tipo_propiedad': tipo, 'sector': sector, 'estado_propiedad': estado
    }], columns=FEATURES)

    try:
        precio = float(modelo.predict(entrada)[0])
    except Exception as exc:
        st.error(f'No fue posible generar una predicción: {exc}')
        st.stop()

    if not np.isfinite(precio) or precio <= 0:
        st.warning('El modelo produjo una estimación no válida. Revisa las características; la regresión no garantiza precios positivos.')
        st.stop()

    st.divider()
    st.subheader('📊 Resultado de la estimación')
    m1, m2 = st.columns(2)
    with m1:
        st.markdown(f'''
        <div class="result-card result-main">
            <div class="result-label">💰 PRECIO ESTIMADO</div>
            <div class="result-value">{cop(precio)}</div>
            <div class="result-note">Pesos colombianos (COP)</div>
        </div>
        ''', unsafe_allow_html=True)
    with m2:
        st.markdown(f'''
        <div class="result-card result-secondary">
            <div class="result-label">📏 PRECIO POR M²</div>
            <div class="result-value">{cop(precio / area)}</div>
            <div class="result-note">COP por metro cuadrado construido</div>
        </div>
        ''', unsafe_allow_html=True)
    st.caption('Estimación puntual del pipeline entrenado en Colab; no incluye intervalo de incertidumbre.')
    with st.expander('🔬 Ver las variables enviadas al modelo'):
        st.dataframe(entrada.T.rename(columns={0: 'Valor'}).astype(str), use_container_width=True)

st.divider()
st.markdown('''<div class="footer">🤖 Medellín Housing Lab · Proyecto educativo de Machine Learning<br>
Imputación · StandardScaler · OneHotEncoder · LinearRegression<br>
Inferencia sin reentrenamiento</div>''', unsafe_allow_html=True)

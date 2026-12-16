"""Interfaz Streamlit: clasificacion de prendas y busqueda por similitud textual."""
from pathlib import Path
import joblib,numpy as np,pandas as pd,streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from src.pipeline import transform_text
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='H&M | ACA 1',page_icon='👗',layout='wide')
st.title('H&M | Inteligencia de catálogo de moda')
st.caption('ACA N° 1 · Clasificación de prendas y productos similares · No es recomendación personalizada por cliente')
@st.cache_resource
def get_bundle():return joblib.load(ROOT/'artifacts/models.joblib')
@st.cache_data
def get_catalog():return pd.read_csv(ROOT/'artifacts/catalogo_demo.csv',dtype={'article_id':str}).fillna('')
if not (ROOT/'artifacts/models.joblib').exists():
 st.error('Faltan modelos. Ejecuta primero: python -m src.train --data data/articles.csv');st.stop()
bundle=get_bundle();catalog=get_catalog()
model_name=st.selectbox('Modelo predictivo',list(bundle['models']),index=list(bundle['models']).index(bundle['winner']))
with st.form('predict'):
 c1,c2=st.columns(2)
 with c1:
  name=st.text_input('Nombre de la prenda','Cotton T-shirt')
  color=st.selectbox('Color',sorted(catalog.colour_group_name.unique()),index=0)
 with c2:
  desc=st.text_area('Descripción','Soft cotton short-sleeved T-shirt with round neckline.')
  appearance=st.selectbox('Patrón / apariencia',sorted(catalog.graphical_appearance_name.unique()),index=0)
 k=st.slider('Número de productos similares',3,10,5)
 submitted=st.form_submit_button('Predecir y buscar similares',type='primary')
if submitted:
 if not (name.strip() or desc.strip()):st.warning('Ingresa un nombre o una descripción.');st.stop()
 text=f'{name} {desc} color {color} patron {appearance}'
 x=transform_text([text],bundle['vectorizer'],bundle['reducer'])
 model=bundle['models'][model_name]
 predicted=model.predict(x)[0]
 st.success(f'Grupo de prenda predicho: **{predicted}**')
 if hasattr(model,'predict_proba'):
  probs=model.predict_proba(x)[0];top=np.argsort(probs)[::-1][:5]
  st.subheader('Probabilidades por categoría (estimaciones del modelo)')
  st.bar_chart(pd.DataFrame({'categoria':model.classes_[top],'probabilidad':probs[top]}).set_index('categoria'))
 st.subheader('Productos de catálogo similares')
 # Limita a 3000 candidatos de la clase predicha para respuesta rapida en Streamlit.
 candidates=catalog[catalog.garment_group_name==predicted].head(3000).copy()
 if candidates.empty:st.info('Sin productos de referencia en esta categoria.')
 else:
  emb=transform_text(candidates.text.tolist(),bundle['vectorizer'],bundle['reducer'])
  scores=cosine_similarity(x,emb)[0];idx=np.argsort(scores)[::-1][:k]
  result=candidates.iloc[idx][['article_id','prod_name','colour_group_name','garment_group_name']].copy()
  result['similitud_coseno']=np.round(scores[idx],3)
  st.dataframe(result,hide_index=True,use_container_width=True)
 st.info('La similitud es entre descripciones y atributos del catálogo. No predice compras ni preferencias individuales.')
if (ROOT/'reports/metricas.csv').exists():
 st.divider();st.subheader('Evaluación comparativa')
 metrics=pd.read_csv(ROOT/'reports/metricas.csv')
 st.dataframe(metrics,hide_index=True,use_container_width=True)
 st.bar_chart(metrics[metrics.conjunto=='prueba'].set_index('modelo')[['f1_macro','accuracy','balanced_accuracy']])
 st.caption('El modelo predeterminado se selecciona usando validación, no el conjunto de prueba.')

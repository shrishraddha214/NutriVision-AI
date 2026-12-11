# NutriVision AI - 80 class Streamlit app
import os, json, time, difflib, base64
import pandas as pd
import streamlit as st
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
from nutrition.personalization import calculate_bmi,get_bmi_category,calculate_daily_calories,calculate_meal_percentage
from nutrition.meal_history import initialize_database,save_meal,get_meal_history,clear_meal_history

st.set_page_config(page_title='NutriVision AI',page_icon='🥗',layout='wide')
BASE=os.getenv('NUTRIVISION_BASE', os.path.dirname(os.path.abspath(__file__)))
MODEL=os.path.join(BASE,'model','best_model_80.pth'); MAP=os.path.join(BASE,'model','class_mapping_80.json')
IFCT=os.path.join(BASE,'data','index.csv'); RECIPES=os.path.join(BASE,'data','recipe_database.json'); GUIDES=os.path.join(BASE,'recipe_guides.json')

# ---------- Single consolidated dark theme (replaces all previous light-theme blocks) ----------
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700;12..96,800&family=Figtree:wght@400;500;600;700&family=Noto+Sans+Devanagari:wght@400;500;600;700;800&display=swap');
:root{
  --bg:#171321;--surface:#211B30;--surface2:#2B2240;--line:#3a2f55;
  --mango:#FFB84D;--coral:#FF7185;--turq:#54DBC8;--purple:#A98BFF;
  --text:#FFF7EF;--muted:#B9AECB;--faint:#8c80a3;
  --display:'Bricolage Grotesque','Noto Sans Devanagari',sans-serif;--body:'Figtree','Noto Sans Devanagari',sans-serif;
  color-scheme:dark;
}
/* ----- base canvas ----- */
html,body{background:var(--bg)!important}
:root{--page-bg:none;--page-glow:rgba(255,184,77,.20);--page-tint:linear-gradient(135deg,rgba(255,184,77,.30),rgba(120,40,110,.40))}
.stApp{background:radial-gradient(900px 520px at 88% -8%,var(--page-glow),transparent 62%),var(--page-tint),linear-gradient(rgba(23,19,33,.50),rgba(23,19,33,.80)),var(--page-bg) center/cover fixed,var(--bg)!important;color:var(--text)!important;font-family:var(--body)!important}
[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stMainBlockContainer"]{background:transparent!important;color:var(--text)!important;font-family:var(--body)!important}
/* ----- heading motion: letter wave for page titles, gentle float for section headings ----- */
@keyframes nv-wave{0%,55%,100%{transform:translateY(0)}27%{transform:translateY(-9px)}}
@keyframes nv-gentle-float{0%,100%{transform:translateY(0)}50%{transform:translateY(-6px)}}
.wv{display:inline-block;animation:nv-wave 2.8s ease-in-out infinite;animation-delay:calc(var(--i)*.07s)}
.section-heading{animation:nv-gentle-float 4.6s ease-in-out infinite}
.hero-heading{animation:nv-gentle-float 5s ease-in-out infinite}
.block-container{max-width:1420px;padding-top:2.2rem;padding-bottom:3rem}
header[data-testid="stHeader"],[data-testid="stToolbar"]{background:transparent!important}
[data-testid="stHeader"] *{color:var(--text)!important}
h1,h2,h3,h4,[data-testid="stMarkdownContainer"] h3{font-family:var(--display)!important;color:var(--text)!important}
[data-testid="stMarkdownContainer"],[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li,[data-testid="stMarkdownContainer"] span,[data-testid="stMarkdownContainer"] strong{color:var(--text)}
.stCaption,[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:var(--muted)!important}
a{color:var(--turq)!important}
::selection{background:var(--coral);color:#fff}
/* ----- sidebar ----- */
[data-testid="stSidebar"],[data-testid="stSidebar"]>div{background:linear-gradient(180deg,#241a38 0%,#1b1429 100%)!important;color:var(--text)!important}
[data-testid="stSidebar"]{border-right:1px solid var(--line)}
[data-testid="stSidebar"] .block-container{padding:1.5rem 1rem}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] span,[data-testid="stSidebar"] label,[data-testid="stSidebar"] small{color:var(--text)}
.brand{text-align:center;padding:10px 4px 26px}
.brand-mark{font-size:30px;background:linear-gradient(135deg,var(--mango),var(--coral));-webkit-background-clip:text;background-clip:text;color:transparent}
.brand-name{font-family:var(--display);font-size:30px;font-weight:800;letter-spacing:-.5px;color:var(--text)}
.brand-caption{font-size:10px;letter-spacing:2px;color:var(--turq);margin-top:4px;font-weight:600}
.nav-label{font-size:10px;letter-spacing:1.8px;color:var(--faint);font-weight:700;margin:0 0 10px 12px}
[data-testid="stRadio"] label{font-weight:600!important;color:var(--text)!important;border-radius:12px;padding:6px 10px;transition:background .2s,transform .2s}
[data-testid="stSidebar"] [data-testid="stRadio"]>div{gap:5px}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:var(--surface2);transform:translateX(3px)}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked){background:linear-gradient(90deg,#ff718533,#a98bff33);box-shadow:inset 3px 0 0 var(--coral)}
[data-testid="stRadio"] label p{color:var(--text)!important}
.sidebar-note{margin-top:60px;background:linear-gradient(145deg,var(--surface2),#34234f);border:1px solid var(--line);border-radius:18px;padding:22px 14px;text-align:center;color:var(--text)}
.sidebar-note .leaf{font-size:27px;color:var(--turq)}
.sidebar-note p{font-size:12px;color:var(--muted);margin-bottom:0}
.profile-mini{border-top:1px solid var(--line);margin-top:22px;padding:16px 8px;font-size:13px}
.profile-mini span{color:var(--mango);font-size:11px}
/* ----- page typography ----- */
.page-kicker{font-size:11px;letter-spacing:2px;font-weight:700;color:var(--turq);margin-bottom:8px}
.page-title{font-family:var(--display);font-size:40px;line-height:1.1;font-weight:800;letter-spacing:-1px;color:var(--text)}
.page-subtitle{color:var(--muted);font-size:15px;margin:8px 0 25px}
.section-heading{font-family:var(--display);font-size:24px;font-weight:700;color:var(--text);margin:30px 0 4px}
.section-help{color:var(--muted);font-size:13px;margin-bottom:14px}
.welcome-line{font-size:16px;margin:18px 0;color:var(--muted)}.welcome-line b{color:var(--mango)}
/* ----- overview food gallery ----- */
.overview-food-gallery{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:18px 0 8px}
.overview-food-card{overflow:hidden;border:1px solid rgba(255,255,255,.12);border-radius:16px;background:rgba(255,255,255,.04);transition:transform .25s,box-shadow .25s}
.overview-food-card:hover{transform:translateY(-4px);box-shadow:0 14px 30px #0007}
.overview-food-card img{display:block;width:100%;height:150px;object-fit:cover}
.overview-food-card div{padding:10px 12px;color:var(--text);font-size:.86rem;font-weight:600}
@media(max-width:700px){.overview-food-gallery{grid-template-columns:1fr}.overview-food-card img{height:180px}}
/* ----- hero ----- */
.hero-banner{position:relative;min-height:270px;border-radius:26px;padding:36px 42px;background:linear-gradient(90deg,rgba(35,20,52,.96) 0%,rgba(59,31,92,.86) 48%,rgba(88,37,79,.48) 100%),url('https://images.unsplash.com/photo-1546069901-ba9599a7e63c?auto=format&fit=crop&w=1800&q=85') center/cover;display:flex;align-items:center;justify-content:space-between;overflow:hidden;margin-bottom:26px;border:1px solid #ffffff1a;box-shadow:0 18px 50px #0006}
.hero-banner:before{content:"";position:absolute;right:-60px;top:-80px;width:340px;height:340px;border-radius:50%;background:radial-gradient(circle,#ffb84d55,transparent 65%)}
.hero-copy{max-width:600px;position:relative;z-index:1}
.hero-eyebrow{font-size:11px;letter-spacing:2px;color:var(--mango);font-weight:700}
.hero-heading{font-family:var(--display);font-size:44px;font-weight:800;line-height:1.05;letter-spacing:-1.2px;color:var(--text);margin:12px 0}
.hero-description{color:#f1e2e6;max-width:470px;font-size:15px}
.chip-row{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}
.chip{font-size:12px;font-weight:600;padding:6px 13px;border-radius:99px;color:#1a1326;transition:transform .2s}
.chip:hover{transform:translateY(-2px)}
.chip.c1{background:var(--mango)}.chip.c2{background:var(--turq)}.chip.c3{background:var(--coral)}.chip.c4{background:var(--purple)}
.hero-food{position:relative;width:230px;height:200px;margin-right:4%;z-index:1;flex-shrink:0}
.hero-food .plate{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:120px;filter:drop-shadow(0 16px 18px #0007);animation:bob 5s ease-in-out infinite}
.hero-food .orb{position:absolute;font-size:34px;filter:drop-shadow(0 6px 8px #0006)}
.hero-food .o1{top:-6px;left:6px}.hero-food .o2{top:10px;right:-4px}.hero-food .o3{bottom:-4px;left:-6px}.hero-food .o4{bottom:6px;right:8px}
@keyframes bob{0%,100%{transform:translateY(0) rotate(-2deg)}50%{transform:translateY(-10px) rotate(2deg)}}
/* ----- cards ----- */
.metric-card,.panel,.action-panel{position:relative;background:var(--surface);border:1px solid var(--line);border-radius:18px;padding:19px 20px;min-height:125px;box-shadow:0 8px 24px #0004;margin-bottom:12px;overflow:hidden;transition:transform .25s ease,box-shadow .25s ease,border-color .25s ease}
.metric-card:before,.action-panel:before{content:"";position:absolute;left:0;top:0;height:4px;width:100%;background:var(--ac,var(--mango))}
.metric-card:hover,.panel:hover,.action-panel:hover{transform:translateY(-4px);box-shadow:0 14px 32px #0007;border-color:var(--ac,var(--purple))}
.ac-mango{--ac:var(--mango)}.ac-coral{--ac:var(--coral)}.ac-turq{--ac:var(--turq)}.ac-purple{--ac:var(--purple)}
.metric-top{display:flex;justify-content:space-between;align-items:center;color:var(--muted);font-size:12px;font-weight:600}
.metric-icon{color:var(--ac,var(--mango));font-size:20px;font-weight:800}
.metric-value{font-family:var(--display);font-size:28px;font-weight:800;color:var(--text);margin:10px 0 3px}
.metric-note{font-size:12px;color:var(--faint)}
.panel{min-height:160px;background:linear-gradient(160deg,var(--surface),var(--surface2))}
.panel-title{font-size:14px;font-weight:700;color:var(--mango);margin-bottom:16px}
.big-number{font-family:var(--display);font-size:32px;font-weight:800;color:var(--text)}
.big-number span{font-size:13px;color:var(--muted);font-weight:500;font-family:var(--body)}
.progress-track{height:12px;background:#120e1c;border-radius:20px;margin:16px 0 10px;overflow:hidden;box-shadow:inset 0 1px 3px #0008}
.progress-fill{height:100%;background:linear-gradient(90deg,var(--mango),var(--coral));border-radius:20px;transition:width .8s ease}
.muted-line{font-size:12px;color:var(--muted)}
.profile-facts{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px}
.profile-facts span{display:block;font-size:11px;color:var(--muted)}.profile-facts b{font-size:15px;color:var(--text)}
.action-panel{min-height:110px}.action-panel b{color:var(--text)}
.action-icon{color:var(--ac,var(--mango));font-size:26px;font-weight:800}
.action-panel p{font-size:13px;color:var(--muted);margin:5px 0 0}
.period-note{padding:12px 15px;background:var(--surface2);border:1px solid var(--line);border-left:4px solid var(--turq);border-radius:12px;font-size:13px;color:var(--muted);margin:12px 0 18px}
.period-note b{color:var(--text)}
.empty-state{background:var(--surface);border:1px dashed #5b4a80;border-radius:20px;text-align:center;padding:45px 20px;color:var(--muted)}
.empty-icon{font-size:38px;color:var(--coral)}.empty-state b{display:block;font-size:18px;color:var(--text);margin:10px}.empty-state p{font-size:13px;max-width:470px;margin:auto}
/* macro split bar */
.macro-bar{display:flex;height:16px;border-radius:99px;overflow:hidden;background:#120e1c;margin:10px 0 8px}
.macro-bar i{display:block;height:100%;transition:width .8s ease}
.macro-legend{display:flex;flex-wrap:wrap;gap:16px;font-size:12px;color:var(--muted)}
.macro-legend b{color:var(--text)}.macro-legend em{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
/* ----- buttons ----- */
.stButton>button,.stFormSubmitButton>button,.stDownloadButton>button{background:var(--surface2)!important;color:var(--text)!important;border:1px solid var(--line)!important;border-radius:12px!important;font-weight:600!important;transition:transform .2s,box-shadow .2s,border-color .2s,background .2s!important}
.stButton>button:hover,.stFormSubmitButton>button:hover{border-color:var(--turq)!important;color:var(--turq)!important;transform:translateY(-2px);box-shadow:0 8px 20px #0006}
.stButton>button:active,.stFormSubmitButton>button:active{transform:translateY(0) scale(.98)}
.stButton>button[kind="primary"],.stFormSubmitButton>button[kind="primary"]{background:linear-gradient(135deg,var(--mango),var(--coral))!important;color:#26121f!important;border:none!important;font-weight:700!important;box-shadow:0 8px 22px #ff718540}
.stButton>button[kind="primary"]:hover,.stFormSubmitButton>button[kind="primary"]:hover{color:#26121f!important;box-shadow:0 12px 28px #ff718570;filter:brightness(1.06)}
.stButton>button[kind="primary"] p,.stFormSubmitButton>button[kind="primary"] p{color:#26121f!important}
/* ----- inputs ----- */
[data-testid="stWidgetLabel"] p,.stTextInput label,.stNumberInput label,.stSelectbox label,.stFileUploader label,.stRadio label,.stCheckbox label{color:var(--text)!important;font-weight:600!important}
.stTextInput input,.stNumberInput input,.stTextArea textarea,[data-baseweb="input"] input,[data-baseweb="textarea"] textarea{background:var(--surface2)!important;color:var(--text)!important;-webkit-text-fill-color:var(--text)!important;border-radius:10px!important}
[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="select"]>div{background:var(--surface2)!important;border-color:var(--line)!important;border-radius:10px!important;color:var(--text)!important}
[data-baseweb="input"]:focus-within,[data-baseweb="select"]>div:focus-within{border-color:var(--purple)!important;box-shadow:0 0 0 3px #a98bff33!important}
[data-baseweb="select"] *{color:var(--text)!important}[data-baseweb="select"] svg{fill:var(--mango)!important}
[data-baseweb="popover"],[data-baseweb="popover"]>div,[data-baseweb="menu"],[data-baseweb="list"],[role="listbox"]{background:var(--surface2)!important;color:var(--text)!important;border:1px solid var(--line);border-radius:12px}
[role="option"]{background:transparent!important;color:var(--text)!important}[role="option"] *{color:var(--text)!important}
[role="option"]:hover,[role="option"][aria-selected="true"]{background:#a98bff33!important}
.stNumberInput button{background:var(--surface)!important;color:var(--text)!important;border-color:var(--line)!important}
.stTextInput input::placeholder{color:var(--faint)!important;-webkit-text-fill-color:var(--faint)!important}
[data-testid="stFileUploaderDropzone"]{background:var(--surface)!important;border:2px dashed #6c55a0!important;border-radius:18px!important;transition:border-color .2s,background .2s}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--mango)!important;background:var(--surface2)!important}
[data-testid="stFileUploaderDropzone"] *{color:var(--text)!important}
[data-testid="stFileUploaderDropzone"] button{background:var(--surface2)!important;border:1px solid var(--line)!important}
[data-testid="stFileUploader"] small{color:var(--muted)!important}
/* horizontal radio (dashboard period) as pills */
.stMain [data-testid="stRadio"][role="radiogroup"] label,.stMain div[role="radiogroup"] label{background:var(--surface);border:1px solid var(--line);padding:7px 16px}
.stMain div[role="radiogroup"] label:has(input:checked){background:linear-gradient(135deg,#ffb84d33,#ff718533);border-color:var(--mango)}
/* ----- feedback, status, data ----- */
[data-testid="stAlert"]{background:var(--surface2)!important;border:1px solid var(--line)!important;border-radius:14px!important;color:var(--text)!important}
[data-testid="stAlert"] p,[data-testid="stAlert"] span,[data-testid="stAlert"] div{color:var(--text)!important}
[data-testid="stToast"],[data-testid="stToastContainer"]>div{background:var(--surface2)!important;color:var(--text)!important;border:1px solid var(--turq)!important;border-radius:14px!important;box-shadow:0 12px 30px #000a!important}
[data-testid="stToast"] *{color:var(--text)!important}
.stProgress>div>div{background:#120e1c!important;border-radius:20px}
.stProgress>div>div>div>div{background:linear-gradient(90deg,var(--turq),var(--purple))!important;border-radius:20px}
[data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid var(--line);border-radius:14px;overflow:hidden;background:var(--surface)!important}
[data-testid="stMetric"]{background:var(--surface2);border:1px solid var(--line);border-radius:14px;padding:12px 14px}
[data-testid="stMetricLabel"] *{color:var(--muted)!important}[data-testid="stMetricValue"]{color:var(--mango)!important;font-family:var(--display)}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:var(--line)!important;border-radius:18px!important;background:var(--surface)}
[data-testid="stCode"],.stCodeBlock,pre,code{background:#120e1c!important;color:var(--turq)!important;border-radius:12px}
.stTabs [data-baseweb="tab-list"]{gap:8px}
.stTabs [data-baseweb="tab"]{background:var(--surface2);border-radius:10px 10px 0 0;color:var(--text)}
.stSpinner>div{border-top-color:var(--coral)!important}
/* ----- expanders ----- */
[data-testid="stExpander"]{background:var(--surface)!important;border:1px solid var(--line)!important;border-radius:16px!important;overflow:hidden}
[data-testid="stExpander"] details,[data-testid="stExpander"] details>summary,[data-testid="stExpander"] [data-testid="stExpanderDetails"]{background:transparent!important;color:var(--text)!important}
[data-testid="stExpander"] summary{transition:background .2s}[data-testid="stExpander"] summary:hover{background:var(--surface2)!important}
[data-testid="stExpander"] summary p,[data-testid="stExpander"] summary span,[data-testid="stExpander"] summary svg{color:var(--mango)!important;font-weight:600}
[data-testid="stExpander"] p,[data-testid="stExpander"] li,[data-testid="stExpander"] span{color:var(--text)}
/* ----- chat ----- */
[data-testid="stChatMessage"]{background:var(--surface)!important;border:1px solid var(--line)!important;border-radius:18px!important;padding:14px 16px!important;margin:10px 0!important}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]){background:linear-gradient(135deg,#3a2358,#4a2a5e)!important;border-color:var(--purple)!important}
[data-testid="stChatMessage"] *{color:var(--text)!important;-webkit-text-fill-color:var(--text)!important}
[data-testid="stChatMessage"] pre,[data-testid="stChatMessage"] code{background:#120e1c!important;color:var(--turq)!important;-webkit-text-fill-color:var(--turq)!important}
[data-testid="stBottom"],[data-testid="stBottom"]>div,[data-testid="stBottomBlockContainer"]{background:transparent!important}
[data-testid="stChatInput"],[data-testid="stChatInput"]>div{background:var(--surface2)!important;border-color:var(--line)!important;border-radius:16px!important;box-shadow:none!important}
[data-testid="stChatInput"]:focus-within{box-shadow:0 0 0 3px #a98bff33!important}
[data-testid="stChatInput"] textarea{background:transparent!important;color:var(--text)!important;-webkit-text-fill-color:var(--text)!important;caret-color:var(--mango)!important}
[data-testid="stChatInput"] textarea::placeholder{color:var(--faint)!important;-webkit-text-fill-color:var(--faint)!important;opacity:1!important}
[data-testid="stChatInput"] button{background:linear-gradient(135deg,var(--mango),var(--coral))!important;border:none!important;border-radius:12px!important}
[data-testid="stChatInput"] button svg{fill:#26121f!important;color:#26121f!important}
/* ----- moving food strip at the bottom of every page ----- */
.food-run{position:fixed;left:0;right:0;bottom:0;height:52px;overflow:hidden;pointer-events:none;z-index:5;-webkit-mask-image:linear-gradient(90deg,transparent,#000 8%,#000 92%,transparent);mask-image:linear-gradient(90deg,transparent,#000 8%,#000 92%,transparent)}
.food-run-track{display:flex;align-items:center;width:max-content;height:100%;animation:nv-run 38s linear infinite}
.food-run-track span{font-size:30px;margin:0 24px;display:inline-block;filter:drop-shadow(0 4px 6px #0008);animation:nv-hop 2.2s ease-in-out infinite;animation-delay:calc(var(--d)*.25s)}
@keyframes nv-run{from{transform:translateX(0)}to{transform:translateX(-50%)}}
@keyframes nv-hop{0%,100%{transform:translateY(0) rotate(-4deg)}50%{transform:translateY(-8px) rotate(4deg)}}
.block-container{padding-bottom:6rem!important}
/* ----- responsive + motion ----- */
@media(max-width:800px){.page-title{font-size:30px}.hero-banner{padding:26px;flex-direction:column;align-items:flex-start;gap:10px}.hero-heading{font-size:32px}.hero-food{width:160px;height:140px;margin:0}.hero-food .plate{font-size:84px}.hero-food .orb{font-size:24px}.profile-facts{grid-template-columns:1fr 1fr}.block-container{padding-left:1rem;padding-right:1rem}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>''',unsafe_allow_html=True)
# ---------- Language support: English / हिन्दी ----------
# UI text is translated from a fixed dictionary (fast, offline, accurate). Nutrition numbers and ML code are untouched.
import re as _re
if 'lang' not in st.session_state: st.session_state['lang']='English'
def is_hi(): return st.session_state.get('lang')=='हिन्दी'
_PER={'today':'आज','last 7 days':'पिछले 7 दिन','last 30 days':'पिछले 30 दिन'}
HI_EXACT={
'Overview':'ओवरव्यू','Analyze Food':'भोजन विश्लेषण','Nutrition Dashboard':'पोषण डैशबोर्ड','Meal History':'भोजन इतिहास','About':'परिचय',
'Name':'नाम','Age':'उम्र','Weight (kg)':'वज़न (kg)','Height (cm)':'ऊँचाई (cm)','Gender':'लिंग','Female':'महिला','Male':'पुरुष','Activity level':'गतिविधि स्तर',
'Sedentary':'कम सक्रिय','Light':'हल्का','Moderate':'मध्यम','Active':'सक्रिय','Very active':'बहुत सक्रिय',
'Today':'आज','Last 7 days':'पिछले 7 दिन','Last 30 days':'पिछले 30 दिन','Reporting period':'रिपोर्ट की अवधि',
'Energy':'ऊर्जा','Protein':'प्रोटीन','Carbohydrates':'कार्बोहाइड्रेट','Fat':'वसा','Confidence':'विश्वास स्तर',
'Preparation':'तैयारी','Cooking':'पकाना','Total time':'कुल समय','Servings':'सर्विंग',
'Food':'भोजन','Confidence (%)':'विश्वास (%)','Portion (g)':'मात्रा (g)','Calories (kcal)':'कैलोरी (kcal)','Protein (g)':'प्रोटीन (g)','Carbs (g)':'कार्ब्स (g)','Fat (g)':'वसा (g)','Daily target (%)':'दैनिक लक्ष्य (%)','Saved at':'सेव का समय',
}
HI_PHRASES=[
('NUTRITION, MADE CLEAR','पोषण, अब सरल'),('WORKSPACE','वर्कस्पेस'),('Healthy choices.<br>Happier you.','सेहतमंद चुनाव।<br>खुशहाल आप।'),
('Understand what is on your plate.','जानिए आपकी थाली में क्या है।'),('Create a profile to personalize your nutrition insights.','अपनी पोषण जानकारी को निजी बनाने के लिए प्रोफ़ाइल बनाएँ।'),('Daily target ·','दैनिक लक्ष्य ·'),
('YOUR PERSONAL NUTRITION SPACE','आपकी अपनी पोषण दुनिया'),('Eat well. Understand better.','अच्छा खाएँ। बेहतर समझें।'),('A thoughtful way to understand what is on your plate.','अपनी थाली को समझने का एक समझदार तरीका।'),
('Good food starts<br>with understanding.','अच्छा खाना समझ से<br>शुरू होता है।'),('Recognise Indian meals, explore nutrition and build mindful habits — one plate at a time.','भारतीय खाने को पहचानें, पोषण जानें और सेहतमंद आदतें बनाएँ — एक-एक थाली के साथ।'),
('Photo recognition','फ़ोटो पहचान'),('IFCT 2017 nutrition','IFCT 2017 पोषण'),('Cooking guides','पकाने की गाइड'),('AI assistant','AI सहायक'),
('Fresh ingredients','ताज़ी सामग्री'),('Balanced meals','संतुलित भोजन'),('Mindful choices','सोच-समझकर चुनाव'),
('Get started','शुरू करें'),('Create your nutrition profile to calculate a personalized daily calorie estimate.','अपनी दैनिक कैलोरी का अनुमान पाने के लिए पोषण प्रोफ़ाइल बनाएँ।'),
('Create my profile','मेरी प्रोफ़ाइल बनाएँ'),('Please enter your name.','कृपया अपना नाम लिखें।'),
('Daily calorie target','दैनिक कैलोरी लक्ष्य'),('Estimated from your profile','आपकी प्रोफ़ाइल से अनुमानित'),('Calories logged today','आज दर्ज की गई कैलोरी'),('From meals you have saved','आपके सेव किए गए भोजन से'),
('Protein logged today','आज दर्ज प्रोटीन'),('Across today’s saved meals','आज के सेव किए गए भोजन में'),
('Your nutrition at a glance','एक नज़र में आपका पोषण'),('Only meals saved in NutriVision are included in these totals.','इन आँकड़ों में केवल NutriVision में सेव किए गए भोजन शामिल हैं।'),
('Daily calorie progress','दैनिक कैलोरी प्रगति'),('of daily target','दैनिक लक्ष्य का'),('kcal remaining','kcal शेष'),('kcal consumed','kcal खाई गई'),('of target','लक्ष्य का'),
('Your profile','आपकी प्रोफ़ाइल'),('<span>Category</span>','<span>श्रेणी</span>'),('<span>Activity</span>','<span>गतिविधि</span>'),
('Underweight','कम वज़न'),('Normal weight','सामान्य वज़न'),('Normal','सामान्य'),('Overweight','अधिक वज़न'),('Obese','मोटापा'),
('Make your next move','अगला कदम उठाएँ'),('Analyze a meal','भोजन का विश्लेषण करें'),('Upload a food photo and estimate its nutrition.','खाने की फ़ोटो अपलोड करें और उसका पोषण जानें।'),
('Go to food analysis','भोजन विश्लेषण पर जाएँ'),('Explore your dashboard','अपना डैशबोर्ड देखें'),('Understand your logged meals and nutrition trends.','अपने दर्ज किए भोजन और पोषण के रुझान समझें।'),('Open nutrition dashboard','पोषण डैशबोर्ड खोलें'),
('FOOD RECOGNITION','भोजन पहचान'),('Analyze your food','अपने भोजन का विश्लेषण करें'),('Upload a photo, confirm the detected dish and explore its estimated nutrition.','फ़ोटो अपलोड करें, पहचानी गई डिश की पुष्टि करें और उसका अनुमानित पोषण देखें।'),
('01 · Upload your meal','01 · अपना भोजन अपलोड करें'),('Use a clear image with one main dish for the most reliable prediction.','सबसे भरोसेमंद नतीजे के लिए एक मुख्य डिश वाली साफ़ फ़ोटो लें।'),
('Uploaded food image','अपलोड की गई फ़ोटो'),('Ready for analysis?','विश्लेषण के लिए तैयार?'),('NutriVision uses your trained EfficientNet-B0 model to rank the most likely food classes.','NutriVision आपके ट्रेन किए गए EfficientNet-B0 मॉडल से सबसे संभावित भोजन श्रेणियाँ चुनता है।'),
('Analyze food image','फ़ोटो का विश्लेषण करें'),('EfficientNet-B0 is analyzing your image…','EfficientNet-B0 आपकी फ़ोटो का विश्लेषण कर रहा है…'),
('02 · Recognition result','02 · पहचान का नतीजा'),('Detected food','पहचाना गया भोजन'),('Top model prediction','मॉडल का शीर्ष अनुमान'),('Model prediction score','मॉडल का अनुमान स्कोर'),
('Recognition model','पहचान मॉडल'),('Trained image classifier','ट्रेन किया हुआ इमेज क्लासिफ़ायर'),('View top 5 predictions','शीर्ष 5 अनुमान देखें'),
('Cooking & preparation','पकाना और तैयारी'),('A cooking guide for the food recognised by NutriVision.','NutriVision द्वारा पहचाने गए भोजन की पकाने की गाइड।'),
('No guide entry was found for','इसके लिए कोई गाइड नहीं मिली:'),('Check that recipe_guides.json is saved at:','जाँचें कि recipe_guides.json यहाँ सेव है:'),('Loaded cooking guides:','लोड की गई गाइड:'),
(' — recipe & preparation details',' — रेसिपी और तैयारी का विवरण'),
('Source: 6000+ Indian Food Recipes Dataset, Mendeley Data (CC BY 4.0). The recipe title may describe a regional or preparation variation.','स्रोत: 6000+ Indian Food Recipes Dataset, Mendeley Data (CC BY 4.0)। रेसिपी का शीर्षक किसी क्षेत्रीय या अलग तरीके का हो सकता है।'),
('Source: NutriVision curated guide. Ingredient quantities and timings are practical estimates.','स्रोत: NutriVision की तैयार की हुई गाइड। सामग्री की मात्रा और समय व्यावहारिक अनुमान हैं।'),
('**Ingredients & quantities**','**सामग्री और मात्रा**'),('**Preparation steps**','**बनाने की विधि**'),('Dataset recipe:','डेटासेट रेसिपी:'),('Dataset source:','डेटासेट स्रोत:'),
('03 · Portion and nutrition','03 · मात्रा और पोषण'),('Enter the approximate edible portion you plan to eat.','आप जितना खाने वाले हैं उसकी अनुमानित मात्रा लिखें।'),('Portion size (grams)','मात्रा (ग्राम में)'),
('Calculate nutrition','पोषण निकालें'),('Calculating nutrition…','पोषण निकाला जा रहा है…'),('Estimated protein','अनुमानित प्रोटीन'),('Estimated carbohydrates','अनुमानित कार्बोहाइड्रेट'),('Estimated total fat','अनुमानित कुल वसा'),
('Where the energy comes from','ऊर्जा कहाँ से आती है'),('Calorie share by macronutrient','मैक्रोन्यूट्रिएंट के हिसाब से कैलोरी हिस्सा'),
('Calculation source:','गणना का स्रोत:'),('Prototype recipe + IFCT 2017','प्रोटोटाइप रेसिपी + IFCT 2017'),('IFCT exact match','IFCT सटीक मिलान'),('IFCT name match','IFCT नाम मिलान'),('IFCT alias match','IFCT वैकल्पिक नाम मिलान'),('IFCT fuzzy match','IFCT अनुमानित मिलान'),('Class fallback estimate','श्रेणी-आधारित अनुमान'),
('Save this meal','यह भोजन सेव करें'),('Meal saved to your history.','भोजन आपकी हिस्ट्री में सेव हो गया।'),('saved to your meal history','आपकी भोजन हिस्ट्री में सेव हुआ'),
('Nutrition values are estimates. The app prioritizes prototype recipe + IFCT 2017, then IFCT matching, then a clearly labeled class-level fallback estimate.','पोषण मान अनुमान हैं। ऐप पहले प्रोटोटाइप रेसिपी + IFCT 2017, फिर IFCT मिलान, और अंत में साफ़ लेबल वाला श्रेणी-स्तर का अनुमान इस्तेमाल करता है।'),
('YOUR PROGRESS','आपकी प्रगति'),('Nutrition dashboard','पोषण डैशबोर्ड'),('A clear view of what you have logged, with each number tied to a selected time period.','आपने जो दर्ज किया उसकी साफ़ तस्वीर, हर संख्या चुनी हुई अवधि के साथ।'),
('No meals logged yet','अभी तक कोई भोजन दर्ज नहीं'),('Analyze a food and choose “Save this meal”. Your dashboard will build from those saved records.','किसी भोजन का विश्लेषण करें और “यह भोजन सेव करें” चुनें। आपका डैशबोर्ड उन्हीं रिकॉर्ड से बनेगा।'),
('Meals logged','दर्ज भोजन'),('Calories consumed','खाई गई कैलोरी'),('Sum of saved meals','सेव किए गए भोजन का योग'),('Protein consumed','लिया गया प्रोटीन'),('Carbohydrates consumed','लिए गए कार्बोहाइड्रेट'),
('Compared with your estimated daily calorie target.','आपके अनुमानित दैनिक कैलोरी लक्ष्य से तुलना।'),('Macronutrient breakdown','मैक्रोन्यूट्रिएंट का विवरण'),
('Total grams from meals saved during the selected period. These are intake totals, not recommended targets.','चुनी गई अवधि में सेव किए गए भोजन से कुल ग्राम। ये खाई गई मात्रा के योग हैं, सुझाए गए लक्ष्य नहीं।'),
('No meals were saved during this period.','इस अवधि में कोई भोजन सेव नहीं हुआ।'),
('Important: NutriVision counts only meals that you analyze and save. It does not automatically know about food eaten but not logged.','ज़रूरी: NutriVision केवल वही भोजन गिनता है जिसका आप विश्लेषण करके सेव करते हैं। जो खाना दर्ज नहीं किया गया उसकी जानकारी इसे अपने आप नहीं होती।'),
('YOUR FOOD JOURNAL','आपकी भोजन डायरी'),('Meal history','भोजन इतिहास'),('Review the meals you have analyzed and saved in NutriVision.','NutriVision में आपके विश्लेषण और सेव किए गए भोजन देखें।'),
('No saved meals yet. Visit Analyze Food to get started.','अभी कोई सेव किया हुआ भोजन नहीं है। शुरू करने के लिए “भोजन विश्लेषण” पर जाएँ।'),('Search saved meals','सेव किए भोजन खोजें'),('Type a food name…','भोजन का नाम लिखें…'),
('Manage meal history','इतिहास प्रबंधित करें'),('This permanently clears all saved meal records from the local NutriVision database.','यह लोकल NutriVision डेटाबेस से सभी सेव रिकॉर्ड हमेशा के लिए हटा देगा।'),('Clear entire meal history','पूरा भोजन इतिहास हटाएँ'),
('YOUR NUTRITION ASSISTANT','आपका पोषण सहायक'),('Ask NutriVision AI','NutriVision AI से पूछें'),('Get explanations about meals, calories, macronutrients and general nutrition.','भोजन, कैलोरी, मैक्रोन्यूट्रिएंट और सामान्य पोषण के बारे में जानकारी पाएँ।'),
('Gemini API is not configured in this Streamlit process.','इस Streamlit प्रोसेस में Gemini API सेट नहीं है।'),('Set GEMINI_API_KEY, then restart Streamlit from the same terminal.','GEMINI_API_KEY सेट करें, फिर उसी टर्मिनल से Streamlit दोबारा चलाएँ।'),
('Current NutriVision context','मौजूदा NutriVision संदर्भ'),('Ask about your meal, calories, macros or healthier alternatives…','अपने भोजन, कैलोरी, मैक्रो या सेहतमंद विकल्पों के बारे में पूछें…'),
('Gemini API quota/rate limit reached. Food recognition and nutrition still work without Gemini.','Gemini API की कोटा/रेट सीमा पूरी हो गई। Gemini के बिना भी भोजन पहचान और पोषण काम करते हैं।'),
('Gemini is temporarily unavailable.','Gemini अभी कुछ समय के लिए उपलब्ध नहीं है।'),('Clear AI conversation','AI बातचीत साफ़ करें'),('Gemini configuration/request failed.','Gemini कॉन्फ़िगरेशन/रिक्वेस्ट विफल रही।'),
('PROJECT INFORMATION','प्रोजेक्ट की जानकारी'),('About NutriVision','NutriVision के बारे में'),('An AI-powered Indian food recognition and nutrition estimation system.','AI आधारित भारतीय भोजन पहचान और पोषण अनुमान प्रणाली।'),
('Food classes','भोजन श्रेणियाँ'),('EfficientNet-B0 classifier','EfficientNet-B0 क्लासिफ़ायर'),('IFCT records','IFCT रिकॉर्ड'),('Indian Food Composition Tables','भारतीय खाद्य संरचना तालिकाएँ'),('Guides mapped to model classes','मॉडल श्रेणियों से जुड़ी गाइड'),
('System architecture','सिस्टम आर्किटेक्चर'),('Technology stack','टेक्नोलॉजी स्टैक'),('AI responsibilities','AI की ज़िम्मेदारियाँ'),
('EfficientNet-B0 performs food image classification. IFCT 2017 supports ingredient-level nutrition calculations. Gemini is used only as the conversational assistant and does not perform food recognition.','EfficientNet-B0 भोजन की फ़ोटो पहचानता है। IFCT 2017 सामग्री के स्तर पर पोषण की गणना में मदद करता है। Gemini केवल बातचीत वाले सहायक के रूप में इस्तेमाल होता है और भोजन की पहचान नहीं करता।'),
('Nutrition values are estimates for the selected portion and are not medical advice.','पोषण मान चुनी गई मात्रा के अनुमान हैं और चिकित्सीय सलाह नहीं हैं।'),
('NutriVision could not load.','NutriVision लोड नहीं हो सका।'),
]
HI_REGEX=[
(r'^For (\d+) g portion$', r'\1 g की मात्रा के लिए'),
(r'^In (today|last 7 days|last 30 days)$', lambda m:'अवधि: '+_PER[m.group(1)]),
(r'^Total in (today|last 7 days|last 30 days)$', lambda m:'कुल · '+_PER[m.group(1)]),
(r'Welcome back, <b>(.*?)</b>', r'वापसी पर स्वागत है, <b>\1</b>'),
(r'Showing saved meals from <b>(.*?)</b> to <b>(.*?)</b>\. All totals below use this period\.', r'<b>\1</b> से <b>\2</b> तक के सेव किए गए भोजन दिखाए जा रहे हैं। नीचे के सभी योग इसी अवधि के हैं।'),
(r'This portion represents approximately \*\*(.*?)%\*\* of your estimated daily calorie requirement\.', r'यह मात्रा आपकी अनुमानित दैनिक कैलोरी ज़रूरत का लगभग **\1%** है।'),
(r'^(\d+) saved meal record\(s\) shown\.$', r'\1 सेव रिकॉर्ड दिखाए गए।'),
(r'^(\d+|—) min$', r'\1 मिनट'),
]
_PH=sorted(HI_PHRASES,key=lambda p:-len(p[0]))
def tr(x):
    if not isinstance(x,str) or not is_hi(): return x
    if x.lstrip().startswith('<style'): return x
    if x in HI_EXACT: return HI_EXACT[x]
    for p,r in HI_REGEX: x=_re.sub(p,r,x)
    for en,hi in _PH:
        if en in x: x=x.replace(en,hi)
    return x
HI_FOOD={'aloo gobi':'आलू गोभी','aloo methi':'आलू मेथी','aloo mutter':'आलू मटर','aloo paratha':'आलू पराठा','amritsari kulcha':'अमृतसरी कुलचा','anda curry':'अंडा करी','balushahi':'बालूशाही','banana chips':'केले के चिप्स','besan laddu':'बेसन लड्डू','bhindi masala':'भिंडी मसाला','biryani':'बिरयानी','boondi laddu':'बूंदी लड्डू','chaas':'छाछ','chana masala':'चना मसाला','chapati':'चपाती','chicken pizza':'चिकन पिज़्ज़ा','chicken wings':'चिकन विंग्स','chikki':'चिक्की','chivda':'चिवड़ा','chole bhature':'छोले भटूरे','dabeli':'दाबेली','dal khichdi':'दाल खिचड़ी','dhokla':'ढोकला','falooda':'फालूदा','fish curry':'फिश करी','gajar ka halwa':'गाजर का हलवा','garlic bread':'गार्लिक ब्रेड','garlic naan':'गार्लिक नान','ghevar':'घेवर','grilled sandwich':'ग्रिल्ड सैंडविच','gujhia':'गुजिया','gulab jamun':'गुलाब जामुन','hara bhara kabab':'हरा भरा कबाब','idiyappam':'इडियप्पम','idli':'इडली','jalebi':'जलेबी','kaju katli':'काजू कतली','khakhra':'खाखरा','kheer':'खीर','kulfi':'कुल्फी','margherita pizza':'मार्गेरिटा पिज़्ज़ा','masala dosa':'मसाला डोसा','masala papad':'मसाला पापड़','medu vada':'मेदु वड़ा','misal pav':'मिसल पाव','modak':'मोदक','moong dal halwa':'मूंग दाल हलवा','murukku':'मुरुक्कु','mysore pak':'मैसूर पाक','navratan korma':'नवरत्न कोरमा','neer dosa':'नीर डोसा','onion pakoda':'प्याज़ पकोड़ा','palak paneer':'पालक पनीर','paneer masala':'पनीर मसाला','paneer pizza':'पनीर पिज़्ज़ा','pani puri':'पानी पूरी','paniyaram':'पनियारम','papdi chaat':'पापड़ी चाट','patrode':'पतरोडे','pav bhaji':'पाव भाजी','pepperoni pizza':'पेपरोनी पिज़्ज़ा','phirni':'फिरनी','poha':'पोहा','pongal':'पोंगल','puri bhaji':'पूरी भाजी','rajma chawal':'राजमा चावल','rasgulla':'रसगुल्ला','rava dosa':'रवा डोसा','sabudana khichdi':'साबूदाना खिचड़ी','sabudana vada':'साबूदाना वड़ा','samosa':'समोसा','seekh kebab':'सीख कबाब','set dosa':'सेट डोसा','sev puri':'सेव पूरी','solkadhi':'सोलकढ़ी','steamed momo':'स्टीम्ड मोमो','thali':'थाली','thukpa':'थुकपा','uttapam':'उत्तपम','vada pav':'वड़ा पाव'}
def fname(food):
    k=' '.join(str(food).lower().replace('_',' ').replace('-',' ').split())
    return HI_FOOD.get(k,str(food).title()) if is_hi() else str(food).title()
def nav_label(o):
    ic,_,nm=o.partition('  ');return f'{ic}  {tr(nm)}'
# Wrap Streamlit text functions once (from saved originals) so every label/caption/message passes through tr().
_ORIG=getattr(st,'_nv_orig',None)
if _ORIG is None:
    _ORIG={n:getattr(st,n) for n in ('markdown','caption','info','warning','error','success','subheader','button','form_submit_button','text_input','number_input','selectbox','expander','metric','toast','spinner','chat_input','radio')}
    st._nv_orig=_ORIG
def _tw(fn,second=False,kws=()):
    def w(*a,**k):
        a=list(a)
        if a and isinstance(a[0],str):a[0]=tr(a[0])
        if second and len(a)>1 and isinstance(a[1],str):a[1]=tr(a[1])
        for kk in kws:
            if isinstance(k.get(kk),str):k[kk]=tr(k[kk])
        return fn(*a,**k)
    return w
for _n,_f in _ORIG.items():
    setattr(st,_n,_tw(_f,second=(_n=='metric'),kws=('placeholder',) if _n in ('text_input','chat_input') else ()))
if is_hi():
    st.markdown('<style>.page-title,.hero-heading,.section-heading,.brand-name{letter-spacing:0!important;line-height:1.3!important}.metric-value{line-height:1.25}</style>',unsafe_allow_html=True)

initialize_database()
for k,v in {'profile_saved':False,'profile':{},'predictions':None,'predicted_food':None,'confidence':None,'nutrition':None,'nutrition_source':None,'uploaded_key':None,'gemini_previous_id':None,'gemini_messages':[]}.items():
    if k not in st.session_state: st.session_state[k]=v

@st.cache_resource
def load_model():
    device=torch.device('cpu')
    with open(MAP,encoding='utf-8') as f: mapping=json.load(f)
    names={int(k):str(v) for k,v in mapping.items()} if all(str(k).isdigit() for k in mapping) else {int(v):str(k) for k,v in mapping.items()}
    ck=torch.load(MODEL,map_location=device); m=models.efficientnet_b0(weights=None); m.classifier[1]=torch.nn.Linear(m.classifier[1].in_features,len(names))
    m.load_state_dict(ck['model_state_dict'] if isinstance(ck,dict) and 'model_state_dict' in ck else ck); m.eval(); return m,names,device
@st.cache_data
def load_ifct(): return pd.read_csv(IFCT,low_memory=False)
@st.cache_data
def load_recipes():
    if not os.path.exists(RECIPES): return {}
    with open(RECIPES,encoding='utf-8') as f:return json.load(f)
@st.cache_data
def load_recipe_guides(guides_path):
    if not os.path.isfile(guides_path):
        return {}
    with open(guides_path, encoding='utf-8') as f:
        return json.load(f)
try: model,class_names,device=load_model(); df=load_ifct(); recipes=load_recipes(); recipe_guides=load_recipe_guides(GUIDES)
except Exception as e: st.error('NutriVision could not load.'); st.exception(e); st.stop()
CODE='Food Code; code'; NAME='Food Name; name'; PRO='Protein; protcnt'; CARB='Carbohydrate; choavldf'; FAT='Total Fat; fatce'
for c in [CODE,NAME,PRO,CARB,FAT]:
    if c not in df.columns: st.error(f'Missing IFCT column: {c}'); st.stop()
transform=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

def sf(x):
    try:return 0.0 if pd.isna(x) else float(x)
    except:return 0.0
def norm(x):
    x=str(x).lower().strip()
    for a,b in [('_',' '),('-',' '),('/',' '),('(',' '),(')',' '),(',',' '),('.',' ')]:x=x.replace(a,b)
    return ' '.join(x.split())
def get_food(code):
    x=df[df[CODE].astype(str).str.strip()==str(code).strip()]; return None if x.empty else x.iloc[0]

def recipe_for(name):
    r=recipes.get(name)
    if not r:return None
    ingredients=r if isinstance(r,list) else r.get('ingredients',[]) if isinstance(r,dict) else []
    if not ingredients:return None
    t={'grams':0.,'calories':0.,'protein':0.,'carbs':0.,'fat':0.}; valid=0
    for ing in ingredients:
        if not isinstance(ing,dict):continue
        f=get_food(ing.get('code')); g=sf(ing.get('grams'))
        if f is None or g<=0:continue
        p=sf(f[PRO])*g/100;c=sf(f[CARB])*g/100;fat=sf(f[FAT])*g/100
        t['grams']+=g;t['protein']+=p;t['carbs']+=c;t['fat']+=fat;t['calories']+=4*p+4*c+9*fat;valid+=1
    return t if valid and t['grams']>0 else None

def scale(t,g):
    if not t or t['grams']<=0:return None
    q=float(g)/t['grams'];return {'portion':float(g),'calories':t['calories']*q,'protein':t['protein']*q,'carbs':t['carbs']*q,'fat':t['fat']*q}

ALIASES={'chaas':['buttermilk'],'chapati':['chapati'],'idli':['idli'],'dosa':['dosa'],'masala dosa':['dosa'],'rava dosa':['dosa'],'neer dosa':['dosa'],'set dosa':['dosa'],'uttapam':['uttapam'],'poha':['poha'],'samosa':['samosa'],'jalebi':['jalebi'],'gulab jamun':['gulab','jamun'],'rasgulla':['rasgulla'],'kheer':['kheer'],'kulfi':['kulfi'],'chikki':['chikki'],'biryani':['biryani'],'dhokla':['dhokla'],'pav bhaji':['pav','bhaji'],'vada pav':['vada','pav'],'chole bhature':['chole','bhatura'],'palak paneer':['spinach','paneer'],'paneer masala':['paneer'],'rajma chawal':['rajma','rice'],'samosa':['samosa'],'idiyappam':['idiyappam'],'pani puri':['pani','puri'],'papdi chaat':['papdi','chaat'],'sev puri':['sev','puri'],'thali':['thali'],'thukpa':['thukpa'],'solkadhi':['solkadhi'],'falooda':['falooda'],'gajar ka halwa':['carrot','halwa'],'moong dal halwa':['moong','halwa'],'mysore pak':['mysore','pak'],'ghevar':['ghevar'],'modak':['modak'],'gujhia':['gujiya','ghujiya'],'besan laddu':['besan','laddu'],'boondi laddu':['boondi','laddu'],'kaju katli':['cashew','kaju'],'banana chips':['banana','chips'],'garlic naan':['naan'],'garlic bread':['bread'],'masala papad':['papad'],'medu vada':['vada'],'sabudana vada':['sago','vada'],'sabudana khichdi':['sago','sabudana'],'steamed momo':['momo'],'fish curry':['fish','curry'],'chicken wings':['chicken','wing'],'seekh kebab':['kebab'],'hara bhara kabab':['kebab'],'onion pakoda':['onion','pakoda'],'bhindi masala':['okra','bhindi'],'aloo paratha':['paratha'],'amritsari kulcha':['kulcha'],'chivda':['chivda'],'khakhra':['khakhra'],'paniyaram':['paniyaram'],'patrode':['patrode'],'pongal':['pongal'],'misal pav':['misal'],'dabeli':['dabeli'],'navratan korma':['korma'],'aloo gobi':['potato','cauliflower'],'aloo methi':['potato','fenugreek'],'aloo mutter':['potato','peas'],'anda curry':['egg','curry'],'dal khichdi':['khichdi'],'puri bhaji':['puri'],'rava dosa':['dosa'],'margherita pizza':['pizza'],'pepperoni pizza':['pizza'],'paneer pizza':['pizza'],'chicken pizza':['pizza'],'grilled sandwich':['sandwich']}
@st.cache_data
def ifct_names():return df[NAME].fillna('').astype(str).tolist(),[norm(x) for x in df[NAME].fillna('').astype(str)]
def find_ifct(food):
    names,nn=ifct_names(); target=norm(food)
    for i,n in enumerate(nn):
        if n==target:return df.iloc[i],'IFCT exact match'
    inds=[i for i,n in enumerate(nn) if target in n or n in target]
    if inds:
        i=min(inds,key=lambda j:len(nn[j]));return df.iloc[i],'IFCT name match'
    aliases=ALIASES.get(target,[]); scored=[]
    for i,n in enumerate(nn):
        hits=sum(1 for a in aliases if norm(a) in n)
        if hits:scored.append((hits/len(aliases)+hits,-len(n),i))
    if scored:
        scored.sort(reverse=True);return df.iloc[scored[0][2]],'IFCT alias match'
    best=max(((difflib.SequenceMatcher(None,target,n).ratio(),i) for i,n in enumerate(nn) if n),default=(0,None))
    return (df.iloc[best[1]],f'IFCT fuzzy match ({best[0]:.2f})') if best[1] is not None and best[0]>=.72 else (None,None)

# Last-resort class estimates: deliberately labeled fallback, never presented as exact IFCT data.
F={
'aloo gobi':(120,3,12,6),'aloo methi':(130,3.5,14,6),'aloo mutter':(125,4,14,5.5),'aloo paratha':(260,6,35,10),'amritsari kulcha':(270,7,40,9),'anda curry':(150,9,6,10),'balushahi':(400,5,55,18),'banana chips':(520,2,58,30),'besan laddu':(470,10,45,27),'bhindi masala':(120,3,10,7),'biryani':(190,7,27,6),'boondi laddu':(430,7,55,19),'chaas':(40,2,4,1.5),'chana masala':(150,7,22,4),'chapati':(280,9,48,5),'chicken pizza':(260,13,28,11),'chicken wings':(240,20,8,15),'chikki':(500,13,55,25),'chivda':(470,8,65,18),'chole bhature':(260,7,32,11),'dabeli':(230,6,35,8),'dal khichdi':(130,4.5,20,4),'dhokla':(160,7,25,4),'falooda':(180,4,28,6),'fish curry':(140,14,5,7),'gajar ka halwa':(220,4,30,9),'garlic bread':(330,9,45,13),'garlic naan':(300,8,45,10),'ghevar':(420,6,52,20),'grilled sandwich':(250,10,30,10),'gujhia':(350,7,45,16),'gulab jamun':(330,5,48,13),'hara bhara kabab':(190,7,22,9),'idiyappam':(150,3,31,1.5),'idli':(150,5,30,1),'jalebi':(400,3,65,14),'kaju katli':(500,10,55,27),'khakhra':(420,12,65,12),'kheer':(150,4,22,5),'kulfi':(220,5,25,11),'margherita pizza':(250,11,30,10),'masala dosa':(180,4,27,6),'masala papad':(210,7,25,9),'medu vada':(280,8,30,14),'misal pav':(190,7,24,7),'modak':(300,5,48,10),'moong dal halwa':(390,9,45,20),'murukku':(480,7,55,25),'mysore pak':(500,7,50,30),'navratan korma':(170,5,12,11),'neer dosa':(150,3,30,2),'onion pakoda':(300,6,30,18),'palak paneer':(170,8,7,12),'paneer masala':(190,10,8,13),'paneer pizza':(270,13,30,12),'pani puri':(220,5,35,7),'paniyaram':(180,5,28,5),'papdi chaat':(250,6,34,10),'patrode':(160,5,22,6),'pav bhaji':(130,3.5,18,5),'pepperoni pizza':(290,13,28,15),'phirni':(150,4,22,5),'poha':(150,3,25,4),'pongal':(170,5,24,6),'puri bhaji':(250,5,35,10),'rajma chawal':(170,6,28,4),'rasgulla':(180,4,35,2),'rava dosa':(190,4,28,7),'sabudana khichdi':(180,3,30,6),'sabudana vada':(300,4,38,14),'samosa':(300,6,32,17),'seekh kebab':(220,18,7,14),'set dosa':(170,4,28,5),'sev puri':(250,5,35,10),'solkadhi':(70,2,7,4),'steamed momo':(180,7,25,6),'thali':(180,6,25,7),'thukpa':(110,6,16,3),'uttapam':(170,5,27,5),'vada pav':(280,7,40,10)}
def fallback(food,g):
    v=F.get(norm(food));
    if not v:return None
    kcal,p,c,f=v;q=float(g)/100;return {'portion':float(g),'calories':kcal*q,'protein':p*q,'carbs':c*q,'fat':f*q}
def calc_nutrition(food,g):
    r=recipe_for(food)
    if r:
        x=scale(r,g)
        if x:return x,'Prototype recipe + IFCT 2017'
    row,src=find_ifct(food)
    if row is not None:
        p=sf(row[PRO])*g/100;c=sf(row[CARB])*g/100;f=sf(row[FAT])*g/100
        return {'portion':float(g),'calories':4*p+4*c+9*f,'protein':p,'carbs':c,'fat':f},src
    x=fallback(food,g)
    return (x,'Class fallback estimate') if x else (None,None)

def predict(img):
    x=transform(img.convert('RGB')).unsqueeze(0)
    with torch.no_grad():p=torch.softmax(model(x),1)[0]
    vals,idx=torch.topk(p,min(5,len(class_names)))
    return [{'food':class_names[int(i)],'confidence':float(v)*100} for v,i in zip(vals,idx)]
def daily():
    if not st.session_state.profile_saved:return 0
    p=st.session_state.profile
    return calculate_daily_calories(p['weight'],p['height'],p['age'],p['gender'],p['activity'])


# ---------- UI helpers ----------
ACCENTS=['mango','coral','turq','purple']
def wave(text):
    # English: every letter ripples. Hindi: every word ripples (splitting Devanagari letters would break the script).
    i=0;words=[]
    for w in str(text).split(' '):
        if is_hi():
            words.append(f'<span class="wv" style="--i:{i}">{w}</span>');i+=1;continue
        chars=''
        for ch in w:
            chars+=f'<span class="wv" style="--i:{i}">{ch}</span>';i+=1
        i+=1;words.append(f'<span style="white-space:nowrap">{chars}</span>')
    return ' '.join(words)

def page_header(kicker, title, subtitle):
    kicker,title,subtitle=tr(kicker),tr(title),tr(subtitle)
    st.markdown(f'<div class="page-kicker">{kicker}</div><div class="page-title" aria-label="{title}"><span aria-hidden="true">{wave(title)}</span></div><div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)

def metric_card(label, value, note, icon, accent=None):
    label,note=tr(label),tr(note)
    accent=accent or ACCENTS[sum(ord(ch) for ch in str(label))%4]
    st.markdown(f'<div class="metric-card ac-{accent}"><div class="metric-top"><span>{label}</span><span class="metric-icon">{icon}</span></div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

def macro_split(protein,carbs,fat,title='Where the energy comes from'):
    # Share of calories from each macronutrient, using the same 4/4/9 kcal-per-gram factors as calc_nutrition.
    kp,kc,kf=4*protein,4*carbs,9*fat;tot=kp+kc+kf;title=tr(title)
    if tot<=0:return
    pp,pc,pf=kp/tot*100,kc/tot*100,kf/tot*100
    st.markdown(f'<div class="panel" style="min-height:0"><div class="panel-title">{title}</div><div class="macro-bar"><i style="width:{pp:.1f}%;background:var(--coral)"></i><i style="width:{pc:.1f}%;background:var(--turq)"></i><i style="width:{pf:.1f}%;background:var(--purple)"></i></div><div class="macro-legend"><span><em style="background:var(--coral)"></em>{tr("Protein")} <b>{pp:.0f}%</b></span><span><em style="background:var(--turq)"></em>{tr("Carbohydrates")} <b>{pc:.0f}%</b></span><span><em style="background:var(--purple)"></em>{tr("Fat")} <b>{pf:.0f}%</b></span></div></div>',unsafe_allow_html=True)

def show_cooking_guide(food):
    guide=recipe_guides.get(norm(food))
    st.markdown('<div class="section-heading">Cooking & preparation</div><div class="section-help">A cooking guide for the food recognised by NutriVision.</div>',unsafe_allow_html=True)
    if not guide:
        st.warning(f"{tr('No guide entry was found for')} {fname(food)}. {tr('Check that recipe_guides.json is saved at:')} {GUIDES}")
        st.caption(f'Loaded cooking guides: {len(recipe_guides)} / 80')
        return
    with st.expander(f"🍳  {fname(food) if is_hi() else guide.get('recipe_name',food.title())} — recipe & preparation details",expanded=True):
        if guide.get('source_type')=='dataset':
            st.caption('Source: 6000+ Indian Food Recipes Dataset, Mendeley Data (CC BY 4.0). The recipe title may describe a regional or preparation variation.')
        else:
            st.caption('Source: NutriVision curated guide. Ingredient quantities and timings are practical estimates.')
        t1,t2,t3,t4=st.columns(4)
        with t1: st.metric('Preparation',f"{guide.get('prep_minutes') or '—'} min")
        with t2: st.metric('Cooking',f"{guide.get('cook_minutes') or '—'} min")
        with t3: st.metric('Total time',f"{guide.get('total_minutes') or '—'} min")
        with t4: st.metric('Servings',guide.get('servings','—'))
        left,right=st.columns([0.9,1.1])
        with left:
            st.markdown('**Ingredients & quantities**')
            for item in guide.get('ingredients',[]): st.markdown(f'- {item}')
        with right:
            st.markdown('**Preparation steps**')
            for i,step in enumerate(guide.get('instructions',[]),1): st.markdown(f'**{i}.** {step}')
        if guide.get('url'): st.caption(f"Dataset recipe: {guide.get('url')}")
        elif guide.get('source_url'): st.caption(f"Dataset source: {guide.get('source_url')}")

def load_history_frame():
    rows=get_meal_history()
    cols=['id','food','confidence','portion','calories','protein','carbs','fat','meal_pct','created_at']
    h=pd.DataFrame(rows,columns=cols)
    if not h.empty:
        h['created_at']=pd.to_datetime(h['created_at'],errors='coerce')
        for col in ['confidence','portion','calories','protein','carbs','fat','meal_pct']:
            h[col]=pd.to_numeric(h[col],errors='coerce').fillna(0)
    return h

nav_options=['🏠  Overview','🍽️  Analyze Food','📊  Nutrition Dashboard','📜  Meal History','✧  NutriVision AI','ⓘ  About']

# Keep the selected page in a keyed widget state. Streamlit reruns the whole
# script after file uploads; an unkeyed radio would revert to its first option.
nav_target=st.session_state.pop('_nav_target', None)
if nav_target:
    target_option=next((item for item in nav_options if item.endswith(nav_target)), None)
    if target_option:
        st.session_state['navigation']=target_option
if 'navigation' not in st.session_state:
    st.session_state['navigation']=nav_options[0]

with st.sidebar:
    st.radio('Language / भाषा',['English','हिन्दी'],key='lang',horizontal=True)
    st.markdown('<div class="brand"><div class="brand-mark">✦</div><div class="brand-name">NutriVision</div><div class="brand-caption">NUTRITION, MADE CLEAR</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="nav-label">WORKSPACE</div>', unsafe_allow_html=True)
    page=st.radio('Navigation',nav_options,key='navigation',label_visibility='collapsed',format_func=nav_label)
    st.markdown('<div class="sidebar-note"><div class="leaf">❧</div><b>Healthy choices.<br>Happier you.</b><p>Understand what is on your plate.</p></div>',unsafe_allow_html=True)
    if st.session_state.profile_saved:
        st.markdown(f"<div class='profile-mini'><b>{st.session_state.profile['name']}</b><br><span>Daily target · {daily():,.0f} kcal</span></div>",unsafe_allow_html=True)
    else:
        st.caption('Create a profile to personalize your nutrition insights.')

page=page.split('  ',1)[-1] if '  ' in page else page

# Background photo + glow colour for each page. Swap any photo id below to change that page's background.
PAGE_THEME={
 'Overview':('photo-1490645935967-10de6ba17061','rgba(255,184,77,.28)','linear-gradient(135deg,rgba(255,184,77,.32),rgba(120,40,110,.42))'),
 'Analyze Food':('photo-1504674900247-0877df9cc836','rgba(255,113,133,.28)','linear-gradient(135deg,rgba(255,113,133,.32),rgba(90,30,90,.46))'),
 'Nutrition Dashboard':('photo-1498837167922-ddd27525d352','rgba(84,219,200,.26)','linear-gradient(135deg,rgba(84,219,200,.28),rgba(30,50,110,.46))'),
 'Meal History':('photo-1493770348161-369560ae357d','rgba(169,139,255,.28)','linear-gradient(135deg,rgba(169,139,255,.32),rgba(70,30,110,.46))'),
 'NutriVision AI':('photo-1466637574441-749b8f19452f','rgba(84,219,200,.22)','linear-gradient(135deg,rgba(84,219,200,.24),rgba(120,60,200,.42))'),
 'About':('photo-1512621776951-a57141f2eefd','rgba(255,184,77,.24)','linear-gradient(135deg,rgba(255,184,77,.26),rgba(40,90,100,.42))'),
}
_pid,_glow,_tint=PAGE_THEME.get(page,PAGE_THEME['Overview'])
st.markdown(f"<style>.stApp{{--page-bg:url('https://images.unsplash.com/{_pid}?auto=format&fit=crop&w=2000&q=80');--page-glow:{_glow};--page-tint:{_tint}}}</style>",unsafe_allow_html=True)

# Small moving food strip along the bottom edge; each page has its own set.
PAGE_FOODS={
 'Overview':'🍛🥭🌶️🥥🍚🥗🍋🍲',
 'Analyze Food':'🥘🍲🥟🍢🍛🥞🍤🍜',
 'Nutrition Dashboard':'🥕🥦🍅🍎🥑🍇🍉🥬',
 'Meal History':'🍮🍡🥧🍩🍪🧁🍰🍥',
 'NutriVision AI':'🥗🍓🫐🥝🍍🥒🌽🍊',
 'About':'🌶️🧄🧅🥜🌿🍯🥥🍅',
}
import re as _re
_foods=_re.findall(r'.\ufe0f?',PAGE_FOODS.get(page,PAGE_FOODS['Overview']))
_row=''.join(f'<span style="--d:{k}">{f}</span>' for k,f in enumerate(_foods))
_lift=88 if page=='NutriVision AI' else 0   # keep clear of the chat box on the assistant page
st.markdown(f'<div class="food-run" style="bottom:{_lift}px"><div class="food-run-track">{_row*4}</div></div>',unsafe_allow_html=True)

if page=='Overview':
    h=load_history_frame();today=pd.Timestamp.now().normalize()
    today_h=h[h.created_at.dt.normalize()==today] if not h.empty else h
    target=daily() if st.session_state.profile_saved else 0
    today_cal=float(today_h.calories.sum()) if not today_h.empty else 0
    protein=float(today_h.protein.sum()) if not today_h.empty else 0
    page_header('YOUR PERSONAL NUTRITION SPACE','Eat well. Understand better.','A thoughtful way to understand what is on your plate.')
    st.markdown('<div class="hero-banner"><div class="hero-copy"><div class="hero-eyebrow">NUTRIVISION AI</div><div class="hero-heading">Good food starts<br>with understanding.</div><div class="hero-description">Recognise Indian meals, explore nutrition and build mindful habits — one plate at a time.</div><div class="chip-row"><span class="chip c1">Photo recognition</span><span class="chip c2">IFCT 2017 nutrition</span><span class="chip c3">Cooking guides</span><span class="chip c4">AI assistant</span></div></div><div class="hero-food"><div class="plate">🍛</div><span class="orb o1">🌶️</span><span class="orb o2">🥭</span><span class="orb o3">🫓</span><span class="orb o4">🥥</span></div></div>',unsafe_allow_html=True)
    st.markdown(
        '''
        <div class="overview-food-gallery">
          <div class="overview-food-card"><img src="https://images.unsplash.com/photo-1512621776951-a57141f2eefd?auto=format&fit=crop&w=900&q=85" alt="Fresh colourful ingredients"><div>Fresh ingredients</div></div>
          <div class="overview-food-card"><img src="https://images.unsplash.com/photo-1547592180-85f173990554?auto=format&fit=crop&w=900&q=85" alt="Balanced meal bowl"><div>Balanced meals</div></div>
          <div class="overview-food-card"><img src="https://images.unsplash.com/photo-1490645935967-10de6ba17061?auto=format&fit=crop&w=900&q=85" alt="Mindful healthy eating"><div>Mindful choices</div></div>
        </div>
        ''',
        unsafe_allow_html=True
    )

    if not st.session_state.profile_saved:
        st.markdown('<div class="section-heading">Get started</div><div class="section-help">Create your nutrition profile to calculate a personalized daily calorie estimate.</div>',unsafe_allow_html=True)
        with st.form('profile_form'):
            a,b=st.columns(2)
            with a:
                name=st.text_input('Name');age=st.number_input('Age',1,100,22);weight=st.number_input('Weight (kg)',20.,250.,70.,.1)
            with b:
                gender=st.selectbox('Gender',['Female','Male'],format_func=tr);height=st.number_input('Height (cm)',100.,230.,165.,.1);activity=st.selectbox('Activity level',['Sedentary','Light','Moderate','Active','Very active'],format_func=tr)
            if st.form_submit_button('Create my profile',type='primary',use_container_width=True):
                if not name.strip():st.error('Please enter your name.')
                else:st.session_state.profile={'name':name.strip(),'age':int(age),'weight':float(weight),'height':float(height),'gender':gender,'activity':activity};st.session_state.profile_saved=True;st.rerun()
    else:
        p=st.session_state.profile;bmi=calculate_bmi(p['weight'],p['height'])
        st.markdown(f"<div class='welcome-line'>Welcome back, <b>{p['name']}</b></div>",unsafe_allow_html=True)
        a,b,c=st.columns(3)
        with a:metric_card('Daily calorie target',f'{target:,.0f} kcal','Estimated from your profile','◉','mango')
        with b:metric_card('Calories logged today',f'{today_cal:,.0f} kcal','From meals you have saved','◌','coral')
        with c:metric_card('Protein logged today',f'{protein:.1f} g','Across today’s saved meals','⌁','turq')
        st.markdown('<div class="section-heading">Your nutrition at a glance</div><div class="section-help">Only meals saved in NutriVision are included in these totals.</div>',unsafe_allow_html=True)
        left,right=st.columns([1.1,1])
        with left:
            pct=min(today_cal/target*100,100) if target else 0
            st.markdown(f"<div class='panel'><div class='panel-title'>Daily calorie progress</div><div class='big-number'>{pct:.0f}% <span>of daily target</span></div><div class='progress-track'><div class='progress-fill' style='width:{pct:.1f}%'></div></div><div class='muted-line'>{max(target-today_cal,0):,.0f} kcal remaining · {today_cal:,.0f} kcal consumed</div></div>",unsafe_allow_html=True)
        with right:
            st.markdown(f"<div class='panel'><div class='panel-title'>Your profile</div><div class='profile-facts'><div><span>BMI</span><b>{bmi:.1f}</b></div><div><span>Category</span><b>{tr(get_bmi_category(bmi))}</b></div><div><span>Activity</span><b>{tr(p['activity'])}</b></div></div></div>",unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Make your next move</div>',unsafe_allow_html=True)
    a,b=st.columns(2)
    with a:
        st.markdown('<div class="action-panel ac-coral"><div class="action-icon">＋</div><b>Analyze a meal</b><p>Upload a food photo and estimate its nutrition.</p></div>',unsafe_allow_html=True)
        if st.button('Go to food analysis',use_container_width=True):st.session_state._nav_target='Analyze Food';st.rerun()
    with b:
        st.markdown('<div class="action-panel ac-turq"><div class="action-icon">↗</div><b>Explore your dashboard</b><p>Understand your logged meals and nutrition trends.</p></div>',unsafe_allow_html=True)
        if st.button('Open nutrition dashboard',use_container_width=True):st.session_state._nav_target='Nutrition Dashboard';st.rerun()

elif page=='Analyze Food':
    page_header('FOOD RECOGNITION','Analyze your food','Upload a photo, confirm the detected dish and explore its estimated nutrition.')
    st.markdown('<div class="section-heading">01 · Upload your meal</div><div class="section-help">Use a clear image with one main dish for the most reliable prediction.</div>',unsafe_allow_html=True)
    up=st.file_uploader('Choose a food image',type=['jpg','jpeg','png','webp'],key='food_image_uploader',label_visibility='collapsed')
    if up:
        key=f'{up.name}-{up.size}'
        if key!=st.session_state.uploaded_key:
            st.session_state.uploaded_key=key;st.session_state.predictions=None;st.session_state.predicted_food=None;st.session_state.confidence=None;st.session_state.nutrition=None;st.session_state.nutrition_source=None
        img=Image.open(up).convert('RGB');a,b=st.columns([1,1.2])
        with a:st.image(img,caption=tr('Uploaded food image'),use_container_width=True)
        with b:
            st.markdown('<div class="panel ac-purple"><div class="panel-title">Ready for analysis?</div><p class="section-help">NutriVision uses your trained EfficientNet-B0 model to rank the most likely food classes.</p></div>',unsafe_allow_html=True)
            if st.button('Analyze food image',type='primary',use_container_width=True):
                with st.spinner('EfficientNet-B0 is analyzing your image…'):predictions=predict(img)
                st.session_state.predictions=predictions;st.session_state.predicted_food=predictions[0]['food'];st.session_state.confidence=predictions[0]['confidence'];st.session_state.nutrition=None;st.session_state.nutrition_source=None;st.rerun()
    if st.session_state.predictions:
        food=st.session_state.predicted_food;conf=st.session_state.confidence
        st.markdown('<div class="section-heading">02 · Recognition result</div>',unsafe_allow_html=True)
        a,b,c=st.columns(3)
        with a:metric_card('Detected food',fname(food),'Top model prediction','⌖','mango')
        with b:metric_card('Confidence',f'{conf:.1f}%','Model prediction score','◉','coral')
        with c:metric_card('Recognition model','EfficientNet-B0','Trained image classifier','✧','purple')
        with st.expander('View top 5 predictions'):
            for x in st.session_state.predictions:
                st.write(f"**{fname(x['food'])}** · {x['confidence']:.2f}%");st.progress(min(int(x['confidence']),100))
        show_cooking_guide(food)
        st.markdown('<div class="section-heading">03 · Portion and nutrition</div><div class="section-help">Enter the approximate edible portion you plan to eat.</div>',unsafe_allow_html=True)
        with st.form('nutrition_form'):
            portion=st.number_input('Portion size (grams)',1.,2000.,200.,1.,format='%.0f')
            go=st.form_submit_button('Calculate nutrition',type='primary',use_container_width=True)
        if go:
            with st.spinner('Calculating nutrition…'):n,src=calc_nutrition(food,portion)
            st.session_state.nutrition=n;st.session_state.nutrition_source=src
        if st.session_state.nutrition:
            n=st.session_state.nutrition
            a,b,c,d=st.columns(4)
            with a:metric_card('Energy',f"{n['calories']:.0f} kcal",f"For {n['portion']:.0f} g portion",'◉','mango')
            with b:metric_card('Protein',f"{n['protein']:.1f} g",'Estimated protein','P','coral')
            with c:metric_card('Carbohydrates',f"{n['carbs']:.1f} g",'Estimated carbohydrates','C','turq')
            with d:metric_card('Fat',f"{n['fat']:.1f} g",'Estimated total fat','F','purple')
            macro_split(n['protein'],n['carbs'],n['fat'])
            st.caption(f"Calculation source: {st.session_state.nutrition_source}")
            if st.session_state.profile_saved:
                pct=calculate_meal_percentage(n['calories'],daily())
                st.info(f"This portion represents approximately **{pct:.1f}%** of your estimated daily calorie requirement.")
            if st.button('Save this meal',type='primary'):
                pct=calculate_meal_percentage(n['calories'],daily()) if st.session_state.profile_saved else 0
                save_meal(food,conf,n['portion'],n['calories'],n['protein'],n['carbs'],n['fat'],pct);st.success('Meal saved to your history.');st.toast(f"{fname(food)} {tr('saved to your meal history')}",icon='✅')
            st.caption('Nutrition values are estimates. The app prioritizes prototype recipe + IFCT 2017, then IFCT matching, then a clearly labeled class-level fallback estimate.')
            # Cooking & preparation is rendered above from recipe_guides.json for every recognised food.

elif page=='Nutrition Dashboard':
    page_header('YOUR PROGRESS','Nutrition dashboard','A clear view of what you have logged, with each number tied to a selected time period.')
    h=load_history_frame()
    if h.empty:
        st.markdown('<div class="empty-state"><div class="empty-icon">◌</div><b>No meals logged yet</b><p>Analyze a food and choose “Save this meal”. Your dashboard will build from those saved records.</p></div>',unsafe_allow_html=True)
    else:
        period=st.radio('Reporting period',['Today','Last 7 days','Last 30 days'],index=0,horizontal=True,key='dashboard_period',format_func=tr)
        now=pd.Timestamp.now();start=now.normalize() if period=='Today' else (now.normalize()-pd.Timedelta(days=6 if period=='Last 7 days' else 29))
        filtered=h[h.created_at.notna() & (h.created_at>=start) & (h.created_at<=now)]
        calories=float(filtered.calories.sum());protein=float(filtered.protein.sum());carbs=float(filtered.carbs.sum());fat=float(filtered.fat.sum());meals=len(filtered)
        target=daily() if st.session_state.profile_saved else 0
        st.markdown(f'<div class="period-note">Showing saved meals from <b>{start.strftime("%d %b %Y")}</b> to <b>{now.strftime("%d %b %Y")}</b>. All totals below use this period.</div>',unsafe_allow_html=True)
        a,b,c,d=st.columns(4)
        with a:metric_card('Meals logged',str(meals),f'In {period.lower()}','◌','purple')
        with b:metric_card('Calories consumed',f'{calories:,.0f} kcal','Sum of saved meals','◉','mango')
        with c:metric_card('Protein consumed',f'{protein:.1f} g','Sum of saved meals','P','coral')
        with d:metric_card('Carbohydrates consumed',f'{carbs:.1f} g','Sum of saved meals','C','turq')
        if period=='Today' and target:
            st.markdown('<div class="section-heading">Daily calorie progress</div><div class="section-help">Compared with your estimated daily calorie target.</div>',unsafe_allow_html=True)
            pct=min(calories/target*100,100) if target else 0
            st.markdown(f"<div class='panel'><div class='big-number'>{calories:,.0f} <span>/ {target:,.0f} kcal</span></div><div class='progress-track'><div class='progress-fill' style='width:{pct:.1f}%'></div></div><div class='muted-line'>{pct:.1f}% of target · {max(target-calories,0):,.0f} kcal remaining</div></div>",unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Macronutrient breakdown</div><div class="section-help">Total grams from meals saved during the selected period. These are intake totals, not recommended targets.</div>',unsafe_allow_html=True)
        a,b,c=st.columns(3)
        for col,label,value,ac in [(a,'Protein',protein,'coral'),(b,'Carbohydrates',carbs,'turq'),(c,'Fat',fat,'purple')]:
            with col:metric_card(label,f'{value:.1f} g',f'Total in {period.lower()}','◈',ac)
        macro_split(protein,carbs,fat,'Calorie share by macronutrient')
        if filtered.empty:st.info('No meals were saved during this period.')
    st.caption('Important: NutriVision counts only meals that you analyze and save. It does not automatically know about food eaten but not logged.')

elif page=='Meal History':
    page_header('YOUR FOOD JOURNAL','Meal history','Review the meals you have analyzed and saved in NutriVision.')
    h=load_history_frame()
    if h.empty:st.info('No saved meals yet. Visit Analyze Food to get started.')
    else:
        q=st.text_input('Search saved meals',placeholder='Type a food name…')
        if q:h=h[h.food.str.contains(q,case=False,na=False)]
        display=h.sort_values('created_at',ascending=False).copy()
        display['created_at']=display.created_at.dt.strftime('%d %b %Y, %I:%M %p')
        display=display.rename(columns={'food':'Food','confidence':'Confidence (%)','portion':'Portion (g)','calories':'Calories (kcal)','protein':'Protein (g)','carbs':'Carbs (g)','fat':'Fat (g)','meal_pct':'Daily target (%)','created_at':'Saved at'})
        _d=display[['Food','Confidence (%)','Portion (g)','Calories (kcal)','Protein (g)','Carbs (g)','Fat (g)','Daily target (%)','Saved at']].copy();_d['Food']=_d['Food'].map(fname);_d.columns=[tr(c) for c in _d.columns]
        st.dataframe(_d,use_container_width=True,hide_index=True)
        st.caption(f'{len(display)} saved meal record(s) shown.')
        with st.expander('Manage meal history'):
            st.warning('This permanently clears all saved meal records from the local NutriVision database.')
            if st.button('Clear entire meal history',type='secondary'):clear_meal_history();st.rerun()

elif page=='NutriVision AI':
    page_header('YOUR NUTRITION ASSISTANT','Ask NutriVision AI','Get explanations about meals, calories, macronutrients and general nutrition.')
    api_key=os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY')
    if not api_key:
        st.warning('Gemini API is not configured in this Streamlit process.')
        st.code('pip install -U google-genai')
        st.info('Set GEMINI_API_KEY, then restart Streamlit from the same terminal.')
    else:
        try:
            from google import genai
            client=genai.Client(api_key=api_key);parts=[]
            if st.session_state.profile_saved:
                p=st.session_state.profile;parts.append(f"User profile: age {p['age']}, height {p['height']} cm, weight {p['weight']} kg, gender {p['gender']}, activity {p['activity']}, estimated daily calories {daily()} kcal.")
            if st.session_state.predicted_food:parts.append(f"Latest recognized food: {st.session_state.predicted_food}, model confidence: {(st.session_state.confidence or 0):.2f}%.")
            if st.session_state.nutrition:
                n=st.session_state.nutrition;parts.append(f"Latest analyzed portion: {n.get('portion',0):.0f} g; calories {n['calories']:.1f} kcal; protein {n['protein']:.1f} g; carbohydrates {n['carbs']:.1f} g; fat {n['fat']:.1f} g.")
            context='\n'.join(parts) if parts else 'No user profile or analyzed meal is currently available.'
            if parts:
                with st.expander('Current NutriVision context'):st.write('\n\n'.join(parts))
            for role,msg in st.session_state.gemini_messages:
                with st.chat_message(role):st.write(msg)
            q=st.chat_input('Ask about your meal, calories, macros or healthier alternatives…')
            if q and q.strip():
                prompt=('You are NutriVision AI, a nutrition education assistant inside an Indian food recognition app. Use supplied context as primary factual context. Do not invent nutrition values. If unavailable, say so. Do not diagnose or prescribe treatment. Keep answers concise.\n\nCURRENT CONTEXT:\n'+context+'\n\nUser question: '+q+('\n\nReply in simple Hindi written in Devanagari script.' if is_hi() else ''))
                answer=None;last=None
                for gm in ['gemini-3.8-flash','gemini-3.5-flash-lite','gemini-3.5-flash']:
                    for attempt in range(2):
                        try:
                            kw={'model':gm,'input':prompt}
                            # Do not carry an interaction ID across different fallback models.
                            if st.session_state.gemini_previous_id and st.session_state.get('gemini_previous_model')==gm:kw['previous_interaction_id']=st.session_state.gemini_previous_id
                            r=client.interactions.create(**kw);answer=r.output_text;st.session_state.gemini_previous_id=r.id;st.session_state.gemini_previous_model=gm;break
                        except Exception as e:
                            last=e;s=str(e).lower()
                            if any(x in s for x in ['429','quota','rate limit','resource exhausted']):break
                            if any(x in s for x in ['503','service unavailable','high demand','temporarily unavailable']) and attempt==0:time.sleep(3);continue
                            break
                    if answer:break
                    if last and any(x in str(last).lower() for x in ['429','quota','rate limit','resource exhausted']):break
                if answer:st.session_state.gemini_messages += [('user',q),('assistant',answer)];st.rerun()
                else:
                    msg=str(last) if last else 'Unknown error'
                    if any(x in msg.lower() for x in ['429','quota','rate limit','resource exhausted']):st.error('Gemini API quota/rate limit reached. Food recognition and nutrition still work without Gemini.')
                    else:st.error('Gemini is temporarily unavailable.')
                    st.caption(msg[:1200])
            if st.session_state.gemini_messages and st.button('Clear AI conversation'):
                st.session_state.gemini_previous_id=None;st.session_state.gemini_previous_model=None;st.session_state.gemini_messages=[];st.rerun()
        except Exception as e:st.error('Gemini configuration/request failed.');st.exception(e)

else:
    page_header('PROJECT INFORMATION','About NutriVision','An AI-powered Indian food recognition and nutrition estimation system.')
    a,b,c=st.columns(3)
    with a:metric_card('Food classes',str(len(class_names)),'EfficientNet-B0 classifier','⌖','mango')
    with b:metric_card('IFCT records',f'{len(df):,}','Indian Food Composition Tables','◈','turq')
    with c:metric_card('Cooking guides',f'{len(recipe_guides):,}','Guides mapped to model classes','⌁','coral')
    st.markdown('<div class="section-heading">System architecture</div>',unsafe_allow_html=True)
    st.code('Food Image → EfficientNet-B0 → Food Class + Confidence → Portion Selection → Prototype Recipe + IFCT 2017 → Calories & Macronutrients → Personalized Context → SQLite Meal History / Dashboard → Gemini Assistant')
    st.markdown('<div class="section-heading">Technology stack</div>',unsafe_allow_html=True)
    st.write('Python · Streamlit · PyTorch · Torchvision · EfficientNet-B0 · Pandas · SQLite · IFCT 2017 · Gemini API')
    st.markdown('<div class="section-heading">AI responsibilities</div>',unsafe_allow_html=True)
    st.write(tr('EfficientNet-B0 performs food image classification. IFCT 2017 supports ingredient-level nutrition calculations. Gemini is used only as the conversational assistant and does not perform food recognition.'))
    st.caption('Nutrition values are estimates for the selected portion and are not medical advice.')
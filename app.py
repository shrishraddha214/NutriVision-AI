# NutriVision AI - 80 class Streamlit app
import os, json, time, difflib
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
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
:root{--cream:#f7f5ed;--paper:#fffdf8;--sage:#718866;--sage-dark:#536b4b;--sage-pale:#e9eee2;--ink:#263126;--muted:#788075;--line:#e7e5d9;}
.stApp{background:var(--cream);color:var(--ink);font-family:'DM Sans',sans-serif}.block-container{max-width:1420px;padding-top:2.2rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#f1f0e7;border-right:1px solid var(--line)}[data-testid="stSidebar"] .block-container{padding:1.5rem 1rem}
.brand{text-align:center;padding:12px 4px 30px}.brand-mark{font-size:30px;color:var(--sage)}.brand-name{font-family:'Playfair Display',serif;font-size:28px;font-weight:700;color:#30452f}.brand-caption{font-size:9px;letter-spacing:2px;color:var(--muted);margin-top:4px}.nav-label{font-size:10px;letter-spacing:1.8px;color:#92978b;font-weight:700;margin:0 0 10px 12px}
[data-testid="stRadio"] label{font-weight:600!important;color:#465044!important}[data-testid="stRadio"]>div{gap:7px}[data-testid="stRadio"] label[data-checked="true"]{background:#dfe8d7;border-radius:12px}
.sidebar-note{margin-top:70px;background:#e8ebdc;border-radius:18px;padding:22px 14px;text-align:center;color:#4c6246}.sidebar-note .leaf{font-size:27px}.sidebar-note p{font-size:12px;color:#77816e;margin-bottom:0}.profile-mini{border-top:1px solid var(--line);margin-top:22px;padding:16px 8px;font-size:13px}.profile-mini span{color:var(--muted);font-size:11px}
.page-kicker{font-size:10px;letter-spacing:2px;font-weight:700;color:var(--sage);margin-bottom:8px}.page-title{font-family:'Playfair Display',serif;font-size:36px;line-height:1.15;font-weight:700;color:#263526}.page-subtitle{color:var(--muted);font-size:14px;margin:8px 0 25px}.hero-banner{min-height:245px;border-radius:23px;padding:34px 38px;background:linear-gradient(100deg,#e4e8d7 0%,#e9eadb 48%,#d5ddc9 100%);display:flex;align-items:center;justify-content:space-between;overflow:hidden;margin-bottom:25px}.hero-copy{max-width:600px}.hero-eyebrow{font-size:10px;letter-spacing:2px;color:var(--sage-dark);font-weight:700}.hero-heading{font-family:'Playfair Display',serif;font-size:36px;line-height:1.13;color:#253624;margin:12px 0}.hero-description{color:#596653;max-width:460px;font-size:14px}.hero-food{font-size:120px;filter:drop-shadow(0 14px 14px #75836b44);padding-right:5%}
.section-heading{font-family:'Playfair Display',serif;font-size:23px;font-weight:700;color:#2c3c2b;margin:28px 0 4px}.section-help{color:var(--muted);font-size:12px;margin-bottom:14px}.welcome-line{font-size:15px;margin:18px 0;color:#53604f}.metric-card,.panel,.action-panel{background:var(--paper);border:1px solid var(--line);border-radius:17px;padding:19px 20px;min-height:125px;box-shadow:0 3px 14px #34452b08;margin-bottom:12px}.metric-top{display:flex;justify-content:space-between;align-items:center;color:#697466;font-size:12px;font-weight:600}.metric-icon{color:var(--sage);font-size:19px}.metric-value{font-size:25px;font-weight:700;color:#263526;margin:10px 0 3px}.metric-note{font-size:11px;color:#92988d}.panel{min-height:160px}.panel-title{font-size:14px;font-weight:700;color:#3c4c39;margin-bottom:16px}.big-number{font-size:29px;font-weight:700;color:#2b3d2a}.big-number span{font-size:13px;color:var(--muted);font-weight:500}.progress-track{height:11px;background:#e9e9df;border-radius:20px;margin:16px 0 10px;overflow:hidden}.progress-fill{height:100%;background:var(--sage);border-radius:20px}.muted-line{font-size:11px;color:var(--muted)}.profile-facts{display:grid;grid-template-columns:1fr 1fr;gap:14px}.profile-facts span{display:block;font-size:11px;color:var(--muted)}.profile-facts b{font-size:14px;color:#344431}.action-panel{min-height:110px}.action-icon{color:var(--sage);font-size:24px}.action-panel p{font-size:12px;color:var(--muted);margin:5px 0 0}.period-note{padding:12px 15px;background:#edf0e6;border:1px solid #e0e6d8;border-radius:12px;font-size:12px;color:#65715e;margin:12px 0 18px}.empty-state{background:var(--paper);border:1px dashed #cdd5c5;border-radius:18px;text-align:center;padding:45px 20px;color:#687462}.empty-icon{font-size:35px;color:var(--sage)}.empty-state b{display:block;font-size:17px;color:#354633;margin:10px}.empty-state p{font-size:12px;max-width:470px;margin:auto}
.stButton>button[kind="primary"],.stFormSubmitButton>button[kind="primary"]{background:var(--sage)!important;border:1px solid var(--sage)!important;color:white!important;border-radius:11px!important;font-weight:700!important}.stButton>button,.stFormSubmitButton>button{border-radius:11px!important;border-color:#d9dfd3!important;color:#42533f!important}.stTextInput input,.stNumberInput input,.stSelectbox div[data-baseweb="select"]{border-radius:10px!important;background:#fffdf8!important}.stProgress>div>div{background:var(--sage)!important}.stDataFrame{border:1px solid var(--line);border-radius:12px;overflow:hidden}.stTabs [data-baseweb="tab-list"]{gap:8px}.stTabs [data-baseweb="tab"]{background:#eeeee5;border-radius:9px 9px 0 0}
@media(max-width:800px){.page-title{font-size:29px}.hero-banner{padding:25px}.hero-heading{font-size:29px}.hero-food{font-size:70px}}

/* ---------- Consistent light theme overrides ---------- */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"],
[data-testid="stMainBlockContainer"], .stApp {
  background: #f7f5ed !important;
  color: #263126 !important;
}
header[data-testid="stHeader"], [data-testid="stToolbar"] {
  background: #f7f5ed !important;
  color: #263126 !important;
}
[data-testid="stHeader"] * { color: #263126 !important; }
[data-testid="stSidebar"], [data-testid="stSidebar"] > div {
  background: #eeefe5 !important;
  color: #263126 !important;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] small {
  color: #344331 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
  color: #344331 !important;
  background: transparent !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
  background: #dfe8d7 !important;
  border-radius: 10px !important;
}
[data-testid="stWidgetLabel"] p,
.stTextInput label, .stNumberInput label, .stSelectbox label,
.stFileUploader label, .stRadio label, .stCheckbox label,
.stDateInput label, .stTextArea label {
  color: #344331 !important;
  font-weight: 600 !important;
}
.stTextInput input, .stNumberInput input, .stTextArea textarea,
[data-baseweb="input"] input, [data-baseweb="textarea"] textarea {
  background: #fffefa !important;
  color: #263126 !important;
  border: 1px solid #d9dfd3 !important;
  border-radius: 10px !important;
  -webkit-text-fill-color: #263126 !important;
}
[data-baseweb="select"] > div,
[data-baseweb="select"] input,
[data-baseweb="popover"], [data-baseweb="menu"],
[data-baseweb="list"], [role="listbox"], [role="option"] {
  background: #fffefa !important;
  color: #263126 !important;
}
[data-baseweb="select"] *,
[data-baseweb="popover"] *, [data-baseweb="menu"] *,
[role="listbox"] *, [role="option"] * {
  color: #263126 !important;
}
[data-baseweb="select"] svg { fill: #536b4b !important; }
.stNumberInput button {
  background: #edf0e6 !important;
  color: #344331 !important;
  border-color: #d9dfd3 !important;
}
.stFileUploader section, [data-testid="stFileUploaderDropzone"] {
  background: #fffefa !important;
  border: 1px dashed #aebba5 !important;
  color: #344331 !important;
}
.stFileUploader section *, [data-testid="stFileUploaderDropzone"] * {
  color: #344331 !important;
}
.stButton > button, .stFormSubmitButton > button {
  background: #e8ede2 !important;
  color: #344331 !important;
  border: 1px solid #cbd6c3 !important;
}
.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
  background: #718866 !important;
  color: #ffffff !important;
  border: 1px solid #718866 !important;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
  border-color: #536b4b !important;
  color: #263126 !important;
}
.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover {
  background: #536b4b !important;
  color: #ffffff !important;
}
[data-testid="stAlert"] {
  background: #eef2e9 !important;
  color: #344331 !important;
  border: 1px solid #dce5d5 !important;
}
[data-testid="stAlert"] p, [data-testid="stAlert"] span {
  color: #344331 !important;
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
  background: #fffefa !important;
  color: #263126 !important;
}
[data-testid="stDataFrame"] * { color: #263126 !important; }
.stCaption, [data-testid="stCaptionContainer"] {
  color: #687462 !important;
}



/* ---------- Chat, expander and remaining dark-widget contrast fixes ---------- */
/* Streamlit chat page: force readable dark text on the warm light canvas. */
[data-testid="stChatMessage"],
[data-testid="stChatMessage"] > div,
[data-testid="stChatMessageContent"],
[data-testid="stChatMessageContent"] > div,
[data-testid="stChatMessageContent"] p,
[data-testid="stChatMessageContent"] li,
[data-testid="stChatMessageContent"] span,
[data-testid="stChatMessageContent"] strong,
[data-testid="stChatMessageContent"] em {
  color: #263126 !important;
  -webkit-text-fill-color: #263126 !important;
}
[data-testid="stChatMessage"] {
  background: #fffefa !important;
  border: 1px solid #e3e7dc !important;
  border-radius: 14px !important;
  padding: 12px 14px !important;
  margin: 10px 0 !important;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
  background: #e9eee2 !important;
}
[data-testid="stChatMessage"] pre,
[data-testid="stChatMessage"] code {
  background: #edf0e8 !important;
  color: #263126 !important;
}

/* Fixed chat composer at the bottom: remove Streamlit's dark footer. */
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stChatInput"],
[data-testid="stChatInput"] > div,
.stChatInputContainer,
[data-testid="stChatInputContainer"] {
  background: #f7f5ed !important;
  color: #263126 !important;
  border-color: #e1e4d9 !important;
  box-shadow: none !important;
}
[data-testid="stChatInput"] textarea,
[data-testid="stChatInput"] input,
[data-testid="stChatInput"] textarea:focus {
  background: #fffefa !important;
  color: #263126 !important;
  -webkit-text-fill-color: #263126 !important;
  caret-color: #263126 !important;
  border: 1px solid #d5ddce !important;
  border-radius: 12px !important;
}
[data-testid="stChatInput"] textarea::placeholder,
[data-testid="stChatInput"] input::placeholder {
  color: #788075 !important;
  -webkit-text-fill-color: #788075 !important;
  opacity: 1 !important;
}
[data-testid="stChatInput"] button {
  background: #718866 !important;
  color: #ffffff !important;
  border: 1px solid #718866 !important;
}
[data-testid="stChatInput"] button svg {
  fill: #ffffff !important;
  color: #ffffff !important;
}

/* Expander / disclosure bars (e.g. Current NutriVision context). */
[data-testid="stExpander"],
[data-testid="stExpander"] details,
[data-testid="stExpander"] details > summary,
[data-testid="stExpander"] details > div,
[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
  background: #fffefa !important;
  color: #263126 !important;
  border-color: #e1e5da !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary svg,
[data-testid="stExpander"] p,
[data-testid="stExpander"] span {
  color: #344331 !important;
  -webkit-text-fill-color: #344331 !important;
}
[data-testid="stExpander"] details > summary:hover {
  background: #f0f3eb !important;
}

/* General markdown and status text should never inherit white-on-cream. */
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span,
[data-testid="stMarkdownContainer"] strong,
[data-testid="stMarkdownContainer"] em,
[data-testid="stCaptionContainer"] p {
  color: #344331;
}
.stChatMessage [data-testid="stMarkdownContainer"] p,
.stChatMessage [data-testid="stMarkdownContainer"] li {
  color: #263126 !important;
}

</style>''',unsafe_allow_html=True)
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


# ---------- Premium Wellness UI ----------
def page_header(kicker, title, subtitle):
    st.markdown(f'<div class="page-kicker">{kicker}</div><div class="page-title">{title}</div><div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)

def metric_card(label, value, note, icon):
    st.markdown(f'<div class="metric-card"><div class="metric-top"><span>{label}</span><span class="metric-icon">{icon}</span></div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

def show_cooking_guide(food):
    guide=recipe_guides.get(norm(food))
    st.markdown('<div class="section-heading">Cooking & preparation</div><div class="section-help">A cooking guide for the food recognised by NutriVision.</div>',unsafe_allow_html=True)
    if not guide:
        st.warning(f'No guide entry was found for {food.title()}. Check that recipe_guides.json is saved at: {GUIDES}')
        st.caption(f'Loaded cooking guides: {len(recipe_guides)} / 80')
        return
    with st.container(border=True):
        st.subheader(guide.get('recipe_name',food.title()))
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
    st.markdown('<div class="brand"><div class="brand-mark">✦</div><div class="brand-name">NutriVision</div><div class="brand-caption">NUTRITION, MADE CLEAR</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="nav-label">WORKSPACE</div>', unsafe_allow_html=True)
    page=st.radio('Navigation',nav_options,key='navigation',label_visibility='collapsed')
    st.markdown('<div class="sidebar-note"><div class="leaf">❧</div><b>Healthy choices.<br>Happier you.</b><p>Understand what is on your plate.</p></div>',unsafe_allow_html=True)
    if st.session_state.profile_saved:
        st.markdown(f"<div class='profile-mini'><b>{st.session_state.profile['name']}</b><br><span>Daily target · {daily():,.0f} kcal</span></div>",unsafe_allow_html=True)
    else:
        st.caption('Create a profile to personalize your nutrition insights.')

page=page.split('  ',1)[-1] if '  ' in page else page

if page=='Overview':
    h=load_history_frame();today=pd.Timestamp.now().normalize()
    today_h=h[h.created_at.dt.normalize()==today] if not h.empty else h
    target=daily() if st.session_state.profile_saved else 0
    today_cal=float(today_h.calories.sum()) if not today_h.empty else 0
    protein=float(today_h.protein.sum()) if not today_h.empty else 0
    page_header('YOUR PERSONAL NUTRITION SPACE','Eat well. Understand better.','A thoughtful way to understand what is on your plate.')
    st.markdown('<div class="hero-banner"><div class="hero-copy"><div class="hero-eyebrow">NUTRIVISION AI</div><div class="hero-heading">Good food starts<br>with understanding.</div><div class="hero-description">Recognise Indian meals, explore nutrition and build mindful habits — one plate at a time.</div></div><div class="hero-food">🥗</div></div>',unsafe_allow_html=True)
    if not st.session_state.profile_saved:
        st.markdown('<div class="section-heading">Get started</div><div class="section-help">Create your nutrition profile to calculate a personalized daily calorie estimate.</div>',unsafe_allow_html=True)
        with st.form('profile_form'):
            a,b=st.columns(2)
            with a:
                name=st.text_input('Name');age=st.number_input('Age',1,100,22);weight=st.number_input('Weight (kg)',20.,250.,70.,.1)
            with b:
                gender=st.selectbox('Gender',['Female','Male']);height=st.number_input('Height (cm)',100.,230.,165.,.1);activity=st.selectbox('Activity level',['Sedentary','Light','Moderate','Active','Very active'])
            if st.form_submit_button('Create my profile',type='primary',use_container_width=True):
                if not name.strip():st.error('Please enter your name.')
                else:st.session_state.profile={'name':name.strip(),'age':int(age),'weight':float(weight),'height':float(height),'gender':gender,'activity':activity};st.session_state.profile_saved=True;st.rerun()
    else:
        p=st.session_state.profile;bmi=calculate_bmi(p['weight'],p['height'])
        st.markdown(f"<div class='welcome-line'>Welcome back, <b>{p['name']}</b></div>",unsafe_allow_html=True)
        a,b,c=st.columns(3)
        with a:metric_card('Daily calorie target',f'{target:,.0f} kcal','Estimated from your profile','◉')
        with b:metric_card('Calories logged today',f'{today_cal:,.0f} kcal','From meals you have saved','◌')
        with c:metric_card('Protein logged today',f'{protein:.1f} g','Across today’s saved meals','⌁')
        st.markdown('<div class="section-heading">Your nutrition at a glance</div><div class="section-help">Only meals saved in NutriVision are included in these totals.</div>',unsafe_allow_html=True)
        left,right=st.columns([1.1,1])
        with left:
            pct=min(today_cal/target*100,100) if target else 0
            st.markdown(f"<div class='panel'><div class='panel-title'>Daily calorie progress</div><div class='big-number'>{pct:.0f}% <span>of daily target</span></div><div class='progress-track'><div class='progress-fill' style='width:{pct:.1f}%'></div></div><div class='muted-line'>{max(target-today_cal,0):,.0f} kcal remaining · {today_cal:,.0f} kcal consumed</div></div>",unsafe_allow_html=True)
        with right:
            st.markdown(f"<div class='panel'><div class='panel-title'>Your profile</div><div class='profile-facts'><div><span>BMI</span><b>{bmi:.1f}</b></div><div><span>Category</span><b>{get_bmi_category(bmi)}</b></div><div><span>Activity</span><b>{p['activity']}</b></div></div></div>",unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Make your next move</div>',unsafe_allow_html=True)
    a,b=st.columns(2)
    with a:
        st.markdown('<div class="action-panel"><div class="action-icon">＋</div><b>Analyze a meal</b><p>Upload a food photo and estimate its nutrition.</p></div>',unsafe_allow_html=True)
        if st.button('Go to food analysis',use_container_width=True):st.session_state._nav_target='Analyze Food';st.rerun()
    with b:
        st.markdown('<div class="action-panel"><div class="action-icon">↗</div><b>Explore your dashboard</b><p>Understand your logged meals and nutrition trends.</p></div>',unsafe_allow_html=True)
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
        with a:st.image(img,caption='Uploaded food image',use_container_width=True)
        with b:
            st.markdown('<div class="panel"><div class="panel-title">Ready for analysis?</div><p class="section-help">NutriVision uses your trained EfficientNet-B0 model to rank the most likely food classes.</p></div>',unsafe_allow_html=True)
            if st.button('Analyze food image',type='primary',use_container_width=True):
                with st.spinner('EfficientNet-B0 is analyzing your image…'):predictions=predict(img)
                st.session_state.predictions=predictions;st.session_state.predicted_food=predictions[0]['food'];st.session_state.confidence=predictions[0]['confidence'];st.session_state.nutrition=None;st.session_state.nutrition_source=None;st.rerun()
    if st.session_state.predictions:
        food=st.session_state.predicted_food;conf=st.session_state.confidence
        st.markdown('<div class="section-heading">02 · Recognition result</div>',unsafe_allow_html=True)
        a,b,c=st.columns(3)
        with a:metric_card('Detected food',food.title(),'Top model prediction','⌖')
        with b:metric_card('Confidence',f'{conf:.1f}%','Model prediction score','◉')
        with c:metric_card('Recognition model','EfficientNet-B0','Trained image classifier','✧')
        with st.expander('View top 5 predictions'):
            for x in st.session_state.predictions:
                st.write(f"**{x['food'].title()}** · {x['confidence']:.2f}%");st.progress(min(int(x['confidence']),100))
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
            with a:metric_card('Energy',f"{n['calories']:.0f} kcal",f"For {n['portion']:.0f} g portion",'◉')
            with b:metric_card('Protein',f"{n['protein']:.1f} g",'Estimated protein','P')
            with c:metric_card('Carbohydrates',f"{n['carbs']:.1f} g",'Estimated carbohydrates','C')
            with d:metric_card('Fat',f"{n['fat']:.1f} g",'Estimated total fat','F')
            st.caption(f"Calculation source: {st.session_state.nutrition_source}")
            if st.session_state.profile_saved:
                pct=calculate_meal_percentage(n['calories'],daily())
                st.info(f"This portion represents approximately **{pct:.1f}%** of your estimated daily calorie requirement.")
            if st.button('Save this meal',type='primary'):
                pct=calculate_meal_percentage(n['calories'],daily()) if st.session_state.profile_saved else 0
                save_meal(food,conf,n['portion'],n['calories'],n['protein'],n['carbs'],n['fat'],pct);st.success('Meal saved to your history.')
            st.caption('Nutrition values are estimates. The app prioritizes prototype recipe + IFCT 2017, then IFCT matching, then a clearly labeled class-level fallback estimate.')
            # Cooking & preparation is rendered above from recipe_guides.json for every recognised food.

elif page=='Nutrition Dashboard':
    page_header('YOUR PROGRESS','Nutrition dashboard','A clear view of what you have logged, with each number tied to a selected time period.')
    h=load_history_frame()
    if h.empty:
        st.markdown('<div class="empty-state"><div class="empty-icon">◌</div><b>No meals logged yet</b><p>Analyze a food and choose “Save this meal”. Your dashboard will build from those saved records.</p></div>',unsafe_allow_html=True)
    else:
        period=st.radio('Reporting period',['Today','Last 7 days','Last 30 days'],index=0,horizontal=True,key='dashboard_period')
        now=pd.Timestamp.now();start=now.normalize() if period=='Today' else (now.normalize()-pd.Timedelta(days=6 if period=='Last 7 days' else 29))
        filtered=h[h.created_at.notna() & (h.created_at>=start) & (h.created_at<=now)]
        calories=float(filtered.calories.sum());protein=float(filtered.protein.sum());carbs=float(filtered.carbs.sum());fat=float(filtered.fat.sum());meals=len(filtered)
        target=daily() if st.session_state.profile_saved else 0
        st.markdown(f'<div class="period-note">Showing saved meals from <b>{start.strftime("%d %b %Y")}</b> to <b>{now.strftime("%d %b %Y")}</b>. All totals below use this period.</div>',unsafe_allow_html=True)
        a,b,c,d=st.columns(4)
        with a:metric_card('Meals logged',str(meals),f'In {period.lower()}','◌')
        with b:metric_card('Calories consumed',f'{calories:,.0f} kcal','Sum of saved meals','◉')
        with c:metric_card('Protein consumed',f'{protein:.1f} g','Sum of saved meals','P')
        with d:metric_card('Carbohydrates consumed',f'{carbs:.1f} g','Sum of saved meals','C')
        if period=='Today' and target:
            st.markdown('<div class="section-heading">Daily calorie progress</div><div class="section-help">Compared with your estimated daily calorie target.</div>',unsafe_allow_html=True)
            pct=min(calories/target*100,100) if target else 0
            st.markdown(f"<div class='panel'><div class='big-number'>{calories:,.0f} <span>/ {target:,.0f} kcal</span></div><div class='progress-track'><div class='progress-fill' style='width:{pct:.1f}%'></div></div><div class='muted-line'>{pct:.1f}% of target · {max(target-calories,0):,.0f} kcal remaining</div></div>",unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Macronutrient breakdown</div><div class="section-help">Total grams from meals saved during the selected period. These are intake totals, not recommended targets.</div>',unsafe_allow_html=True)
        a,b,c=st.columns(3)
        for col,label,value in [(a,'Protein',protein),(b,'Carbohydrates',carbs),(c,'Fat',fat)]:
            with col:metric_card(label,f'{value:.1f} g',f'Total in {period.lower()}','◈')
        st.markdown('<div class="section-heading">Calories by day</div><div class="section-help">Each bar represents calories from meals saved on that date.</div>',unsafe_allow_html=True)
        if not filtered.empty:
            daily_data=filtered.assign(day=filtered.created_at.dt.strftime('%d %b')).groupby('day',sort=False).calories.sum()
            st.bar_chart(daily_data)
            st.markdown('<div class="section-heading">Foods contributing to your calories</div>',unsafe_allow_html=True)
            food_data=filtered.groupby('food').calories.sum().sort_values(ascending=False).head(10)
            st.bar_chart(food_data)
        else:st.info('No meals were saved during this period.')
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
        st.dataframe(display[['Food','Confidence (%)','Portion (g)','Calories (kcal)','Protein (g)','Carbs (g)','Fat (g)','Daily target (%)','Saved at']],use_container_width=True,hide_index=True)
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
                prompt=('You are NutriVision AI, a nutrition education assistant inside an Indian food recognition app. Use supplied context as primary factual context. Do not invent nutrition values. If unavailable, say so. Do not diagnose or prescribe treatment. Keep answers concise.\n\nCURRENT CONTEXT:\n'+context+'\n\nUser question: '+q)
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
    with a:metric_card('Food classes',str(len(class_names)),'EfficientNet-B0 classifier','⌖')
    with b:metric_card('IFCT records',f'{len(df):,}','Indian Food Composition Tables','◈')
    with c:metric_card('Cooking guides',f'{len(recipe_guides):,}','Guides mapped to model classes','⌁')
    st.markdown('<div class="section-heading">System architecture</div>',unsafe_allow_html=True)
    st.code('Food Image → EfficientNet-B0 → Food Class + Confidence → Portion Selection → Prototype Recipe + IFCT 2017 → Calories & Macronutrients → Personalized Context → SQLite Meal History / Dashboard → Gemini Assistant')
    st.markdown('<div class="section-heading">Technology stack</div>',unsafe_allow_html=True)
    st.write('Python · Streamlit · PyTorch · Torchvision · EfficientNet-B0 · Pandas · SQLite · IFCT 2017 · Gemini API')
    st.markdown('<div class="section-heading">AI responsibilities</div>',unsafe_allow_html=True)
    st.write('EfficientNet-B0 performs food image classification. IFCT 2017 supports ingredient-level nutrition calculations. Gemini is used only as the conversational assistant and does not perform food recognition.')
    st.caption('Nutrition values are estimates for the selected portion and are not medical advice.')

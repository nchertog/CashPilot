from __future__ import annotations

import os
from uuid import uuid4
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from cashflow_app.model import (
    CUSTOMER_COLUMNS, TRANSACTION_COLUMNS, calculate_cash_balance, empty_customers,
    empty_transactions, ensure_customer, example_transactions, normalize_import,
    simulate_cash_paths, simulation_metrics, stable_customer_id, summarize_forecast,
    validate_transactions,
)
from cashflow_app.scenarios import build_scenario, compare_scenario
from cashflow_app.ai_analyst import (DEFAULT_MODEL, api_key, ask_gemini,
                                    gemini_access_allowed, log_ai_failure, safe_business_context)

DOLLAR = chr(36)
def currency(value: float) -> str:
    return f"-{DOLLAR}{abs(value):,.0f}" if value < 0 else f"{DOLLAR}{value:,.0f}"

st.set_page_config(page_title="CashPilot | Cash planning", page_icon="static/assets/cashpilot-mark.svg", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
:root{--cp-ink:#10232a;--cp-ink-soft:#22383e;--cp-muted:#66777a;--cp-paper:#f4f5f0;--cp-surface:#fffefa;--cp-line:#dce2dc;--cp-lime:#c8f16a;--cp-teal:#16a98e;--cp-coral:#d97165;--cp-shadow:0 18px 48px rgba(16,35,42,.08)}
html,body,[class*="css"]{font-family:ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:var(--cp-ink)}
.stApp{background:var(--cp-paper)}
h1,h2,h3{font-family:ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;letter-spacing:-.045em;color:var(--cp-ink)}
h1,.stMarkdown h1{font-size:clamp(2.2rem,4vw,3.65rem)!important;font-weight:690!important;line-height:1.02!important;color:var(--cp-ink)!important;margin:0 0 .65rem!important}
h2{font-size:1.45rem!important;font-weight:660!important}h3{font-size:1.12rem!important;font-weight:650!important}
/* Let the sidebar and workspace share one responsive row. The sidebar must
   contribute no intrinsic width when closed; the workspace then fills the row
   and its content stays centered inside the available width. */
[data-testid="stAppViewContainer"]{width:100%;max-width:100%;min-width:0;overflow-x:clip}
[data-testid="stSidebar"][data-collapsed="true"]{flex:0 0 0px!important;width:0!important;min-width:0!important;max-width:0!important;overflow:hidden!important}
[data-testid="stSidebar"][data-collapsed="false"]{flex:0 0 300px!important;width:300px!important;max-width:300px!important}
[data-testid="stMain"],.stMain{box-sizing:border-box;min-width:0;max-width:100%;flex:1 1 0!important;width:auto!important;overflow-x:clip;transition:flex-basis .28s cubic-bezier(.2,.75,.25,1),width .28s cubic-bezier(.2,.75,.25,1)}
[data-testid="stMain"] .block-container,section.main>div.block-container,.block-container{box-sizing:border-box;width:100%;max-width:1500px;margin-left:auto!important;margin-right:auto!important;padding:2rem clamp(1.5rem,4.2vw,4.4rem) 4.5rem}
[data-testid="stAppDeployButton"],#MainMenu{display:none!important}
[data-testid="stSidebar"]{box-sizing:border-box;background:var(--cp-ink)!important;border-right:0!important;min-width:270px;transition:flex-basis .28s cubic-bezier(.2,.75,.25,1),width .28s cubic-bezier(.2,.75,.25,1),max-width .28s cubic-bezier(.2,.75,.25,1)}
[data-testid="stSidebar"]>div:first-child{background:var(--cp-ink)!important}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{padding:1.55rem 1.3rem 1.8rem}
[data-testid="stSidebar"] *{color:#d4dedb}
[data-testid="stSidebar"] hr{border-color:#314248;margin:1rem .35rem}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"]{color:#84979a!important;font-size:.68rem!important;font-weight:750!important;letter-spacing:.14em!important}
[data-testid="stSidebar"] .st-key-logo_home{margin:0 0 1.45rem}
[data-testid="stSidebar"] .st-key-logo_home button{background:transparent!important;border:0!important;min-height:64px!important;padding:.3rem .4rem!important;justify-content:flex-start!important;font-size:0!important;transition:transform .18s ease,opacity .18s ease}
[data-testid="stSidebar"] .st-key-logo_home button:hover{transform:translateX(2px);opacity:.9}
[data-testid="stSidebar"] .st-key-logo_home button::before{content:"";width:224px;height:56px;display:block;flex:0 0 224px;background:url("/app/static/assets/cashpilot-wordmark.svg") left center/contain no-repeat}
.sidebar-dataset{display:flex;align-items:center;gap:.55rem;color:#d8e4db!important;font-size:.84rem;font-weight:660;margin:.5rem .55rem 1rem}
.sidebar-dataset>span{width:7px;height:7px;border-radius:50%;background:var(--cp-lime);box-shadow:0 0 0 4px rgba(200,241,106,.12)}
.sidebar-dataset small{margin-left:auto;color:#92a9a0!important;font-size:.58rem;letter-spacing:.1em;font-weight:760}
[data-testid="stSidebar"] [data-testid="stButton"] button{border:1px solid transparent!important;border-radius:11px!important;min-height:45px!important;padding:.55rem .78rem!important;font-size:.91rem!important;font-weight:570!important;justify-content:flex-start!important;transition:background-color .18s ease,border-color .18s ease,transform .18s ease,color .18s ease}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]{background:transparent!important;color:#a9bab9!important}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover{background:#1b3036!important;color:#f5f8f1!important;transform:translateX(2px)}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]{background:#233b3e!important;color:#f8fbf5!important;border-left:3px solid var(--cp-lime)!important}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] *{color:#f8fbf5!important}
[data-testid="stSidebar"] [data-testid="stExpander"]{background:#152a30;border:1px solid #2a4045;border-radius:12px}
[data-testid="stSidebar"] [data-testid="stExpander"] summary{padding:.65rem .8rem}
.stButton button,.stDownloadButton button{border-radius:11px!important;min-height:44px!important;font-weight:650!important;transition:transform .16s ease,box-shadow .16s ease,background-color .16s ease,border-color .16s ease!important}
.stButton button:hover,.stDownloadButton button:hover{transform:translateY(-1px);box-shadow:0 7px 18px rgba(16,35,42,.10)}
.stButton button:active,.stDownloadButton button:active{transform:translateY(1px) scale(.99)}
[data-testid="stBaseButton-primary"]{background:var(--cp-ink)!important;border-color:var(--cp-ink)!important;color:#f8fbf5!important}
[data-testid="stBaseButton-primary"]:hover{background:#213b40!important;border-color:#213b40!important}
[data-testid="stBaseButton-secondary"]{background:#fffefa!important;color:var(--cp-ink)!important;border-color:#ccd5ce!important}
.stTextInput input,.stNumberInput input,.stTextArea textarea,[data-testid="stSelectbox"] div[data-baseweb="select"]{background:#fffefa!important;color:var(--cp-ink)!important;border-radius:10px!important;border-color:#cbd4cd!important}
input:focus,textarea:focus,[data-baseweb="select"]:focus-within{border-color:var(--cp-teal)!important;box-shadow:0 0 0 3px rgba(22,169,142,.14)!important}
[data-testid="stFileUploader"]{background:#fffefa;border:1px dashed #91a59f;border-radius:16px;padding:10px}
[data-testid="stFileUploaderDropzone"]{background:#f4f7f1!important;border:0!important}[data-testid="stFileUploaderDropzone"] *{color:var(--cp-ink)!important;opacity:1!important}
[data-testid="stAlert"]{border-radius:12px!important}[data-testid="stAlert"] *{color:var(--cp-ink)!important}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *{color:var(--cp-muted)!important;opacity:1!important}
[data-testid="stMetric"]{background:var(--cp-surface);border:0;border-top:2px solid #d8e0d7;padding:17px 18px 15px;border-radius:0 0 13px 13px;box-shadow:none;min-height:116px}
[data-testid="stMetricLabel"]{color:var(--cp-muted)!important;font-size:.79rem!important;font-weight:680!important;letter-spacing:.025em}
[data-testid="stMetricValue"]{color:var(--cp-ink)!important;font-size:clamp(1.35rem,2.3vw,2.05rem)!important;font-weight:690!important;letter-spacing:-.055em}
[data-testid="stMetricDelta"]{font-size:.72rem!important}
[data-testid="stDataFrame"],[data-testid="stTable"]{border-radius:12px;overflow:hidden}
[data-testid="stExpander"]{background:#fffefa;border:1px solid #dce2dc;border-radius:12px;overflow:hidden}
[data-testid="stExpander"] summary{font-weight:650!important;color:var(--cp-ink)!important}
.st-key-forecast_chart_shell{background:#fffefa;border:1px solid #e2e6de;border-radius:17px;padding:.65rem .75rem .15rem;margin:.55rem 0 1.15rem;box-shadow:0 12px 38px rgba(16,35,42,.045);transition:box-shadow .22s ease,border-color .22s ease}
.st-key-forecast_chart_shell:hover{border-color:#c6d3c5;box-shadow:0 18px 44px rgba(16,35,42,.075)}
.st-key-ai_suggest_0 button,.st-key-ai_suggest_1 button,.st-key-ai_suggest_2 button,.st-key-ai_suggest_3 button{background:#eaf0e1!important;border-color:#d4dfc2!important;color:var(--cp-ink)!important;text-align:left!important;justify-content:flex-start!important}
[data-testid="stSidebar"] .st-key-logo_home [data-testid="stButton"] button{font-size:0!important;line-height:0!important;padding:.15rem .25rem!important;min-height:58px!important;overflow:hidden!important;justify-content:flex-start!important}
[data-testid="stSidebar"] .st-key-logo_home [data-testid="stButton"] button::before{flex:0 0 224px!important;width:224px!important;height:56px!important}
[data-testid="stSidebar"] .st-key-logo_home [data-testid="stMarkdownContainer"]{position:absolute!important;width:1px!important;height:1px!important;margin:-1px!important;padding:0!important;overflow:hidden!important;clip:rect(0,0,0,0)!important;white-space:nowrap!important;border:0!important}
[data-testid="stChatMessage"]{background:#fffefa;border:1px solid #e0e5de;border-radius:15px;padding:.9rem 1rem}
[data-testid="stChatInput"] textarea{border-radius:14px!important}
.eyebrow{color:#718239;text-transform:uppercase;letter-spacing:.17em;font-size:.68rem;font-weight:780;margin-bottom:.65rem}
.subtle{color:var(--cp-muted);font-size:1rem;line-height:1.6}
.landing-copy{max-width:720px;padding:1.45rem 0 1.6rem}.landing-copy h1{max-width:700px}.landing-copy p{max-width:560px;color:#5f7073;font-size:1.08rem;line-height:1.6;margin:.9rem 0 0}
.landing-kicker{display:inline-flex;align-items:center;gap:.55rem;color:#50635e;font-size:.74rem;font-weight:720;letter-spacing:.13em;text-transform:uppercase;margin-bottom:1.2rem;max-width:100%}
.landing-kicker:before{content:"";height:2px;width:25px;background:var(--cp-teal)}
.landing-art{min-height:250px;height:100%;display:flex;align-items:center;justify-content:center;position:relative;overflow:hidden;border-radius:26px;background:#dfe9d4;padding:1rem}
.landing-art:after{content:"";position:absolute;inset:12px;border:1px solid rgba(16,35,42,.1);border-radius:19px;pointer-events:none}
.landing-art svg{width:100%;max-width:450px;height:auto;position:relative;z-index:1}
.action-heading{font-size:1.05rem;font-weight:720;letter-spacing:-.03em;color:var(--cp-ink);margin:.4rem 0 .45rem}
.action-copy{min-height:3.1rem;color:var(--cp-muted);font-size:.86rem;line-height:1.5;margin-bottom:.7rem}
.action-index{font-size:.68rem;letter-spacing:.12em;font-weight:760;color:#8a9a91}
.action-rule{height:1px;background:#d8dfd7;margin:1.1rem 0 .8rem}
.hero-ribbon{display:flex;align-items:center;gap:0;flex-wrap:wrap;margin:.6rem 0 1.15rem;border-top:1px solid var(--cp-line);border-bottom:1px solid var(--cp-line);padding:.9rem 0}
.hero-ribbon span{color:var(--cp-muted);font-size:.7rem;letter-spacing:.12em;font-weight:750;text-transform:uppercase;margin-right:.65rem}
.hero-ribbon strong{color:var(--cp-ink);font-size:.93rem;font-weight:690;margin-right:1.7rem}
.summary-strip{position:relative;background:var(--cp-ink);color:#f4f7ee;border-radius:16px;padding:1rem 1.2rem 1.05rem 1.4rem;margin:.5rem 0 1.1rem;overflow:visible;min-width:0}
.summary-strip:before{content:"";position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--cp-lime)}
.summary-strip .eyebrow{color:var(--cp-lime);margin:0 0 .28rem}.summary-strip div:last-child{font-size:1rem;line-height:1.55}
.risk{padding:15px 17px;border-radius:13px;border:1px solid;min-height:112px;background:#fffefa}
.risk-low{border-color:#add9c5;background:#eff8f1}.risk-mid{border-color:#e4cc86;background:#fff7df}.risk-high{border-color:#e4aaa0;background:#fff0eb}
.risk-label{font-size:.77rem;font-weight:700;color:#53676a}.risk-value{font-size:clamp(1.45rem,2.5vw,2.05rem);font-weight:720;letter-spacing:-.05em;color:var(--cp-ink);margin-top:5px}.risk-note{font-size:.7rem;color:#617273;margin-top:3px}
.chart-heading{display:flex;align-items:flex-end;justify-content:space-between;gap:1rem;flex-wrap:wrap;margin:1.7rem 0 .35rem;min-width:0}.chart-heading h3{margin:0}.chart-heading p{font-size:.78rem;color:var(--cp-muted);margin:0;max-width:100%;overflow-wrap:anywhere}
.chart-shell{background:#fffefa;border:1px solid #e2e6de;border-radius:17px;padding:.75rem .65rem .3rem;margin:.65rem 0 1.3rem;box-shadow:0 9px 30px rgba(16,35,42,.035)}
.ai-hero{background:var(--cp-ink);color:#f8fbf5;border-radius:22px;padding:1.7rem 1.8rem 1.8rem;position:relative;overflow:hidden;margin:.8rem 0 1.3rem}
.ai-hero:after{content:"";position:absolute;width:210px;height:210px;border:1px solid rgba(200,241,106,.28);border-radius:50%;right:-65px;top:-100px;box-shadow:0 0 0 24px rgba(200,241,106,.05),0 0 0 49px rgba(200,241,106,.035)}
.ai-hero .eyebrow{color:var(--cp-lime)}.ai-hero h1{color:#f8fbf5!important;font-size:clamp(2rem,3.3vw,3rem)!important;max-width:700px}.ai-hero p{max-width:650px;color:#b8c8c5;line-height:1.65;margin:.5rem 0 0}
.ai-offline{background:#fffefa;border:1px solid #dce2dc;border-radius:16px;padding:1.2rem 1.3rem;display:flex;gap:1rem;align-items:flex-start}
.ai-orbit{flex:0 0 42px;width:42px;height:42px;border-radius:13px;background:#e8f0d9;color:#425622;display:grid;place-items:center;font-size:1.2rem;font-weight:800}
.ai-offline strong{display:block;font-size:.98rem;margin:.05rem 0 .3rem}.ai-offline span{display:block;color:var(--cp-muted);font-size:.88rem;line-height:1.5}
.st-key-home_upload .stFileUploader{margin-top:.2rem}
@media(max-width:760px){section.main>div.block-container{padding:1.3rem 1.1rem 3rem}.landing-copy{padding:.7rem 0 1.2rem}.landing-copy h1{font-size:2.45rem!important;max-width:12ch}.landing-kicker{font-size:.62rem;letter-spacing:.1em}.landing-art{min-height:190px;margin:.2rem 0 .7rem}.landing-copy p{font-size:.98rem}.action-copy{min-height:0}.chart-heading{align-items:flex-start;flex-direction:column;gap:.2rem}.summary-strip{padding-right:1rem}.hero-ribbon{gap:.35rem}.hero-ribbon strong{margin-right:.85rem}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{scroll-behavior:auto!important;animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}}
</style>""", unsafe_allow_html=True)

defaults = {"transactions": empty_transactions(), "customers": empty_customers(), "active_dataset": None,
            "page": "Home", "starting_cash": 18000.0, "forecast_days": 90, "pending_dataset": None,
            "pending_customer_delete": None, "max_delays": {}, "upload_generation": 0}
defaults["scenario"] = {"customer_delays": {}, "invoice_delays": {}, "payment_reductions": {},
                        "new_customers": [], "new_payments": [], "unexpected_expenses": [], "hires": []}
defaults["ai_messages"] = []
defaults["ai_consent"] = False
for k,v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v
BLANK = pd.DataFrame(columns=["expected day","customer","description","amount","repeat every days"])
POPULATED = pd.DataFrame([
    {"expected day":7,"customer":"Pine & Harbor Design","description":"Invoice 1042","amount":12500,"repeat every days":0},
    {"expected day":19,"customer":"","description":"Payroll","amount":-7200,"repeat every days":14},
    {"expected day":28,"customer":"","description":"Studio rent","amount":-2100,"repeat every days":30},
    {"expected day":43,"customer":"Pine & Harbor Design","description":"Invoice 1051","amount":6400,"repeat every days":0},
    {"expected day":55,"customer":"Copperline Market","description":"Invoice 881","amount":9800,"repeat every days":0},
])

def cached_paths(tx: pd.DataFrame, cash: float, days: int, delays: dict[str,int], runs: int=10000, seed: int=42):
    """Keep simulation results in this browser session, never a process-wide cache."""
    import hashlib
    if "simulation_cache" not in st.session_state:
        st.session_state.simulation_cache = {}
    stable = tx.sort_values("transaction_id").to_json(orient="split", double_precision=10)
    key_data = f"{stable}|{cash}|{days}|{sorted(delays.items())}|{runs}|{seed}"
    key = hashlib.sha256(key_data.encode("utf-8")).hexdigest()
    cache = st.session_state.simulation_cache
    if key not in cache:
        paths = simulate_cash_paths(tx,cash,days,delays,runs,seed)
        cache[key] = (np.percentile(paths,[5,50,95],axis=0), paths.min(axis=1))
        while len(cache) > 8:
            cache.pop(next(iter(cache)))
    return cache[key]


def names_by_id(customers):
    if customers is None or customers.empty:
        return {}
    return dict(zip(customers.customer_id.astype(str),customers.name.astype(str)))


def commit_data(tx, customers, source):
    st.session_state.transactions=validate_transactions(tx)
    st.session_state.customers=customers.copy().reset_index(drop=True) if not customers.empty else empty_customers()
    st.session_state.active_dataset=source
    st.session_state.max_delays={str(r.customer_id):int(r.max_delay_days) for r in st.session_state.customers.itertuples(index=False)}
    st.session_state.pending_dataset=None
    st.session_state.upload_generation += 1
    st.session_state.page=st.session_state.get("pending_next_page", "Overview")
    st.session_state.pop("pending_next_page", None)
    st.session_state.pop("scenario_customer",None)
    st.session_state.pop("scenario_delay",None)
    st.session_state.scenario={"customer_delays":{},"invoice_delays":{},"payment_reductions":{},
        "new_customers":[],"new_payments":[],"unexpected_expenses":[],"hires":[]}
    st.session_state.ai_messages=[]
    st.session_state.ai_consent=False


def map_and_preview(upload,key_prefix):
    if upload is None:
        return
    try:
        raw=pd.read_csv(upload)
    except pd.errors.EmptyDataError:
        st.error("This CSV is empty. Add forecast rows to a template and upload again."); return
    except Exception as exc:
        st.error(f"Could not read this CSV. Check the file format. ({exc})"); return
    if raw.empty:
        st.error("This CSV has column headers but no transaction rows."); return
    st.markdown("#### Match your columns")
    st.caption("Choose the columns for day, description and amount. Customer and repeat schedule are optional.")
    options=["— Not provided —"]+list(raw.columns)
    norm={str(c).strip().casefold().replace("_"," "):c for c in raw.columns}
    aliases={"day":["day","payment day","forecast day","days from today","expected day"],
             "description":["description","memo","item","transaction"],
             "amount":["amount","cash flow","value"],
             "customer":["customer","client","payer","account"],
             "repeat_every_days":["repeat every days","repeat interval days","interval days","interval"],
             "transaction_id":["transaction id","id"]}
    mapping={}
    for keys in [["day","description","amount"],["customer","repeat_every_days","transaction_id"]]:
        row=st.columns(3)
        for i,k in enumerate(keys):
            guess=next((norm[a] for a in aliases[k] if a in norm),None)
            mapping[k]=row[i].selectbox(k.replace("_"," ").title(),options,index=options.index(guess) if guess in options else 0,key=f"{key_prefix}_{k}")
            if mapping[k]=="— Not provided —": mapping[k]=None
    st.dataframe(raw.head(8),width="stretch",hide_index=True)
    try:
        preview, people=normalize_import(raw,mapping,empty_customers())
        names=names_by_id(people)
        st.caption(f"Preview: {len(preview)} cash flows · {len(people)} customers. Uploads replace the schedule, so repeating the same upload won’t duplicate rows.")
        view=preview.copy(); view["customer"]=view.customer_id.map(names).fillna("")
        st.dataframe(view[["day","customer","description","amount","repeat_every_days"]],width="stretch",hide_index=True)
        if st.button("Use this forecast",type="primary",key=f"{key_prefix}_stage"):
            stage_or_commit(preview, people, "csv", "Overview")
            st.rerun()
    except ValueError as exc:
        st.error(f"Check the mapped columns and values: {exc}")


def demo_data():
    tx=example_transactions(365)
    people=pd.DataFrame([
        {"customer_id":stable_customer_id("Northwind Studio"),"name":"Northwind Studio","max_delay_days":30},
        {"customer_id":stable_customer_id("Juniper Works"),"name":"Juniper Works","max_delay_days":15},
        {"customer_id":stable_customer_id("Harbor Supply"),"name":"Harbor Supply","max_delay_days":7},
    ],columns=CUSTOMER_COLUMNS)
    return tx,people


def has_user_data() -> bool:
    return (st.session_state.active_dataset in ("csv", "manual") and
            (not st.session_state.transactions.empty or not st.session_state.customers.empty))


def source_label(source: str) -> str:
    return {"csv": "uploaded data", "manual": "your forecast", "demo": "demo data"}.get(source, "new data")


def stage_or_commit(tx, people, source: str, next_page: str) -> None:
    if has_user_data():
        st.session_state.pending_dataset={"transactions":tx,"customers":people,"source":source}
        st.session_state.pending_next_page=next_page
    else:
        st.session_state.pending_next_page=next_page
        commit_data(tx,people,source)


@st.dialog("Switch forecast?")
def replacement_dialog():
    pending=st.session_state.pending_dataset
    st.markdown(f"This replaces {source_label(st.session_state.active_dataset)} with {source_label(pending['source'])}. Your starting cash and forecast length will stay the same.")
    left,right=st.columns(2)
    if left.button("Switch forecast",type="primary",use_container_width=True):
        commit_data(pending["transactions"],pending["customers"],pending["source"])
        st.rerun()
    if right.button("Keep my forecast",use_container_width=True):
        st.session_state.pending_dataset=None
        st.session_state.pop("pending_next_page",None)
        st.rerun()


@st.dialog("Delete customers?")
def customer_delete_dialog():
    names=st.session_state.pending_customer_delete
    people=st.session_state.customers
    tx=st.session_state.transactions
    ids=set(people.loc[people.name.isin(names),"customer_id"].astype(str))
    linked=int(tx.customer_id.isin(ids).sum())
    st.markdown(f"Remove {len(names)} customers and {linked} linked cash flows from this forecast?")
    left,right=st.columns(2)
    if left.button("Delete selected",type="primary",use_container_width=True):
        st.session_state.customers=people[~people.customer_id.isin(ids)].reset_index(drop=True)
        st.session_state.transactions=tx[~tx.customer_id.isin(ids)].reset_index(drop=True)
        for cid in ids:
            st.session_state.max_delays.pop(cid,None)
        st.session_state.pending_customer_delete=None
        st.rerun()
    if right.button("Cancel",use_container_width=True):
        st.session_state.pending_customer_delete=None
        st.rerun()


with st.sidebar:
    if st.button("CashPilot",key="logo_home",use_container_width=True):
        st.session_state.page="Home"; st.rerun()
    st.caption("CASH FLOW, IN FOCUS")
    if st.session_state.active_dataset=="demo":
        st.markdown("<div class='sidebar-dataset'><span></span> Demo workspace <small>FICTIONAL DATA</small></div>",unsafe_allow_html=True)
    elif st.session_state.active_dataset:
        dataset_label="CSV forecast" if st.session_state.active_dataset=="csv" else "Your forecast"
        st.markdown(f"<div class='sidebar-dataset'><span></span> {dataset_label}</div>",unsafe_allow_html=True)
    st.divider()
    if st.session_state.active_dataset:
        st.caption("WORKSPACE")
        navigation_icons={"Overview":"◧","Transactions":"⇆","Scenario Analysis":"↗","AI Analyst":"✳"}
        for label in ["Overview","Transactions","Scenario Analysis","AI Analyst"]:
            active=st.session_state.page==label
            if st.button(f"{navigation_icons[label]}   {label}",key=f"nav_{label}",use_container_width=True,type="primary" if active else "secondary"):
                st.session_state.page=label; st.rerun()
        st.divider()
        if st.button("＋  Create a Forecast",key="new_forecast",use_container_width=True):
            stage_or_commit(empty_transactions(),empty_customers(),"manual","Transactions")
            st.rerun()
        with st.expander("Forecast settings"):
            st.session_state.starting_cash=st.number_input("Starting cash",min_value=0.0,value=float(st.session_state.starting_cash),step=1000.0,key="setting_cash")
            st.session_state.forecast_days=st.slider("Forecast duration (days)",30,365,int(st.session_state.forecast_days),1,key="setting_days")
    with st.expander("Legal & privacy"):
        for legal_label in ("Privacy Notice", "Terms of Use", "Financial & AI Disclaimer", "Third-Party Services"):
            if st.button(legal_label,key=f"legal_{legal_label}",use_container_width=True):
                st.session_state.page=legal_label; st.rerun()

page=st.session_state.page
if st.session_state.pending_dataset is not None:
    replacement_dialog()
if st.session_state.pending_customer_delete is not None:
    customer_delete_dialog()

legal_files={"Privacy Notice":"legal/privacy.md", "Terms of Use":"legal/terms.md",
    "Financial & AI Disclaimer":"legal/financial-ai-disclaimer.md", "Third-Party Services":"legal/third-party-services.md"}
if page in legal_files:
    st.markdown(f"<div class='eyebrow'>CashPilot · Draft disclosure</div><h1>{page}</h1>",unsafe_allow_html=True)
    st.markdown(open(legal_files[page],encoding="utf-8").read())
    if st.button("Back to CashPilot",type="primary",key="legal_back"):
        st.session_state.page="Overview" if st.session_state.active_dataset else "Home"; st.rerun()
    st.stop()

if page=="Home":
    hero_copy,hero_art=st.columns([1.22,.9],gap="large",vertical_alignment="center")
    with hero_copy:
        st.markdown('''<div class="landing-copy"><div class="landing-kicker">A clearer view of what comes next</div>
        <h1>Know what your cash<br><em>can do next.</em></h1>
        <p>Build a practical picture of your runway, test a few moves, and make the next decision with more confidence.</p></div>''',unsafe_allow_html=True)
    with hero_art:
        st.markdown('''<div class="landing-art" aria-label="Abstract cash flow outlook illustration">
        <svg viewBox="0 0 520 300" role="img" aria-label="A rising cash flow path across a forecast timeline">
          <path d="M54 237H468M54 177H468M54 117H468M54 57H468" fill="none" stroke="#10232a" stroke-opacity=".11" stroke-width="1"/>
          <path d="M54 228C112 218 124 192 177 197S255 185 284 142 348 135 375 111 424 86 468 54V237H54Z" fill="#c8f16a" fill-opacity=".72"/>
          <path d="M54 228C112 218 124 192 177 197S255 185 284 142 348 135 375 111 424 86 468 54" fill="none" stroke="#10232a" stroke-width="4" stroke-linecap="round"/>
          <path d="m446 55 23-2-1 22" fill="none" stroke="#10232a" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
          <circle cx="177" cy="197" r="7" fill="#16a98e" stroke="#fffefa" stroke-width="4"/>
          <circle cx="284" cy="142" r="7" fill="#16a98e" stroke="#fffefa" stroke-width="4"/>
          <circle cx="375" cy="111" r="7" fill="#16a98e" stroke="#fffefa" stroke-width="4"/>
          <text x="55" y="270" fill="#506267" font-family="system-ui,sans-serif" font-size="12" font-weight="700" letter-spacing="2">TODAY</text>
          <text x="397" y="270" fill="#506267" font-family="system-ui,sans-serif" font-size="12" font-weight="700" letter-spacing="2">OUTLOOK</text>
          <rect x="304" y="30" width="140" height="42" rx="12" fill="#10232a"/>
          <circle cx="324" cy="51" r="4" fill="#c8f16a"/><text x="337" y="55" fill="#f4f5f0" font-family="system-ui,sans-serif" font-size="11" font-weight="700" letter-spacing="1.2">CASH FLOW</text>
        </svg></div>''',unsafe_allow_html=True)
    st.markdown("<div class='action-rule'></div><div class='eyebrow'>Start with one step</div>",unsafe_allow_html=True)
    if st.session_state.active_dataset:
        st.markdown(f"<div class='hero-ribbon'><span>Saved in this session</span><strong>{len(st.session_state.transactions)} cash flows</strong><span>Workspace</span><strong>{source_label(st.session_state.active_dataset).title()}</strong></div>",unsafe_allow_html=True)
    upload_col,manual_col,demo_col=st.columns([1.15,1,1],gap="large")
    with upload_col:
        st.markdown('<div class="action-index">01 / ADD YOUR DATA</div><div class="action-heading">Upload financial data</div><div class="action-copy">Bring in expected customer payments and the costs you know are coming.</div>',unsafe_allow_html=True)
        upload=st.file_uploader("Choose a CSV file",type=["csv"],key=f"home_upload_{st.session_state.upload_generation}",label_visibility="collapsed")
        if upload is not None:
            map_and_preview(upload,"home")
        with st.expander("Optional CSV downloads"):
            st.download_button("Download blank template",BLANK.to_csv(index=False),"cashpilot_blank_template.csv","text/csv",use_container_width=True)
            st.download_button("Download populated example",POPULATED.to_csv(index=False),"cashpilot_populated_example.csv","text/csv",use_container_width=True)
    with manual_col:
        st.markdown('<div class="action-index">02 / START FRESH</div><div class="action-heading">Create a forecast</div><div class="action-copy">Enter expected payments, payroll, rent, and other costs by hand.</div>',unsafe_allow_html=True)
        if st.button("Create a Forecast",type="primary",use_container_width=True):
            stage_or_commit(empty_transactions(),empty_customers(),"manual","Transactions")
            st.rerun()
    with demo_col:
        st.markdown('<div class="action-index">03 / TAKE A LOOK</div><div class="action-heading">Try a demo</div><div class="action-copy">Explore a fictional business outlook with invoices and recurring costs.</div>',unsafe_allow_html=True)
        if st.button("Try a Demo",use_container_width=True):
            tx,people=demo_data()
            stage_or_commit(tx,people,"demo","Overview")
            st.rerun()
    st.stop()

if st.session_state.active_dataset is None:
    st.session_state.page="Home"; st.rerun()

if page=="Transactions":
    st.markdown('<div class="eyebrow">Workspace data</div><h1>Transactions & customers</h1>',unsafe_allow_html=True)
    st.caption("Add customer invoices, other incoming payments, and the expenses you expect to pay.")
    tx=validate_transactions(st.session_state.transactions)
    people=st.session_state.customers.copy()
    st.markdown("#### Add a customer")
    with st.form("add_customer",clear_on_submit=True):
        new_name=st.text_input("Customer or payer name",placeholder="e.g. Pine & Harbor Design")
        add=st.form_submit_button("Add customer",type="primary")
    if add:
        try:
            people,cid=ensure_customer(people,new_name)
            st.session_state.customers=people
            st.session_state.max_delays.setdefault(cid,0); st.rerun()
        except ValueError as exc: st.error(str(exc))
    st.markdown("#### Customers and payment uncertainty")
    people=st.session_state.customers.copy()
    if people.empty:
        st.caption("No customers yet. Expenses and other cash flows can be entered without a customer.")
    else:
        pview=people[["customer_id","name","max_delay_days"]].copy()
        edited_people=st.data_editor(pview,hide_index=True,width="stretch",num_rows="fixed",
            column_order=["name","max_delay_days"],
            column_config={"name":st.column_config.TextColumn("Customer",required=True),
                           "max_delay_days":st.column_config.NumberColumn("Maximum payment delay (days)",min_value=0,max_value=180,step=1,
                               help="Monte Carlo simulation draws a whole-day delay from zero through this maximum. In each run, invoices for the same customer share one delay.")},
            key="customer_editor")
        if not edited_people.equals(pview):
            edited_people["name"]=edited_people.name.astype(str).str.strip()
            if edited_people.name.eq("").any() or edited_people.name.duplicated().any():
                st.error("Customer names must be present and unique.")
            else:
                st.session_state.customers=edited_people[CUSTOMER_COLUMNS].reset_index(drop=True)
                for row in st.session_state.customers.itertuples(index=False):
                    st.session_state.max_delays[str(row.customer_id)]=int(row.max_delay_days)
                st.rerun()
        remove=st.multiselect("Select customers to delete",people.name.tolist(),key="delete_customer_names")
        if st.button("Review customer deletion",disabled=not remove,key="delete_customers"):
            st.session_state.pending_customer_delete=remove
            st.rerun()

    st.markdown("#### Add an expected cash flow")
    lookup=names_by_id(st.session_state.customers)
    with st.form("add_cashflow",clear_on_submit=True):
        a,b,c=st.columns(3)
        with a:
            day=st.number_input("Expected day from today",min_value=0,max_value=10000,step=1)
            desc=st.text_input("Description",placeholder="Invoice, payroll, rent…")
        with b:
            amount=st.number_input("Amount (positive = incoming; negative = outgoing)",value=0.0,step=100.0,format="%.2f")
            customer=st.selectbox("Customer (optional)",["No customer"]+list(lookup.values()))
        with c:
            schedule=st.selectbox("Schedule",["One-time","Recurring"])
            interval=st.number_input("Repeat every (days)",min_value=1,max_value=3650,value=30,disabled=schedule=="One-time")
        submit=st.form_submit_button("Add cash flow",type="primary")
    if submit:
        try:
            if not desc.strip(): raise ValueError("Add a short description.")
            cid=next((k for k,v in lookup.items() if v==customer),"")
            row={"transaction_id":str(uuid4()),"customer_id":cid,"day":int(day),"description":desc.strip(),
                 "amount":float(amount),"repeat_every_days":int(interval) if schedule=="Recurring" else 0}
            st.session_state.transactions=validate_transactions(pd.concat([tx,pd.DataFrame([row])],ignore_index=True)); st.rerun()
        except ValueError as exc: st.error(str(exc))
    st.markdown("#### Expected payments and expenses")
    tx=validate_transactions(st.session_state.transactions); lookup=names_by_id(st.session_state.customers)
    view=tx.copy(); view["customer"]=view.customer_id.map(lookup).fillna("")
    shown=view[["day","customer","description","amount","repeat_every_days","transaction_id"]]
    edited=st.data_editor(shown,width="stretch",hide_index=True,num_rows="dynamic",
        column_order=["day","customer","description","amount","repeat_every_days"],
        column_config={"day":st.column_config.NumberColumn("Expected day",min_value=0,step=1),
                       "customer":st.column_config.SelectboxColumn("Customer",options=[""]+list(lookup.values())),
                       "description":st.column_config.TextColumn("Description",required=True),
                       "amount":st.column_config.NumberColumn("Amount",format="$%.2f",required=True),
                       "repeat_every_days":st.column_config.NumberColumn("Repeat interval (days; 0 = one-time)",min_value=0,max_value=3650,step=1)},key="transaction_editor")
    try:
        out=edited.copy(); out["customer_id"]=out.customer.map({v:k for k,v in lookup.items()}).fillna("")
        st.session_state.transactions=validate_transactions(out[TRANSACTION_COLUMNS])
        st.caption(f"{len(st.session_state.transactions)} cash flows saved. Repeating entries are expanded in each forecast without changing your schedule.")
    except (ValueError,KeyError,AttributeError) as exc: st.error(f"Please review the transaction table: {exc}")
    with st.expander("Use a different forecast"):
        map_and_preview(st.file_uploader("Choose a CSV file",type=["csv"],key=f"transaction_upload_{st.session_state.upload_generation}"),"transaction")
    st.stop()

tx=validate_transactions(st.session_state.transactions)
days=int(st.session_state.forecast_days); cash=float(st.session_state.starting_cash)
delays={str(r.customer_id):int(st.session_state.max_delays.get(str(r.customer_id),r.max_delay_days))
        for r in st.session_state.customers.itertuples(index=False)}
det=calculate_cash_balance(tx,cash,days)
metrics=summarize_forecast(det)
if page=="Scenario Analysis":
    st.markdown('<div class="eyebrow">SCENARIO ANALYSIS</div><h1>Test changes to your cash outlook.</h1>',unsafe_allow_html=True)
    st.markdown('<div class="subtle">Adjust customer payments, add revenue or expenses, and model hiring costs alongside your current forecast.</div>',unsafe_allow_html=True)
    st.markdown('<div class="hero-ribbon"><span>Baseline forecast</span><strong>Unchanged</strong><span>Scenario adjustments</span><strong>Combined</strong><span>Payment uncertainty</span><strong>Simulated separately</strong></div>',unsafe_allow_html=True,
        help="Cash-flow changes in the scenario are applied first. Monte Carlo simulation then adds each customer's configured random payment delay. Your baseline transactions remain unchanged.")
    st.markdown("#### Payment timing and amounts")
    customer_names=names_by_id(st.session_state.customers)
    if not customer_names:
        st.caption("No customer payments yet. You can still add expenses and employees below.")
    else:
        with st.form("scenario_payment_change",clear_on_submit=True):
            col1,col2,col3=st.columns([1.6,1.2,1.2])
            target=col1.selectbox("Customer or invoice",["A whole customer"]+list(customer_names.values())+
                [f"Invoice · {r.description} · day {r.day} · {currency(r.amount)}" for r in tx.itertuples(index=False) if r.amount>0])
            change=col2.selectbox("Change",["Delay payment","Reduce payment"])
            value=col3.number_input("Delay (days)" if change=="Delay payment" else "Payment reduction (%)",min_value=0,max_value=365 if change=="Delay payment" else 100,value=15 if change=="Delay payment" else 25)
            if st.form_submit_button("Add payment change",type="primary"):
                if target=="A whole customer": st.warning("Choose a customer or invoice to change.")
                elif target in customer_names.values():
                    cid=next(k for k,v in customer_names.items() if v==target)
                    key="customer_delays" if change=="Delay payment" else "payment_reductions"
                    if key=="payment_reductions": st.warning("Select a specific invoice to reduce.")
                    else: st.session_state.scenario[key][cid]=int(value)
                else:
                    candidates=[r for r in tx.itertuples(index=False) if r.amount>0 and target==f"Invoice · {r.description} · day {r.day} · {currency(r.amount)}"]
                    if candidates:
                        row=candidates[0]; key="invoice_delays" if change=="Delay payment" else "payment_reductions"
                        st.session_state.scenario[key][str(row.transaction_id)]=int(value)
    sc=st.session_state.scenario
    if any(sc[k] for k in ("customer_delays","invoice_delays","payment_reductions")):
        st.caption(f"Payment changes added: {sum(len(sc[k]) for k in ('customer_delays','invoice_delays','payment_reductions'))}")
    st.markdown("#### Add cash flows and hires")
    with st.expander("Add a new customer payment"):
        with st.form("scenario_new_payment",clear_on_submit=True):
            name=st.text_input("Customer name"); day_new=st.number_input("Payment expected on day",min_value=0,max_value=3650,value=30)
            amount_new=st.number_input("Expected amount",min_value=1.0,value=5000.0,step=500.0)
            uncertainty_new=st.number_input("Maximum payment delay (days)",min_value=0,max_value=180,value=0,
                help="The Monte Carlo simulation samples a whole-day delay from zero through this maximum. All invoices for this customer share one sampled delay in each run.")
            if st.form_submit_button("Add customer payment"):
                if not name.strip(): st.error("Add a customer name.")
                else:
                    cid=stable_customer_id(name.strip())
                    if cid in st.session_state.customers.customer_id.astype(str).tolist():
                        st.error("That customer is already in the original forecast.")
                    elif any(x["customer_id"]==cid for x in sc["new_customers"]): st.error("That customer is already in this scenario.")
                    else:
                        sc["new_customers"].append({"customer_id":cid,"name":name.strip(),"max_delay_days":int(uncertainty_new)})
                        sc["new_payments"].append({"customer_id":cid,"customer_name":name.strip(),"day":int(day_new),"amount":float(amount_new),"description":"New customer payment"})
    with st.expander("Add an unexpected expense"):
        with st.form("scenario_expense",clear_on_submit=True):
            expense_desc=st.text_input("What is the expense?"); expense_day=st.number_input("Expense day",min_value=0,max_value=3650,value=7); expense_amount=st.number_input("Expense amount",min_value=1.0,value=1000.0,step=100.0)
            if st.form_submit_button("Add expense"):
                sc["unexpected_expenses"].append({"description":expense_desc.strip() or "Unexpected expense","day":int(expense_day),"amount":float(expense_amount)})
    with st.expander("Add employee costs"):
        with st.form("scenario_hire",clear_on_submit=True):
            hire_label=st.text_input("Role or group name",placeholder="Operations team"); hire_start=st.number_input("Start day",min_value=0,max_value=3650,value=30); hire_monthly=st.number_input("Monthly cost per employee",min_value=1.0,value=6000.0,step=500.0); hire_count=st.number_input("Number of employees",min_value=1,max_value=100,value=1)
            if st.form_submit_button("Add employee cost"):
                sc["hires"].append({"label":hire_label.strip() or "New employee","start_day":int(hire_start),"monthly_cost":float(hire_monthly),"count":int(hire_count)})
    added_count=sum(len(sc[k]) for k in ("new_customers","new_payments","unexpected_expenses","hires"))
    if added_count: st.caption(f"Added {added_count} scenario items. Select Reset scenario to start over.")
    if st.button("Reset scenario",disabled=not any(bool(sc[k]) for k in sc),key="reset_scenario"):
        st.session_state.scenario={k:{} if k in ("customer_delays","invoice_delays","payment_reductions") else [] for k in sc}
        st.rerun()
    try:
        scenario_tx=build_scenario(tx,st.session_state.customers,**sc)
        new_delays={x["customer_id"]:int(x["max_delay_days"]) for x in sc["new_customers"]}
        comparison=compare_scenario(tx,scenario_tx,cash,days,delays,runs=2000,seed=42,additional_customer_delays=new_delays)
        om,sm2=comparison["original_metrics"],comparison["scenario_metrics"]
        st.markdown("### Forecast comparison")
        st.caption("Scenario adjustments are applied to the baseline first. Monte Carlo simulation then applies customer payment delays; the saved forecast remains unchanged.",
            help="Fixed changes to dates, amounts, expenses, or hiring are included in every scenario path. Random payment delays are sampled separately for each simulation run.")
        metric_rows=[]
        for label,key in [("Ending cash","Ending cash"),("Minimum projected cash","Minimum cash"),("First deterministic shortage","First shortage day"),("Cash shortage probability","Probability of cash shortage"),("Additional cash reserve (95% target)","Reserve")]:
            def show(m):
                v=m[key]
                if v is None:return "No shortage projected" if key=="First shortage day" else "None"
                return f"Day {v}" if key=="First shortage day" else (f"{v:.1%}" if key=="Probability of cash shortage" else currency(float(v)))
            metric_rows.append({"Result":label,"Original forecast":show(om),"With scenario":show(sm2)})
        st.dataframe(pd.DataFrame(metric_rows),hide_index=True,width="stretch")
        st.caption("Ending cash, minimum balance, and first shortage date are deterministic. Cash shortage probability and the additional reserve are estimated from 2,000 seeded Monte Carlo runs.",
            help="A cash shortage is any simulated path with a minimum daily balance below $0. The reserve is the amount required to bring the 5th percentile of simulated minimum balances to $0, subject to the model assumptions.")
        comp=pd.DataFrame({"Day":comparison["days"],"Original forecast":comparison["original_path"].values,"Scenario":comparison["scenario_path"].values,
            "Original median":comparison["original_band"][1],"Scenario median":comparison["scenario_band"][1]})
        bands_view=pd.concat([pd.DataFrame({"Day":comparison["days"],"Forecast":"Original forecast","Lower":comparison["original_band"][0],"Upper":comparison["original_band"][2]}),
                              pd.DataFrame({"Day":comparison["days"],"Forecast":"Scenario","Lower":comparison["scenario_band"][0],"Upper":comparison["scenario_band"][2]})],ignore_index=True)
        color=alt.Color("Forecast:N",scale=alt.Scale(domain=["Original forecast","Scenario"],range=["#10232a","#16a98e"]),legend=alt.Legend(orient="top",labelColor="#506267",titleColor="#506267"))
        areas=alt.Chart(bands_view).mark_area(opacity=.13).encode(x=alt.X("Day:Q",title="Day in forecast"),y=alt.Y("Lower:Q",title="Cash balance",axis=alt.Axis(format="$,.0f")),y2="Upper:Q",color=color)
        lines=alt.Chart(comp).transform_fold(["Original forecast","Scenario"],as_=["Forecast","Cash"]).mark_line(strokeWidth=2.5).encode(
            x="Day:Q",y="Cash:Q",color=color,tooltip=["Day:Q","Forecast:N",alt.Tooltip("Cash:Q",format="$,.0f")])
        original_median=alt.Chart(comp).mark_line(color="#647476",strokeDash=[5,4],strokeWidth=1.6,opacity=.78).encode(x="Day:Q",y="Original median:Q")
        scenario_median=alt.Chart(comp).mark_line(color="#16a98e",strokeDash=[5,4],strokeWidth=1.6,opacity=.78).encode(x="Day:Q",y="Scenario median:Q")
        st.altair_chart((areas+original_median+scenario_median+lines).properties(height=410,background="#fffefa").configure_view(strokeOpacity=0).configure_axis(labelColor="#66777a",titleColor="#506267",gridColor="#e5e9e2",domainColor="#cfd8d1",tickColor="#cfd8d1"),width="stretch",alt="Comparison of deterministic and simulated cash paths for the original forecast and the scenario.")
        st.caption("Solid lines show deterministic forecasts; dashed lines show Monte Carlo medians; shaded areas show the daily 5th–95th percentile ranges across 2,000 seeded runs.",
            help="At each forecast day, the band runs from the 5th to the 95th percentile of simulated cash balances. It is a modeled range, not a confidence interval for ending cash.")
    except ValueError as exc: st.error(f"Please check this scenario: {exc}")
    st.stop()
if page=="AI Analyst":
    st.markdown('<div class="ai-hero"><div class="eyebrow">THE CASH PILOT ANALYST</div><h1>Financial analysis grounded in your forecast.</h1><p>Ask about liquidity risk, payment timing, or a proposed change. CashPilot calculates scenarios; Gemini explains the modeled results.</p></div>',unsafe_allow_html=True)
    public_release=os.getenv("CASHPILOT_PUBLIC_RELEASE","true").strip().casefold() in ("1","true","yes","on")
    paid_service=os.getenv("CASHPILOT_GEMINI_PAID_SERVICE","false").strip().casefold() in ("1","true","yes","on")
    configured=bool(api_key())
    if public_release:
        st.markdown('<div class="ai-offline"><div class="ai-orbit">✳</div><div><strong>Gemini is off in this public release.</strong><span>Your forecast and scenario tools remain available. For a local preview with the fictional demo, set <code>CASHPILOT_PUBLIC_RELEASE=false</code>. Details are in the draft Third-Party Services notice.</span></div></div>',unsafe_allow_html=True)
        st.stop()
    demo_tx,demo_people=demo_data()
    # Local unpaid access is limited to the original synthetic business. Keep
    # editable forecast inputs and hypothetical scenario assumptions out of
    # that allowance: they may contain real information even in demo mode.
    unmodified_demo=(st.session_state.active_dataset=="demo" and tx.equals(demo_tx) and
        st.session_state.customers.reset_index(drop=True).equals(demo_people) and cash==18000.0 and days==90 and
        not any(bool(value) for value in st.session_state.scenario.values()))
    local_demo_access=(not public_release and unmodified_demo and not paid_service)
    live_access=gemini_access_allowed(public_release=public_release,configured=configured,
        paid_service=paid_service,unchanged_demo=local_demo_access)
    if not configured:
        st.info("Gemini is not configured. CashPilot forecasting and scenarios work without it. Set GEMINI_API_KEY to enable local demo analysis.")
    elif not paid_service and not unmodified_demo:
        st.info("For privacy, Gemini is available in local preview only with the unchanged fictional demo. User-entered or uploaded forecast data is never sent under the unpaid-service setting.")
    elif local_demo_access:
        st.info("Local demo mode: ask any question about the unchanged fictional example. Your question and synthetic forecast context are sent to Gemini after consent. Do not include real, confidential, or personal business information.")
    elif paid_service:
        st.caption("Local paid-service mode is enabled by the operator. Review Google’s terms and obtain consent before sending forecast details.")
    consent=st.checkbox("I agree to send the limited forecast details shown below to Google Gemini for this conversation.",key="ai_consent")
    if paid_service and not public_release:
        st.caption("After consent, CashPilot sends the question, starting cash, forecast length, calculated metrics, customer labels and payment amounts/days, and any scenario assumptions needed for the calculation. Expense questions can include up to 20 expense descriptions and amounts. Google processes this information. Transaction descriptions are treated as untrusted data.")
    else:
        st.caption("Your message, recent conversation, and the limited forecast details shown above are sent to Google Gemini after consent. In local demo mode, the forecast is fictional; keep your question fictional too. Google’s unpaid service may use prompts and responses to improve its products, and human reviewers may process them.")
    if live_access and consent:
        st.success("Gemini is available for this session.")
    for msg in st.session_state.ai_messages:
        with st.chat_message(msg["role"]): st.markdown(msg["content"])
        if msg.get("calculated"):
            with st.expander("Calculated results"):
                st.json(msg["calculated"])
    suggestions=["Why am I at risk of running out of cash?","Can I afford to hire three employees next month?","What happens if two customers pay 20 days late?","How much extra cash would bring shortage risk below 5%?"]
    chosen=None
    for i in range(0,len(suggestions),2):
        cols=st.columns(2)
        for j,q in enumerate(suggestions[i:i+2]):
            if cols[j].button(q,key=f"ai_suggest_{i+j}",use_container_width=True): chosen=q
    question=st.chat_input("Ask a financial question about this forecast…") if live_access else None
    question=question or chosen
    if question:
        if not consent: st.warning("Please agree before any forecast details are sent to Gemini.")
        elif not live_access: st.error("Gemini is unavailable in this privacy mode. Forecasting and scenario calculations are still available.")
        else:
            st.session_state.ai_messages.append({"role":"user","content":question})
            model=os.getenv("GEMINI_MODEL",DEFAULT_MODEL)
            with st.spinner("Reviewing your forecast…"):
                try:
                    _,ai_minima=cached_paths(tx,cash,days,delays)
                    ai_metrics={**metrics,**simulation_metrics(ai_minima,.95)}
                    expense_question=any(word in question.casefold() for word in ("expense","cost","spend","outflow","rent","payroll"))
                    context=safe_business_context(tx,st.session_state.customers,cash,days,ai_metrics,delays,include_expenses=expense_question)
                    active_scenario=st.session_state.scenario
                    context["active_scenario"]={k:v for k,v in active_scenario.items() if v}
                    answer,calculated=ask_gemini(question,st.session_state.ai_messages[:-1],model=model,context=context,
                        transactions=tx,customers=st.session_state.customers,starting_cash=cash,days=days,max_delays=delays)
                    st.session_state.ai_messages.append({"role":"assistant","content":answer,"calculated":calculated})
                except Exception as exc:
                    log_ai_failure(exc,model)
                    st.session_state.ai_messages.append({"role":"assistant","content":f"I couldn't reach Gemini just now ({type(exc).__name__}). Your forecast is safe. Please try again in a moment."})
            st.rerun()
    if st.session_state.ai_messages and st.button("Clear conversation",key="clear_ai"):
        st.session_state.ai_messages=[]; st.rerun()
    st.stop()

tx=validate_transactions(st.session_state.transactions)
days=int(st.session_state.forecast_days); cash=float(st.session_state.starting_cash)
delays={str(r.customer_id):int(st.session_state.max_delays.get(str(r.customer_id),r.max_delay_days))
        for r in st.session_state.customers.itertuples(index=False)}
det=calculate_cash_balance(tx,cash,days)
bands,mins=cached_paths(tx,cash,days,delays); sm=simulation_metrics(mins,.95); metrics=summarize_forecast(det)
prob=sm["Probability of cash shortage"]
source_name={"demo":"Fictional demo","csv":"Uploaded forecast","manual":"Manual forecast"}.get(st.session_state.active_dataset,"Forecast")
st.markdown('<div class="eyebrow">LIQUIDITY / YOUR OUTLOOK</div><h1>Cash outlook</h1>',unsafe_allow_html=True)
st.markdown(f"<div class='hero-ribbon'><span>Starting cash</span><strong>{currency(cash)}</strong><span>Forecast horizon</span><strong>{days} days</strong><span>Workspace</span><strong>{source_name}</strong></div>",unsafe_allow_html=True)
if metrics["First shortage day"] is None:
    summary=f"Cash is projected to end at {currency(metrics['Ending cash'])}. The deterministic forecast reaches a low of {currency(metrics['Minimum cash'])}. Monte Carlo simulation estimates a {prob:.1%} cash shortage probability under the configured payment-delay assumptions."
else:
    summary=f"The deterministic forecast first falls below zero on day {metrics['First shortage day']} and reaches a low of {currency(metrics['Minimum cash'])}. Monte Carlo simulation estimates a {prob:.1%} cash shortage probability under the configured payment-delay assumptions."
st.markdown(f'<div class="summary-strip"><div class="eyebrow">Liquidity risk assessment</div><div>{summary}</div></div>',unsafe_allow_html=True)
a,b,c=st.columns(3,gap="medium")
a.metric("Projected ending cash",currency(metrics['Ending cash']),help="Cash balance on the final day of the selected forecast, using listed transaction amounts and expected dates. This deterministic figure does not include random payment delays.")
a.caption("DETERMINISTIC FORECAST")
b.metric("Minimum projected cash balance",currency(metrics['Minimum cash']),help="The lowest daily balance on the deterministic forecast path. It uses expected transaction dates and does not include Monte Carlo payment delays.")
b.caption("DETERMINISTIC FORECAST")
risk="risk-low" if prob<.05 else ("risk-mid" if prob<.20 else "risk-high")
label="Low modeled risk" if prob<.05 else ("Watch" if prob<.20 else "Elevated risk")
c.markdown(f'<div class="risk {risk}"><div class="risk-label">CASH SHORTAGE PROBABILITY</div><div class="risk-value">{prob:.1%}</div><div class="risk-note">{label} · 10,000 seeded paths</div></div>',unsafe_allow_html=True,
    help="Share of Monte Carlo runs in which the minimum daily cash balance falls below $0. It is estimated from 10,000 seeded paths under the configured customer payment-delay assumptions. Risk bands are Low below 5%, Watch from 5% to below 20%, and Elevated at 20% or more.")
first_shortage="No shortage projected" if metrics["First shortage day"] is None else f"Day {metrics['First shortage day']}"
st.markdown(f"<div class='hero-ribbon'><span>First deterministic shortage</span><strong>{first_shortage}</strong><span>Additional cash reserve</span><strong>{currency(sm['Reserve'])}</strong><span>Target</span><strong>95% modeled coverage</strong></div>",unsafe_allow_html=True,
    help="The additional reserve is max(0, −5th percentile of simulated minimum cash). Under the modeled assumptions, adding this amount brings the 5th percentile minimum balance to approximately $0; it is an estimate, not a guarantee.")
st.markdown('<div class="chart-heading"><h3>Projected cash balance</h3><p>Deterministic path, simulated median, and 5th–95th percentile range</p></div>',unsafe_allow_html=True,
    help="The percentile range summarizes simulated daily balances at each forecast day. It shows the central 90% of modeled outcomes; it is not a confidence interval for the final balance.")
q05,q50,q95=bands
cdf=pd.DataFrame({"Day":np.arange(days+1),"Deterministic":det.values,"Median simulation":q50,
                  "Lower 5th percentile":q05,"Upper 95th percentile":q95})
band=alt.Chart(cdf).mark_area(color="#b7d75e",opacity=.3).encode(
    x=alt.X("Day:Q",title="Day in forecast",axis=alt.Axis(tickMinStep=30)),
    y=alt.Y("Lower 5th percentile:Q",title="Cash balance",axis=alt.Axis(format="$,.0f")),
    y2="Upper 95th percentile:Q",
    tooltip=["Day:Q",alt.Tooltip("Lower 5th percentile:Q",format="$,.0f"),alt.Tooltip("Upper 95th percentile:Q",format="$,.0f")])
line=alt.Chart(cdf).mark_line(color="#10232a",strokeWidth=3.2).encode(
    x="Day:Q",y="Deterministic:Q",tooltip=["Day:Q",alt.Tooltip("Deterministic:Q",format="$,.0f")])
median=alt.Chart(cdf).mark_line(color="#16a98e",strokeWidth=1.8,strokeDash=[5,4]).encode(x="Day:Q",y="Median simulation:Q")
zero=alt.Chart(pd.DataFrame({"cash":[0]})).mark_rule(color="#d97165",strokeDash=[5,4]).encode(y="cash:Q")
with st.container(key="forecast_chart_shell"):
    st.altair_chart((band+median+line+zero).properties(height=420,background="#fffefa").configure_view(strokeOpacity=0).configure_axis(labelColor="#66777a",titleColor="#506267",gridColor="#e5e9e2",domainColor="#cfd8d1",tickColor="#cfd8d1"),width="stretch",alt="Projected daily cash balance: deterministic path, simulated median, and 5th to 95th percentile bands.")
st.markdown('<div class="chart-heading"><h3>Distribution of simulated minimum cash</h3><p>One observation per run: its lowest daily cash balance</p></div>',unsafe_allow_html=True,
    help="Each simulated path contributes its minimum daily cash balance. This distribution measures liquidity troughs, not ending cash.")
hist=alt.Chart(pd.DataFrame({"Minimum cash":mins})).mark_bar(color="#16a98e",cornerRadiusTopLeft=3,cornerRadiusTopRight=3).encode(
    x=alt.X("Minimum cash:Q",bin=alt.Bin(maxbins=32),title="Minimum daily cash balance",axis=alt.Axis(format="$,.0f")),
    y=alt.Y("count():Q",title="Simulations"),tooltip=[alt.Tooltip("count():Q",title="Runs")])
zero_hist=alt.Chart(pd.DataFrame({"x":[0]})).mark_rule(color="#d97165",strokeDash=[5,4]).encode(x="x:Q")
st.altair_chart((hist+zero_hist).properties(height=300,background="#fffefa").configure_view(strokeOpacity=0).configure_axis(labelColor="#66777a",titleColor="#506267",gridColor="#e5e9e2",domainColor="#cfd8d1",tickColor="#cfd8d1"),width="stretch",alt="Distribution of simulated minimum daily cash balances, one bar per range of minimum cash outcomes.")
with st.expander("Forecast methodology and statistical assumptions"):
    st.markdown("""
**Deterministic forecast**

The deterministic cash balance on day $t$ is $B_t=B_0+\\sum_{j:\\,\\tau_j\\leq t}a_j$, where $B_0$ is starting cash, $a_j$ is a transaction amount, and $\\tau_j$ is its scheduled day. Recurring transactions repeat at their specified interval. This path uses expected transaction dates and does not include random payment delays.

**Monte Carlo simulation**

CashPilot runs 10,000 simulations with random seed 42. For each customer $c$ and simulation, it independently draws one whole-day delay uniformly from $0$ through the configured maximum $d_c$: $D_c \\sim \\mathrm{DiscreteUniform}(0, d_c)$. All invoices for the same customer share that run's delay. If a delayed payment moves beyond the forecast horizon, it is excluded from that run's horizon. Other transaction dates remain fixed.

**Cash shortage probability**

For each run $i$, let $M_i=\\min_{t=0,\\ldots,T}B_{i,t}$ be its minimum daily cash balance. The estimated probability is the share of runs with a negative minimum: $\\hat{p}=\\frac{1}{N}\\sum_{i=1}^{N}\\mathbf{1}(M_i<0)$, where $N=10{,}000$.

**Additional cash reserve**

The 95% modeled coverage target is calculated as $R_{95}=\\max(0,-Q_{0.05}(M))$, where $Q_{0.05}(M)$ is the 5th percentile of simulated minimum cash balances. Adding this amount moves that percentile to approximately zero under the modeled assumptions. The estimate is conditional on the input cash flows and payment-delay model; it does not guarantee future liquidity.

**Percentile range**

At each forecast day $t$, the shaded band is $[Q_{0.05}(B_t),Q_{0.95}(B_t)]$, the 5th and 95th percentiles of simulated balances on that day. It is a pointwise modeled range, not a confidence interval for ending cash. The minimum-cash histogram instead records one minimum balance per simulation.
""")
st.caption("Planning estimate based on the cash flows and assumptions you provide.")


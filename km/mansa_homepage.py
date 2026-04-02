"""
MANSA — Gold Intelligence Platform
====================================
A professional multi-page gold-trading dashboard built with Streamlit.

Features
--------
- Real-time gold prices across 16 Arab and international markets
- Five AI/ML prediction models (Linear Regression, Random Forest,
  Gradient Boosting, XGBoost, LSTM, Prophet)
- Full multi-language support: Arabic · English · Français · Türkçe · Urdu
- Three visual themes: Islamic & Arab Civilization, Ancient Gold Coin,
  Trading Floor
- 27 interactive pages: Dashboard, Markets, Charts, Simulator, AI Predictions,
  Data Explorer, AI Advisor, Portfolio, Calculator, Economic Calendar,
  Sentiment Index, Market Sessions, Price Alerts, Correlation Heatmap,
  MANSA Score, Zakat Calculator, Asset Comparison, Trade Journal,
  Gold Map, Stress Test, Supply & Demand, Currency Converter,
  Trading Signals, News Sentiment, Game, About, Settings
- Live ticker strip, auto-refresh, mobile-responsive layout
- RTL/LTR layout switching per language

Usage
-----
    streamlit run mansa_dashboard.py

Configuration
-------------
Set ANTHROPIC_API_KEY in .streamlit/secrets.toml or as an environment
variable to enable the AI Gold Advisor chatbot.

Author
------
Own Al Ansari — © 2025 MANSA Gold Intelligence Platform
"""

# ── Standard library ──────────────────────────────────────────────────────────
import logging
import os
import datetime
import warnings
from typing import Optional

# ── Third-party ───────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1
import yfinance as yf

# ── Suppress noisy third-party warnings ───────────────────────────────────────
warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
_log = logging.getLogger("mansa")

# ── Application metadata ──────────────────────────────────────────────────────
__version__  = "4.0.0"
__author__   = "Own Al Ansari"
__license__  = "Proprietary"

# Mobile-friendly viewport
st.set_page_config(
    page_title="مانسا · ذكاء الذهب",
    page_icon="☽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Anthropic API key ──────────────────────────────────────────────────────────
# Priority: st.secrets["ANTHROPIC_API_KEY"] → env var → session state (user input)
def get_api_key() -> str:
    """Resolve Anthropic API key from secrets → env var → session state."""
    # 1. Streamlit secrets (add to .streamlit/secrets.toml)
    try:
        return st.secrets["ANTHROPIC_API_KEY"]
    except Exception:
        _log.debug("Suppressed %s", exc_info=True)
    # 2. Environment variable
    k = os.environ.get("ANTHROPIC_API_KEY", "")
    if k:
        return k
    # 3. Session state (entered by user in sidebar)
    return st.session_state.get("_api_key", "")

# ═══════════════════════════════════════════════════════════════════════════════
# LANGUAGE STRINGS
# ═══════════════════════════════════════════════════════════════════════════════
LANGS = {
    "العربية 🇸🇦": {
        "dir": "rtl",
        "app_name": "مانسا",
        "tagline": "ذكاء أسعار الذهب",
        "nav_dashboard": "🏠  لوحة التحكم",
        "nav_markets":   "🌍  الأسواق",
        "nav_charts":    "📈  الرسوم البيانية",
        "nav_simulator": "🔭  المحاكي",
        "nav_predictions":"🤖  توقعات الذكاء الاصطناعي",
        "nav_data":      "📂  مستكشف البيانات",
        "nav_advisor":   "💬  مستشار الذهب الذكي",
        "nav_settings":  "⚙️  الإعدادات",

        "nav_signals":  "📡  إشارات التداول",
        "nav_newssent": "🧠  تحليل الأخبار",
        "nav_supply":  "⛏️  العرض والطلب",
        "nav_currency":"💱  محول العملات",
        "nav_alerts":     "🔔  تنبيهات الأسعار",
        "nav_heatmap":    "📊  خريطة الترابط",
        "nav_mansa_score":"🏆  مؤشر مانسا",
        "nav_zakat":      "☪️  حاسبة الزكاة",
        "nav_compare":    "📈  مقارنة الأصول",
        "nav_journal":    "📓  سجل الصفقات",
        "nav_goldmap":    "🌍  خريطة الذهب",
        "nav_drawdown":   "📉  اختبار الضغط",
        "nav_portfolio":  "💼  المحفظة",
        "nav_calculator": "🧮  الحاسبة",
        "nav_calendar":   "📅  التقويم الاقتصادي",
        "nav_sentiment":  "🌡️  مؤشر المشاعر",
        "nav_sessions":   "🕐  جلسات السوق",
        "nav_game":   "🎮  لعبة مانسا",
        "nav_about":  "🏛️  عن مانسا",        "live": "مباشر",
        "not_financial": "ليس نصيحة مالية",
        "quick_settings": "إعدادات سريعة",
        "weight_unit": "وحدة الوزن",
        "purity": "عيار الذهب",
        "theme": "المظهر",
        "auto_refresh": "تحديث تلقائي (60 ث)",
        "primary_market": "السوق الرئيسي",
        "gold_intelligence": "منصة ذكاء الذهب",
        "real_time": "أسعار مباشرة · الأسواق العربية والعالمية",
        "spot_price": "السعر الفوري العالمي",
        "key_stats": "إحصائيات الذهب الرئيسية",
        "wk52_high": "أعلى سعر 52 أسبوع",
        "wk52_low": "أدنى سعر 52 أسبوع",
        "wk52_avg": "متوسط 52 أسبوع",
        "ytd_return": "العائد منذ بداية العام",
        "gold_silver": "نسبة ذهب/فضة",
        "gold_oil": "نسبة ذهب/نفط",
        "market_overview": "نظرة عامة على السوق",
        "stocks_indices": "الأسهم والمؤشرات",
        "all_purities": "جميع العيارات",
        "prediction_date": "تاريخ التوقع",
        "tomorrow": "غد",
        "best_model": "أفضل نموذج",
        "algo_predictions": "توقعات الخوارزميات",
        "consensus": "التوافق",
        "model_high": "أعلى توقع",
        "model_low": "أدنى توقع",
        "spread": "الفارق",
        "vs_spot": "مقابل السعر الحالي",
        "pred_multi_unit": "التوقع بعدة وحدات وعملات",
        "no_models": "لم يتم العثور على نماذج. الرجاء تشغيل train_models.py أولاً",
        "r2_scores": "دقة النماذج · معامل R²",
        "prophet_forecast": "توقع Prophet للأيام الـ 30 القادمة",
        "select_model": "اختر النموذج",
        "disclaimer": "تنبيه: هذه المعلومات للأغراض التعليمية فقط وليست نصيحة مالية.",
        "arab_markets": "الأسواق العربية",
        "intl_markets": "الأسواق الدولية",
        "purity_matrix": "مصفوفة العيارات والأسواق",
        "data_explorer": "مستكشف البيانات",
        "training_data": "بيانات التدريب المستخدمة لبناء النماذج",
        "total_rows": "إجمالي الصفوف",
        "features": "المؤشرات",
        "from_date": "من",
        "to_date": "إلى",
        "filter_year": "تصفية بالسنة",
        "columns_display": "الأعمدة المعروضة",
        "rows_show": "عدد الصفوف",
        "feat_desc": "وصف المؤشرات",
        "gold_history": "تاريخ أسعار الذهب",
        "trading_advisor": "مستشار التداول",
        "live_signals": "إشارات مباشرة",
        "price_levels": "مستويات الأسعار",
        "trade_setup": "إعداد الصفقة",
        "personalised_advice": "نصائح مخصصة",
        "golden_rules": "القواعد الذهبية العشر للتداول",
        "macro_env": "البيئة الاقتصادية الكلية للذهب",
        "overall_signal": "الإشارة الإجمالية للسوق",
        "bullish": "صاعد",
        "bearish": "هابط",
        "neutral": "محايد",
        "support": "دعم",
        "resistance": "مقاومة",
        "entry": "نقطة الدخول",
        "stop_loss": "وقف الخسارة",
        "take_profit": "جني الأرباح",
        "settings": "الإعدادات",
        "design_theme": "سمة التصميم",
        "display_prefs": "تفضيلات العرض",
        "show_purity_table": "عرض جدول العيارات في لوحة التحكم",
        "default_period": "الفترة الزمنية الافتراضية للرسم",
        "active_markets": "الأسواق النشطة",
        "active_stocks": "الأسهم والمؤشرات النشطة",
        "conversion_ref": "مرجع تحويل الوحدات والعيارات",
        "not_found_data": "لم يتم العثور على بيانات التدريب.",
        "profile": "ملف التاجر",
        "profile_opts": ["مبتدئ 🌱", "متوسط 📊", "متقدم ⚡", "مستثمر طويل الأجل 🏛️"],
        "chatbot_title": "💬  مستشار الذهب الذكي",
        "chatbot_sub": "اسألني أي شيء عن تداول الذهب · مدعوم بالذكاء الاصطناعي",
        "chatbot_placeholder": "اكتب سؤالك هنا... مثل: هل يجب أن أشتري الذهب الآن؟",
        "chatbot_send": "إرسال",
        "chatbot_clear": "مسح المحادثة",
        "chatbot_thinking": "جاري التفكير...",
        "chatbot_welcome": "مرحباً! أنا مستشار الذهب الذكي. يمكنني مساعدتك في: متى تشتري/تبيع الذهب، تحليل الأسعار، استراتيجيات التداول، وكل ما يتعلق بسوق الذهب. اسألني!",
        "chatbot_error": "عذراً، حدث خطأ. يرجى المحاولة مرة أخرى.",
        "models_demo_note": "⚠️ نماذج AI غير موجودة. يتم عرض توقعات تجريبية بناءً على بيانات التدريب.",
        "no_csv": "لم يتم العثور على ملف البيانات.",
        "indicators": "مؤشرات",
        "period": "الفترة",
        "chart_type": "نوع الرسم",
        "live_prices": "أسعار مباشرة",
        "yf_delay": "Yahoo Finance · ~15 دقيقة تأخير",
        "live_snapshot": "📊 جدول الأسعار المباشرة",
        "col_asset": "الأصل",
        "col_price": "السعر",
        "col_change": "التغيير",
        "col_status": "حالة",
        "data_up_to": "آخر بيانات:",
        "added": "أُضيف",
        "new_rows_to": "سطر جديد · البيانات محدّثة حتى",
        "update_error": "خطأ أثناء التحديث:",
        "latest": "آخر",
        "rows_added": "سطور مضافة",
        "rows_filtered": "صف مرشح",
        "total_lc": "إجمالي",
        "sparklines": "مخططات صغيرة · آخر سنة",
        "quick_questions": "أسئلة سريعة",
        "brand_logos": "الشعارات · واحدة لكل تصميم",
        "developer": "المطوّر والمنشئ",
        "why_mansa": "لماذا مانسا؟ · قصة مانسا موسى",
        "mansa_title": "مانسا موسى — أغنى رجل في التاريخ",
        "hist_highlights": "لمحات تاريخية",
        "mansa_caption": "مانسا موسى · إمبراطور مالي",
        "mansa_dates": "1280 – 1337 م",
        "mosque_caption": "مسجد جنغريبر · تمبكتو · مالي",
        "mosque_built": "بناه مانسا موسى عام 1327م",
        "empire_lbl": "الإمبراطورية",
        "trade_routes": "طرق التجارة",
        "empire_peak": "إمبراطورية مالي في أوجها",
        "empire_century": "القرن الرابع عشر الميلادي · 2 مليون كم²",
        "about_platform": "عن المنصة · من تطوير عون الانصاري",
        "copyright": "© 2025 عون الانصاري",
        "platform_name": "منصة مانسا لذكاء الذهب",
        "position_details": "الصفقات التفصيلية",
        "results": "النتائج",
        "risk_amount": "المخاطرة بالدولار",
        "position_size_lbl": "حجم الصفقة",
        "position_cost": "تكلفة الصفقة",
        "risk_reward": "نسبة المكافأة/المخاطرة",
        "calc_pnl_sub": "احسب الربح أو الخسارة المتوقعة",
        "cost_lbl": "التكلفة",
        "value_lbl": "القيمة",
        "calc_margin_sub": "احسب الهامش المطلوب للتداول بالرافعة المالية",
        "notional": "القيمة الاسمية",
        "req_margin": "الهامش المطلوب",
        "per_dollar": "قيمة النقطة",
        "leverage_lbl": "الرافعة",
        "calc_be_sub": "احسب سعر التعادل مع تكاليف التداول",
        "breakeven": "سعر التعادل",
        "above_entry": "فوق سعر الدخول",
        "spread_lbl": "الفارق",
        "commission_lbl": "العمولة",
        "swap_lbl": "تكلفة الترحيل",
        "today_lbl": "اليوم ⚡",
        "forecast_lbl": "التوقع:",
        "actual_lbl": "الفعلي:",
        "fear_lbl": "خوف",
        "greed_lbl": "جشع",
        "what_means_gold": "ماذا يعني هذا للذهب؟",
        "index_components": "مكونات المؤشر",
        "market_status_now": "حالة الأسواق الآن",
        "arab_mkts_primary": "⭐ الأسواق العربية · الأردن السوق الرئيسي",
        "intl_mkts_lbl": "🌐 الأسواق الدولية",
        "timeline_24h": "الجدول الزمني 24 ساعة (UTC)",
        "gold_corr_assets": "🥇 ارتباط الذهب مع كل أصل",
        "five_pillars": "الركائز الخمس",
        "enter_holdings": "إدخال ممتلكاتك الذهبية",
        "gold24k": "ذهب عيار 24 (جرام)",
        "gold22k": "ذهب عيار 22 (جرام)",
        "gold21k": "ذهب عيار 21 (جرام)",
        "gold18k": "ذهب عيار 18 (جرام)",
        "gold14k": "ذهب عيار 14 (جرام)",
        "zakat_result": "نتيجة حساب الزكاة",
        "total_gold_lbl": "مجموع الذهب",
        "nisab_lbl": "النصاب",
        "total_value_lbl": "القيمة الإجمالية",
        "zakat_due": "الزكاة الواجبة (2.5%)",
        "returns_lb": "🏆 ترتيب العوائد",
        "trade_log": "سجل الصفقات",
        "nisab_based": "بناءً على سعر الفضة المباشر: الذهب 24K ",
        "current_price_lbl": "السعر الحالي",
        "interactive_sim": "محاكاة تفاعلية",
        "cb_reserves": "🏦 احتياطيات الذهب لدى البنوك المركزية (أطنان) · بيانات 2025",
        "mine_prod": "⛏️ إنتاج مناجم الذهب (أطنان/سنة 2024)",
        "global_demand": "📊 الطلب العالمي على الذهب (أطنان 2024)",
        "major_etfs": "📊 صناديق ETF الذهبية الكبرى",
        "gram_arab": "سعر الجرام الآن بعملات المنطقة العربية",
        "auto_refresh_60": "أسعار محدثة تلقائياً كل دقيقة",
        "overall_signal_ts": "إشارة مانسا الإجمالية · ",
        "confidence_lbl": "ثقة",
        "buy_lbl": "شراء",
        "sell_lbl": "بيع",
        "all_signals": "📋 تفاصيل جميع الإشارات",
        "action_buy": "الإجراء المقترح: شراء",
        "entry_lbl": "دخول",
        "action_sell": "الإجراء المقترح: بيع أو انتظار",
        "exit_sell": "خروج/بيع عند",
        "action_wait": "الإجراء المقترح: انتظار إشارة أوضح",
        "bullish_lbl": "صاعد",
        "neutral_lbl": "محايد",
        "bearish_lbl": "هابط",
        "very_bearish": "هابط جداً",
        "average_lbl": "المتوسط",
        "very_bullish": "صاعد جداً",
        "article_analysis": "📰 تحليل كل خبر",
        "session_score": "النقاط في هذه الجلسة",
        "high_score_lbl": "أعلى نقاط",
        "start_game": "ابدأ اللعبة",
        "amazing_10": "رائع! عشر قطع ذهب!",
        "game_over": "انتهت اللعبة · Game Over",
        "gold_collected": "قطع الذهب التي جمعتها",
        "play_again": "إعادة اللعب",
        "restart_lbl": "إعادة",
        "calc_pos_sub": "احسب حجم الصفقة المناسب بناءً على المخاطرة",
        "tomorrow_lbl": "غداً",
        "days_lbl": " يوم",
        "neutral_sig": "محايد",
        "stop_loss_lbl": "وقف الخسارة",
        "news_sources": "يتجدد تلقائياً كل 15 دقيقة · المصادر: Reuters · Kitco · FXStreet · MarketWatch",
        "game_instructions": "⬆ اضغط SPACE أو انقر للقفز · اجمع قطع الذهب · تحدَّ نفسك وحقق أعلى نقاط!",
        "update_hs": "🏆 تحديث أعلى نقاط",
        "feat_info": "معلومات المؤشرات وعلاقتها بالذهب",
        "history_lbl": "📖 التاريخ",
        "relation_gold": "🔗 العلاقة بالذهب",
        "closes_in": "يغلق خلال",
        "opens_in": "يفتح خلال",
        "neutral_lc": "محايد",
        "add_new_alert": "إضافة تنبيه جديد",
        "target_price": "السعر المستهدف (USD/oz)",
        "direction_lbl": "الاتجاه",
        "alert_label": "وصف التنبيه",
        "why_level": "لماذا هذا السعر مهم؟",
        "save_alert": "حفظ التنبيه",
        "alert_saved": "🔔 تم حفظ التنبيه!",
        "alert_triggered_lbl": "تنبيه مُفعَّل!",
        "current_lbl": "السعر الحالي",
        "no_alerts_msg": "لا توجد تنبيهات نشطة — أضف تنبيهاً بسعر مستهدف أعلاه",
        "clear_triggered": "مسح المُفعَّلة",
        "alert_at": "إنذار عند",
        "distance_lbl": "المسافة",
        "nav_demo": "🎯  التداول التجريبي",
        "nav_savings": "🪙  خطة ادخار الذهب",
        "nav_report": "📋  التقرير الأسبوعي",
        "nav_widget": "🔌  أداة التضمين",
        "nav_cb": "🏦  احتياطيات البنوك المركزية",
        "demo_title": "التداول التجريبي",
        "demo_sub": "تداول بأموال وهمية · بدون مخاطر حقيقية",
        "demo_balance": "الرصيد التجريبي",
        "demo_buy": "شراء ذهب",
        "demo_sell": "بيع ذهب",
        "demo_reset": "إعادة تعيين الحساب",
        "demo_pnl": "الربح / الخسارة",
        "demo_holdings": "المحفظة التجريبية",
        "demo_trades": "سجل الصفقات التجريبية",
        "demo_note": "💡 هذا حساب تجريبي — لا تُستخدم أموال حقيقية",
        "demo_qty": "الكمية (جرام)",
        "demo_cleared": "تم إعادة تعيين الحساب التجريبي",
        "savings_title": "خطة ادخار الذهب",
        "savings_sub": "ادخر بالذهب شهرياً · حماية من التضخم",
        "savings_monthly": "المبلغ الشهري",
        "savings_since": "تاريخ البدء",
        "savings_curr": "العملة",
        "savings_add": "إضافة خطة",
        "savings_total": "إجمالي المدخرات",
        "savings_gold": "الذهب المتراكم",
        "savings_value": "القيمة الحالية",
        "savings_gain": "الربح مقابل الادخار النقدي",
        "savings_vs": "مقارنة: الذهب مقابل الادخار النقدي",
        "savings_note": "💡 الادخار بالذهب يحميك من تآكل قيمة العملة",
        "savings_plan": "خطتي الادخارية",
        "savings_delete": "حذف الخطة",
        "report_title": "التقرير الأسبوعي",
        "report_sub": "ملخص أسواق الذهب · يُولَّد تلقائياً",
        "report_gen": "توليد التقرير",
        "report_dl": "تحميل PDF",
        "report_week": "تقرير أسبوع",
        "report_perf": "الأداء الأسبوعي",
        "report_outlook": "التوقعات للأسبوع القادم",
        "report_events": "الأحداث الاقتصادية القادمة",
        "report_signals": "ملخص الإشارات",
        "widget_title": "أداة التضمين",
        "widget_sub": "أضف سعر الذهب إلى موقعك بسطر واحد",
        "widget_copy": "نسخ الكود",
        "widget_preview": "معاينة الأداة",
        "widget_style": "النمط",
        "widget_curr2": "العملة",
        "widget_copied": "✅ تم النسخ!",
        "widget_instruct": "انسخ هذا الكود والصقه في موقعك",
        "cb_title": "احتياطيات البنوك المركزية",
        "cb_sub": "احتياطيات الذهب لدول العالم · بيانات WGC 2025",
        "cb_arab": "الدول العربية",
        "cb_world": "أكبر دول العالم",
        "cb_rank": "الترتيب",
        "cb_country": "الدولة",
        "cb_tonnes": "الكمية (طن)",
        "cb_pct": "% من الاحتياطيات",
        "cb_trend": "الاتجاه",
        "cb_insight": "تحليل",
    },
    "English 🇬🇧": {
        "dir": "ltr",
        "app_name": "MANSA",
        "tagline": "Gold Intelligence",
        "nav_dashboard": "🏠  Dashboard",
        "nav_markets":   "🌍  Markets",
        "nav_charts":    "📈  Charts & Analysis",
        "nav_simulator": "🔭  Simulator",
        "nav_predictions":"🤖  AI Predictions",
        "nav_data":      "📂  Data Explorer",
        "nav_advisor":   "💬  AI Gold Advisor",
        "nav_settings":  "⚙️  Settings",

        "nav_signals":  "📡  Trading Signals",
        "nav_newssent": "🧠  News Sentiment",
        "nav_supply":  "⛏️  Supply & Demand",
        "nav_currency":"💱  Currency Converter",
        "nav_alerts":     "🔔  Price Alerts",
        "nav_heatmap":    "📊  Correlation Heatmap",
        "nav_mansa_score":"🏆  MANSA Score",
        "nav_zakat":      "☪️  Zakat Calculator",
        "nav_compare":    "📈  Asset Comparison",
        "nav_journal":    "📓  Trade Journal",
        "nav_goldmap":    "🌍  Gold Map",
        "nav_drawdown":   "📉  Stress Test",
        "nav_portfolio":  "💼  Portfolio",
        "nav_calculator": "🧮  Calculator",
        "nav_calendar":   "📅  Economic Calendar",
        "nav_sentiment":  "🌡️  Sentiment",
        "nav_sessions":   "🕐  Market Sessions",
        "nav_game":   "🎮  Mansa Game",
        "nav_about":  "🏛️  About Mansa",        "live": "Live",
        "not_financial": "Not financial advice",
        "quick_settings": "Quick Settings",
        "weight_unit": "Weight Unit",
        "purity": "Gold Purity",
        "theme": "Design Theme",
        "auto_refresh": "Auto-refresh (60s)",
        "primary_market": "Primary Market",
        "gold_intelligence": "Gold Intelligence Platform",
        "real_time": "Real-time · Arab & global markets",
        "spot_price": "Global Spot Price",
        "key_stats": "Gold Key Statistics",
        "wk52_high": "52W High",
        "wk52_low": "52W Low",
        "wk52_avg": "52W Average",
        "ytd_return": "YTD Return",
        "gold_silver": "Gold/Silver Ratio",
        "gold_oil": "Gold/Oil Ratio",
        "market_overview": "Market Overview",
        "stocks_indices": "Stocks & Indices",
        "all_purities": "All Purities",
        "prediction_date": "Prediction Date",
        "tomorrow": "Tomorrow",
        "best_model": "Best Model",
        "algo_predictions": "Algorithm Predictions",
        "consensus": "Consensus",
        "model_high": "Model High",
        "model_low": "Model Low",
        "spread": "Spread",
        "vs_spot": "vs Spot",
        "pred_multi_unit": "Prediction in Multiple Units & Currencies",
        "no_models": "No models found. Run train_models.py first.",
        "r2_scores": "Model Accuracy · R² Scores",
        "prophet_forecast": "Prophet 30-Day Forecast",
        "select_model": "Select Model",
        "disclaimer": "Disclaimer: For educational purposes only. Not financial advice.",
        "arab_markets": "Arab Markets",
        "intl_markets": "International Markets",
        "purity_matrix": "Full Purity × Market Matrix",
        "data_explorer": "Data Explorer",
        "training_data": "Training dataset used to build prediction models",
        "total_rows": "Total Rows",
        "features": "Features",
        "from_date": "From",
        "to_date": "To",
        "filter_year": "Filter by year",
        "columns_display": "Columns to display",
        "rows_show": "Rows to show",
        "feat_desc": "Feature Descriptions",
        "gold_history": "Gold Price History",
        "trading_advisor": "Trading Advisor",
        "live_signals": "Live Technical Signals",
        "price_levels": "Key Price Levels",
        "trade_setup": "Trade Setup",
        "personalised_advice": "Personalised Advice",
        "golden_rules": "The 10 Golden Rules of Gold Trading",
        "macro_env": "Current Macro Environment",
        "overall_signal": "Overall Market Signal",
        "bullish": "Bullish",
        "bearish": "Bearish",
        "neutral": "Neutral",
        "support": "Support",
        "resistance": "Resistance",
        "entry": "Entry",
        "stop_loss": "Stop Loss",
        "take_profit": "Take Profit",
        "settings": "Settings",
        "design_theme": "Design Theme",
        "display_prefs": "Display Preferences",
        "show_purity_table": "Show purity table on Dashboard",
        "default_period": "Default Chart Period",
        "active_markets": "Active Markets",
        "active_stocks": "Active Stocks & Indices",
        "conversion_ref": "Unit × Purity Conversion Reference",
        "not_found_data": "Training data not found.",
        "profile": "Trader Profile",
        "profile_opts": ["Beginner 🌱", "Intermediate 📊", "Advanced ⚡", "Long-Term Investor 🏛️"],
        "chatbot_title": "💬  AI Gold Advisor Chat",
        "chatbot_sub": "Ask me anything about gold trading · Powered by AI",
        "chatbot_placeholder": "Type your question... e.g. Should I buy gold now?",
        "chatbot_send": "Send",
        "chatbot_clear": "Clear Chat",
        "chatbot_thinking": "Thinking...",
        "chatbot_welcome": "Hello! I'm your AI Gold Advisor. I can help with: when to buy/sell gold, price analysis, trading strategies, market signals, and anything gold-related. Ask me anything!",
        "chatbot_error": "Sorry, an error occurred. Please try again.",
        "models_demo_note": "⚠️ AI models not found. Showing demo predictions based on training data statistics.",
        "no_csv": "Data file not found.",
        "indicators": "Indicators",
        "period": "Period",
        "chart_type": "Chart Type",
        "live_prices": "Live prices",
        "yf_delay": "Yahoo Finance · ~15 min delay",
        "live_snapshot": "📊 Live Market Snapshot",
        "col_asset": "ASSET",
        "col_price": "PRICE",
        "col_change": "CHANGE",
        "col_status": "STATUS",
        "data_up_to": "Data up to:",
        "added": "Added",
        "new_rows_to": "new rows · Data now up to",
        "update_error": "Update error:",
        "latest": "Latest",
        "rows_added": "rows added",
        "rows_filtered": "rows filtered",
        "total_lc": "total",
        "sparklines": "Sparklines · Last 12 months",
        "quick_questions": "Quick Questions",
        "brand_logos": "Brand Logos · One per Design Theme",
        "developer": "Developer & Creator",
        "why_mansa": "Why Mansa? · The Story of Mansa Musa",
        "mansa_title": "Mansa Musa — The Richest Man in History",
        "hist_highlights": "Historical Highlights",
        "mansa_caption": "Mansa Musa · Emperor of Mali",
        "mansa_dates": "1280 – 1337 CE",
        "mosque_caption": "Djinguereber Mosque · Timbuktu",
        "mosque_built": "Built by Mansa Musa · 1327 CE",
        "empire_lbl": "Empire",
        "trade_routes": "Trade Routes",
        "empire_peak": "Mali Empire at its Peak",
        "empire_century": "14th Century CE · 2 Million km²",
        "about_platform": "About the Platform · By Own Al Ansari",
        "copyright": "© 2025 Own Al Ansari",
        "platform_name": "MANSA Gold Intelligence Platform",
        "position_details": "Position Details",
        "results": "Results",
        "risk_amount": "Risk Amount",
        "position_size_lbl": "Position Size",
        "position_cost": "Position Cost",
        "risk_reward": "Risk/Reward",
        "calc_pnl_sub": "Calculate expected profit or loss",
        "cost_lbl": "Cost",
        "value_lbl": "Value",
        "calc_margin_sub": "Calculate required margin for leveraged trading",
        "notional": "Notional Value",
        "req_margin": "Required Margin",
        "per_dollar": "Value per $1 move",
        "leverage_lbl": "Leverage",
        "calc_be_sub": "Calculate break-even price including trading costs",
        "breakeven": "Break-even Price",
        "above_entry": "above entry",
        "spread_lbl": "Spread",
        "commission_lbl": "Commission",
        "swap_lbl": "Swap cost",
        "today_lbl": "TODAY ⚡",
        "forecast_lbl": "Forecast:",
        "actual_lbl": "Actual:",
        "fear_lbl": "FEAR",
        "greed_lbl": "GREED",
        "what_means_gold": "What does this mean for gold?",
        "index_components": "Index Components",
        "market_status_now": "Market Status Right Now",
        "arab_mkts_primary": "⭐ Arab Markets · Jordan is Primary",
        "intl_mkts_lbl": "🌐 International Markets",
        "timeline_24h": "24-Hour Timeline (UTC)",
        "gold_corr_assets": "🥇 Gold Correlation with Each Asset",
        "five_pillars": "Five Pillars Breakdown",
        "enter_holdings": "Enter Your Gold Holdings",
        "gold24k": "24K Gold (grams)",
        "gold22k": "22K Gold (grams)",
        "gold21k": "21K Gold (grams)",
        "gold18k": "18K Gold (grams)",
        "gold14k": "14K Gold (grams)",
        "zakat_result": "Zakat Calculation Result",
        "total_gold_lbl": "Total Gold",
        "nisab_lbl": "Nisab",
        "total_value_lbl": "Total Value",
        "zakat_due": "Zakat Due (2.5%)",
        "returns_lb": "🏆 Returns Leaderboard",
        "trade_log": "Trade Log",
        "nisab_based": "Based on live spot price: Gold 24K ",
        "current_price_lbl": "Current price",
        "interactive_sim": "Interactive Simulation",
        "cb_reserves": "🏦 Central Bank Gold Reserves (tonnes) · 2025 Data",
        "mine_prod": "⛏️ Gold Mine Production (tonnes/year 2024)",
        "global_demand": "📊 Global Gold Demand Breakdown (tonnes 2024)",
        "major_etfs": "📊 Major Gold ETFs",
        "gram_arab": "Gold Gram Price in Arab Currencies Right Now",
        "auto_refresh_60": "Rates auto-refresh every 60s",
        "overall_signal_ts": "MANSA OVERALL SIGNAL · ",
        "confidence_lbl": "Confidence",
        "buy_lbl": "BUY",
        "sell_lbl": "SELL",
        "all_signals": "📋 All Signal Details",
        "action_buy": "Suggested Action: BUY",
        "entry_lbl": "Entry",
        "action_sell": "Suggested Action: SELL or WAIT",
        "exit_sell": "Exit/Sell at",
        "action_wait": "Suggested Action: WAIT for clearer signal",
        "bullish_lbl": "Bullish",
        "neutral_lbl": "Neutral",
        "bearish_lbl": "Bearish",
        "very_bearish": "Very Bearish",
        "average_lbl": "Average",
        "very_bullish": "Very Bullish",
        "article_analysis": "📰 Individual Article Analysis",
        "session_score": "Session Score",
        "high_score_lbl": "High Score",
        "start_game": "Start Game",
        "amazing_10": "Amazing! 10 gold coins!",
        "game_over": "Game Over ☽",
        "gold_collected": "Gold collected",
        "play_again": "Play Again",
        "restart_lbl": "Restart",
        "calc_pos_sub": "Calculate the right position size based on your risk tolerance",
        "tomorrow_lbl": "Tomorrow",
        "days_lbl": "in ",
        "neutral_sig": "NEUTRAL",
        "stop_loss_lbl": "Stop Loss",
        "news_sources": "Auto-refreshed every 15 min · Sources: Reuters · Kitco · FXStreet · MarketWatch",
        "game_instructions": "⬆ SPACE or click to jump · Collect gold coins · Beat your high score!",
        "update_hs": "🏆 Update High Score",
        "feat_info": "Feature Information · History · Relationships · Signal",
        "history_lbl": "📖 History",
        "relation_gold": "🔗 Relation to Gold",
        "closes_in": "Closes in",
        "opens_in": "Opens in",
        "neutral_lc": "NEUTRAL",
        "add_new_alert": "Add New Alert",
        "target_price": "Target Price (USD/oz)",
        "direction_lbl": "Direction",
        "alert_label": "Alert Label",
        "why_level": "Why is this level important?",
        "save_alert": "Save Alert",
        "alert_saved": "🔔 Alert saved!",
        "alert_triggered_lbl": "ALERT TRIGGERED!",
        "current_lbl": "Current",
        "no_alerts_msg": "No active alerts — add a target price alert above",
        "clear_triggered": "Clear triggered",
        "alert_at": "Alert at",
        "distance_lbl": "Distance",
        "nav_demo": "🎯  Demo Trading",
        "nav_savings": "🪙  Gold Savings Plan",
        "nav_report": "📋  Weekly Report",
        "nav_widget": "🔌  Embed Widget",
        "nav_cb": "🏦  Central Bank Reserves",
        "demo_title": "Demo Trading",
        "demo_sub": "Trade with virtual money · Zero real risk",
        "demo_balance": "Demo Balance",
        "demo_buy": "Buy Gold",
        "demo_sell": "Sell Gold",
        "demo_reset": "Reset Account",
        "demo_pnl": "Profit / Loss",
        "demo_holdings": "Demo Portfolio",
        "demo_trades": "Demo Trade Log",
        "demo_note": "💡 This is a demo account — no real money is used",
        "demo_qty": "Quantity (grams)",
        "demo_cleared": "Demo account reset",
        "savings_title": "Gold Savings Plan",
        "savings_sub": "Save in gold monthly · Inflation protection",
        "savings_monthly": "Monthly Amount",
        "savings_since": "Start Date",
        "savings_curr": "Currency",
        "savings_add": "Add Plan",
        "savings_total": "Total Saved",
        "savings_gold": "Gold Accumulated",
        "savings_value": "Current Value",
        "savings_gain": "Gain vs Cash Savings",
        "savings_vs": "Comparison: Gold vs Cash Savings",
        "savings_note": "💡 Saving in gold protects you from currency devaluation",
        "savings_plan": "My Savings Plan",
        "savings_delete": "Delete Plan",
        "report_title": "Weekly Report",
        "report_sub": "Gold market summary · Auto-generated",
        "report_gen": "Generate Report",
        "report_dl": "Download PDF",
        "report_week": "Week Report",
        "report_perf": "Weekly Performance",
        "report_outlook": "Outlook for Next Week",
        "report_events": "Upcoming Economic Events",
        "report_signals": "Signal Summary",
        "widget_title": "Embed Widget",
        "widget_sub": "Add live gold price to your website in one line",
        "widget_copy": "Copy Code",
        "widget_preview": "Widget Preview",
        "widget_style": "Style",
        "widget_curr2": "Currency",
        "widget_copied": "✅ Copied!",
        "widget_instruct": "Copy this code and paste it into your website",
        "cb_title": "Central Bank Reserves",
        "cb_sub": "World gold reserves · WGC 2025 data",
        "cb_arab": "Arab Countries",
        "cb_world": "World's Largest Holders",
        "cb_rank": "Rank",
        "cb_country": "Country",
        "cb_tonnes": "Tonnes",
        "cb_pct": "% of Reserves",
        "cb_trend": "Trend",
        "cb_insight": "Insight",
    },
    "Français 🇫🇷": {
        "dir": "ltr",
        "app_name": "MANSA",
        "tagline": "Intelligence Or",
        "nav_dashboard": "🏠  Tableau de bord",
        "nav_markets":   "🌍  Marchés",
        "nav_charts":    "📈  Graphiques",
        "nav_simulator": "🔭  Simulateur",
        "nav_predictions":"🤖  Prédictions IA",
        "nav_data":      "📂  Explorateur de données",
        "nav_advisor":   "💬  Conseiller Or IA",
        "nav_settings":  "⚙️  Paramètres",

        "nav_signals":  "📡  Signaux",
        "nav_newssent": "🧠  Sentiment Actualités",
        "nav_supply":  "⛏️  Offre & Demande",
        "nav_currency":"💱  Convertisseur",
        "nav_alerts":     "🔔  Alertes Prix",
        "nav_heatmap":    "📊  Corrélations",
        "nav_mansa_score":"🏆  Score MANSA",
        "nav_zakat":      "☪️  Calculateur Zakat",
        "nav_compare":    "📈  Comparaison",
        "nav_journal":    "📓  Journal de Trade",
        "nav_goldmap":    "🌍  Carte Or",
        "nav_drawdown":   "📉  Test de Stress",
        "nav_portfolio":  "💼  Portefeuille",
        "nav_calculator": "🧮  Calculatrice",
        "nav_calendar":   "📅  Calendrier économique",
        "nav_sentiment":  "🌡️  Sentiment",
        "nav_sessions":   "🕐  Sessions de marché",
        "nav_game":   "🎮  Jeu Mansa",
        "nav_about":  "🏛️  À propos de Mansa",        "live": "En direct",
        "not_financial": "Pas un conseil financier",
        "quick_settings": "Paramètres rapides",
        "weight_unit": "Unité de poids",
        "purity": "Pureté de l'or",
        "theme": "Thème",
        "auto_refresh": "Actualisation auto (60s)",
        "primary_market": "Marché principal",
        "gold_intelligence": "Plateforme Intelligence Or",
        "real_time": "Temps réel · Marchés arabes & mondiaux",
        "spot_price": "Prix spot mondial",
        "key_stats": "Statistiques clés de l'or",
        "wk52_high": "Plus haut 52 sem.",
        "wk52_low": "Plus bas 52 sem.",
        "wk52_avg": "Moyenne 52 sem.",
        "ytd_return": "Rendement YTD",
        "gold_silver": "Ratio Or/Argent",
        "gold_oil": "Ratio Or/Pétrole",
        "market_overview": "Vue d'ensemble du marché",
        "stocks_indices": "Actions & Indices",
        "all_purities": "Toutes les puretés",
        "prediction_date": "Date de prédiction",
        "tomorrow": "Demain",
        "best_model": "Meilleur modèle",
        "algo_predictions": "Prédictions algorithmiques",
        "consensus": "Consensus",
        "model_high": "Prédiction haute",
        "model_low": "Prédiction basse",
        "spread": "Écart",
        "vs_spot": "vs spot",
        "pred_multi_unit": "Prédiction en plusieurs unités et devises",
        "no_models": "Aucun modèle trouvé. Lancez train_models.py.",
        "r2_scores": "Précision des modèles · R²",
        "prophet_forecast": "Prévision Prophet 30 jours",
        "select_model": "Choisir un modèle",
        "disclaimer": "Avertissement : à titre éducatif uniquement. Pas un conseil financier.",
        "arab_markets": "Marchés arabes",
        "intl_markets": "Marchés internationaux",
        "purity_matrix": "Matrice pureté × marché",
        "data_explorer": "Explorateur de données",
        "training_data": "Données d'entraînement utilisées pour les modèles",
        "total_rows": "Nombre de lignes",
        "features": "Variables",
        "from_date": "De",
        "to_date": "À",
        "filter_year": "Filtrer par année",
        "columns_display": "Colonnes à afficher",
        "rows_show": "Lignes à afficher",
        "feat_desc": "Description des variables",
        "gold_history": "Historique du prix de l'or",
        "trading_advisor": "Conseiller de trading",
        "live_signals": "Signaux techniques en direct",
        "price_levels": "Niveaux de prix clés",
        "trade_setup": "Configuration de la transaction",
        "personalised_advice": "Conseils personnalisés",
        "golden_rules": "Les 10 règles d'or du trading",
        "macro_env": "Environnement macro actuel",
        "overall_signal": "Signal global du marché",
        "bullish": "Haussier",
        "bearish": "Baissier",
        "neutral": "Neutre",
        "support": "Support",
        "resistance": "Résistance",
        "entry": "Entrée",
        "stop_loss": "Stop loss",
        "take_profit": "Take profit",
        "settings": "Paramètres",
        "design_theme": "Thème de conception",
        "display_prefs": "Préférences d'affichage",
        "show_purity_table": "Afficher tableau de pureté",
        "default_period": "Période graphique par défaut",
        "active_markets": "Marchés actifs",
        "active_stocks": "Actions & indices actifs",
        "conversion_ref": "Référence de conversion unité × pureté",
        "not_found_data": "Données d'entraînement introuvables.",
        "profile": "Profil du trader",
        "profile_opts": ["Débutant 🌱", "Intermédiaire 📊", "Avancé ⚡", "Investisseur long terme 🏛️"],
        "chatbot_title": "💬  Conseiller Or IA",
        "chatbot_sub": "Posez-moi n'importe quelle question sur le trading de l'or · Propulsé par IA",
        "chatbot_placeholder": "Tapez votre question... ex: Devrais-je acheter de l'or maintenant?",
        "chatbot_send": "Envoyer",
        "chatbot_clear": "Effacer",
        "chatbot_thinking": "Réflexion...",
        "chatbot_welcome": "Bonjour! Je suis votre conseiller or IA. Demandez-moi n'importe quoi sur l'or!",
        "chatbot_error": "Erreur. Veuillez réessayer.",
        "models_demo_note": "⚠️ Modèles IA introuvables. Prédictions de démonstration affichées.",
        "no_csv": "Fichier de données introuvable.",
        "indicators": "Indicateurs",
        "period": "Période",
        "chart_type": "Type de graphique",
        "live_prices": "Prix en direct",
        "yf_delay": "Yahoo Finance · ~15 min de délai",
        "live_snapshot": "📊 Snapshot marché en direct",
        "col_asset": "ACTIF",
        "col_price": "PRIX",
        "col_change": "VARIATION",
        "col_status": "STATUT",
        "data_up_to": "Données jusqu'à :",
        "added": "Ajouté",
        "new_rows_to": "nouvelles lignes · Données à jour jusqu'au",
        "update_error": "Erreur de mise à jour :",
        "latest": "Derniers",
        "rows_added": "lignes ajoutées",
        "rows_filtered": "lignes filtrées",
        "total_lc": "total",
        "sparklines": "Graphiques rapides · 12 derniers mois",
        "quick_questions": "Questions rapides",
        "brand_logos": "Logos · Un par thème",
        "developer": "Développeur & Créateur",
        "why_mansa": "Pourquoi Mansa ? · L'histoire de Mansa Musa",
        "mansa_title": "Mansa Musa — L'homme le plus riche de l'histoire",
        "hist_highlights": "Faits historiques",
        "mansa_caption": "Mansa Musa · Empereur du Mali",
        "mansa_dates": "1280 – 1337 CE",
        "mosque_caption": "Mosquée Djinguereber · Tombouctou",
        "mosque_built": "Construite par Mansa Musa · 1327 CE",
        "empire_lbl": "Empire",
        "trade_routes": "Routes commerciales",
        "empire_peak": "Empire du Mali à son apogée",
        "empire_century": "XIVe siècle · 2 millions de km²",
        "about_platform": "À propos de la plateforme · Par Own Al Ansari",
        "copyright": "© 2025 Own Al Ansari",
        "platform_name": "MANSA — Plateforme Intelligence Or",
        "position_details": "Détails des positions",
        "results": "Résultats",
        "risk_amount": "Montant risqué",
        "position_size_lbl": "Taille de position",
        "position_cost": "Coût de position",
        "risk_reward": "Risque/Récompense",
        "calc_pnl_sub": "Calculer le profit ou la perte attendue",
        "cost_lbl": "Coût",
        "value_lbl": "Valeur",
        "calc_margin_sub": "Calculer la marge requise pour le trading à effet de levier",
        "notional": "Valeur nominale",
        "req_margin": "Marge requise",
        "per_dollar": "Valeur par $1",
        "leverage_lbl": "Levier",
        "calc_be_sub": "Calculer le seuil de rentabilité avec frais",
        "breakeven": "Prix seuil",
        "above_entry": "au-dessus du prix d'entrée",
        "spread_lbl": "Écart",
        "commission_lbl": "Commission",
        "swap_lbl": "Coût swap",
        "today_lbl": "AUJOURD'HUI ⚡",
        "forecast_lbl": "Prévision :",
        "actual_lbl": "Réel :",
        "fear_lbl": "PEUR",
        "greed_lbl": "AVIDITÉ",
        "what_means_gold": "Qu'est-ce que cela signifie pour l'or ?",
        "index_components": "Composantes de l'indice",
        "market_status_now": "État du marché maintenant",
        "arab_mkts_primary": "⭐ Marchés arabes · Jordanie principal",
        "intl_mkts_lbl": "🌐 Marchés internationaux",
        "timeline_24h": "Calendrier 24h (UTC)",
        "gold_corr_assets": "🥇 Corrélation de l'or avec chaque actif",
        "five_pillars": "Les cinq piliers",
        "enter_holdings": "Entrez vos avoirs en or",
        "gold24k": "Or 24K (grammes)",
        "gold22k": "Or 22K (grammes)",
        "gold21k": "Or 21K (grammes)",
        "gold18k": "Or 18K (grammes)",
        "gold14k": "Or 14K (grammes)",
        "zakat_result": "Résultat du calcul de la Zakat",
        "total_gold_lbl": "Or total",
        "nisab_lbl": "Nissab",
        "total_value_lbl": "Valeur totale",
        "zakat_due": "Zakat due (2,5%)",
        "returns_lb": "🏆 Classement des rendements",
        "trade_log": "Journal des trades",
        "nisab_based": "Basé sur le prix spot argent : Or 24K ",
        "current_price_lbl": "Prix actuel",
        "interactive_sim": "Simulation interactive",
        "cb_reserves": "🏦 Réserves or des banques centrales (tonnes) · 2025",
        "mine_prod": "⛏️ Production minière or (tonnes/an 2024)",
        "global_demand": "📊 Demande mondiale en or (tonnes 2024)",
        "major_etfs": "📊 Principaux ETF or",
        "gram_arab": "Prix du gramme d'or en devises arabes",
        "auto_refresh_60": "Tarifs actualisés toutes les 60s",
        "overall_signal_ts": "SIGNAL GLOBAL MANSA · ",
        "confidence_lbl": "Confiance",
        "buy_lbl": "ACHETER",
        "sell_lbl": "VENDRE",
        "all_signals": "📋 Détail de tous les signaux",
        "action_buy": "Action suggérée : ACHETER",
        "entry_lbl": "Entrée",
        "action_sell": "Action suggérée : VENDRE ou ATTENDRE",
        "exit_sell": "Sortie/Vente à",
        "action_wait": "Action suggérée : ATTENDRE signal plus clair",
        "bullish_lbl": "Haussier",
        "neutral_lbl": "Neutre",
        "bearish_lbl": "Baissier",
        "very_bearish": "Très baissier",
        "average_lbl": "Moyenne",
        "very_bullish": "Très haussier",
        "article_analysis": "📰 Analyse article par article",
        "session_score": "Score de session",
        "high_score_lbl": "Meilleur score",
        "start_game": "Démarrer le jeu",
        "amazing_10": "Incroyable ! 10 pièces d'or !",
        "game_over": "Partie terminée ☽",
        "gold_collected": "Or collecté",
        "play_again": "Rejouer",
        "restart_lbl": "Recommencer",
        "calc_pos_sub": "Calculez la taille de position adaptée à votre tolérance au risque",
        "tomorrow_lbl": "Demain",
        "days_lbl": "dans ",
        "neutral_sig": "NEUTRE",
        "stop_loss_lbl": "Stop loss",
        "news_sources": "Actualisé toutes les 15 min · Sources : Reuters · Kitco · FXStreet · MarketWatch",
        "game_instructions": "⬆ ESPACE ou clic pour sauter · Collectez les pièces d'or · Battez votre record !",
        "update_hs": "🏆 Nouveau record",
        "feat_info": "Informations · Histoire · Relations · Signal",
        "history_lbl": "📖 Histoire",
        "relation_gold": "🔗 Relation avec l'or",
        "closes_in": "Ferme dans",
        "opens_in": "Ouvre dans",
        "neutral_lc": "NEUTRE",
        "add_new_alert": "Ajouter une alerte",
        "target_price": "Prix cible (USD/oz)",
        "direction_lbl": "Direction",
        "alert_label": "Libellé de l'alerte",
        "why_level": "Pourquoi ce niveau est-il important ?",
        "save_alert": "Enregistrer l'alerte",
        "alert_saved": "🔔 Alerte enregistrée !",
        "alert_triggered_lbl": "ALERTE DÉCLENCHÉE !",
        "current_lbl": "Actuel",
        "no_alerts_msg": "Aucune alerte active — ajoutez une alerte ci-dessus",
        "clear_triggered": "Effacer déclenchées",
        "alert_at": "Alerte à",
        "distance_lbl": "Distance",
        "nav_demo": "🎯  Trading démo",
        "nav_savings": "🪙  Plan d'épargne or",
        "nav_report": "📋  Rapport hebdomadaire",
        "nav_widget": "🔌  Widget intégrable",
        "nav_cb": "🏦  Réserves des banques centrales",
        "demo_title": "Trading Démo",
        "demo_sub": "Tradez avec de l'argent virtuel · Zéro risque réel",
        "demo_balance": "Solde démo",
        "demo_buy": "Acheter de l'or",
        "demo_sell": "Vendre de l'or",
        "demo_reset": "Réinitialiser le compte",
        "demo_pnl": "Profit / Perte",
        "demo_holdings": "Portefeuille démo",
        "demo_trades": "Journal démo",
        "demo_note": "💡 Compte démo — aucun argent réel n'est utilisé",
        "demo_qty": "Quantité (grammes)",
        "demo_cleared": "Compte démo réinitialisé",
        "savings_title": "Plan d'épargne or",
        "savings_sub": "Épargnez en or chaque mois · Protection contre l'inflation",
        "savings_monthly": "Montant mensuel",
        "savings_since": "Date de début",
        "savings_curr": "Devise",
        "savings_add": "Ajouter un plan",
        "savings_total": "Total épargné",
        "savings_gold": "Or accumulé",
        "savings_value": "Valeur actuelle",
        "savings_gain": "Gain vs épargne en cash",
        "savings_vs": "Comparaison : or vs épargne cash",
        "savings_note": "💡 L'épargne en or vous protège de la dévaluation",
        "savings_plan": "Mon plan d'épargne",
        "savings_delete": "Supprimer le plan",
        "report_title": "Rapport hebdomadaire",
        "report_sub": "Résumé du marché de l'or · Généré automatiquement",
        "report_gen": "Générer le rapport",
        "report_dl": "Télécharger PDF",
        "report_week": "Rapport semaine",
        "report_perf": "Performance hebdomadaire",
        "report_outlook": "Perspectives pour la semaine prochaine",
        "report_events": "Événements économiques à venir",
        "report_signals": "Résumé des signaux",
        "widget_title": "Widget intégrable",
        "widget_sub": "Ajoutez le prix de l'or à votre site en une ligne",
        "widget_copy": "Copier le code",
        "widget_preview": "Aperçu du widget",
        "widget_style": "Style",
        "widget_curr2": "Devise",
        "widget_copied": "✅ Copié !",
        "widget_instruct": "Copiez ce code et collez-le dans votre site web",
        "cb_title": "Réserves des banques centrales",
        "cb_sub": "Réserves d'or mondiales · Données WGC 2025",
        "cb_arab": "Pays arabes",
        "cb_world": "Plus grands détenteurs mondiaux",
        "cb_rank": "Rang",
        "cb_country": "Pays",
        "cb_tonnes": "Tonnes",
        "cb_pct": "% des réserves",
        "cb_trend": "Tendance",
        "cb_insight": "Analyse",
    },
    "Türkçe 🇹🇷": {
        "dir": "ltr",
        "app_name": "MANSA",
        "tagline": "Altın Zekası",
        "nav_dashboard": "🏠  Panel",
        "nav_markets":   "🌍  Piyasalar",
        "nav_charts":    "📈  Grafikler",
        "nav_simulator": "🔭  Simülatör",
        "nav_predictions":"🤖  YZ Tahminleri",
        "nav_data":      "📂  Veri Gezgini",
        "nav_advisor":   "💬  YZ Altın Danışmanı",
        "nav_settings":  "⚙️  Ayarlar",

        "nav_signals":  "📡  Sinyal Tablosu",
        "nav_newssent": "🧠  Haber Analizi",
        "nav_supply":  "⛏️  Arz & Talep",
        "nav_currency":"💱  Döviz Çevirici",
        "nav_alerts":     "🔔  Fiyat Uyarıları",
        "nav_heatmap":    "📊  Korelasyon",
        "nav_mansa_score":"🏆  MANSA Skoru",
        "nav_zakat":      "☪️  Zekat Hesaplayıcı",
        "nav_compare":    "📈  Varlık Karşılaştırma",
        "nav_journal":    "📓  İşlem Günlüğü",
        "nav_goldmap":    "🌍  Altın Haritası",
        "nav_drawdown":   "📉  Stres Testi",
        "nav_portfolio":  "💼  Portföy",
        "nav_calculator": "🧮  Hesaplayıcı",
        "nav_calendar":   "📅  Ekonomik Takvim",
        "nav_sentiment":  "🌡️  Duygu Endeksi",
        "nav_sessions":   "🕐  Piyasa Seansları",
        "nav_game":   "🎮  Mansa Oyunu",
        "nav_about":  "🏛️  Mansa Hakkında",        "live": "Canlı",
        "not_financial": "Finansal tavsiye değil",
        "quick_settings": "Hızlı Ayarlar",
        "weight_unit": "Ağırlık Birimi",
        "purity": "Altın Saflığı",
        "theme": "Tema",
        "auto_refresh": "Otomatik yenile (60s)",
        "primary_market": "Ana Piyasa",
        "gold_intelligence": "Altın Zekâ Platformu",
        "real_time": "Canlı · Arap & küresel piyasalar",
        "spot_price": "Global Spot Fiyatı",
        "key_stats": "Temel Altın İstatistikleri",
        "wk52_high": "52H En Yüksek",
        "wk52_low": "52H En Düşük",
        "wk52_avg": "52H Ortalama",
        "ytd_return": "YTD Getiri",
        "gold_silver": "Altın/Gümüş Oranı",
        "gold_oil": "Altın/Petrol Oranı",
        "market_overview": "Piyasa Genel Bakış",
        "stocks_indices": "Hisse & Endeksler",
        "all_purities": "Tüm Saflıklar",
        "prediction_date": "Tahmin Tarihi",
        "tomorrow": "Yarın",
        "best_model": "En İyi Model",
        "algo_predictions": "Algoritma Tahminleri",
        "consensus": "Konsensüs",
        "model_high": "Model Yüksek",
        "model_low": "Model Düşük",
        "spread": "Fark",
        "vs_spot": "spot'a karşı",
        "pred_multi_unit": "Çoklu Birim & Para Birimi Tahmini",
        "no_models": "Model bulunamadı. Önce train_models.py çalıştırın.",
        "r2_scores": "Model Doğruluğu · R²",
        "prophet_forecast": "Prophet 30 Günlük Tahmin",
        "select_model": "Model Seç",
        "disclaimer": "Uyarı: Yalnızca eğitim amaçlıdır. Finansal tavsiye değildir.",
        "arab_markets": "Arap Piyasaları",
        "intl_markets": "Uluslararası Piyasalar",
        "purity_matrix": "Saflık × Piyasa Matrisi",
        "data_explorer": "Veri Gezgini",
        "training_data": "Model eğitiminde kullanılan veri seti",
        "total_rows": "Toplam Satır",
        "features": "Değişkenler",
        "from_date": "Başlangıç",
        "to_date": "Bitiş",
        "filter_year": "Yıla Göre Filtrele",
        "columns_display": "Gösterilecek Sütunlar",
        "rows_show": "Gösterilecek Satır Sayısı",
        "feat_desc": "Değişken Açıklamaları",
        "gold_history": "Altın Fiyat Geçmişi",
        "trading_advisor": "İşlem Danışmanı",
        "live_signals": "Canlı Teknik Sinyaller",
        "price_levels": "Temel Fiyat Seviyeleri",
        "trade_setup": "İşlem Kurulumu",
        "personalised_advice": "Kişiselleştirilmiş Tavsiyeler",
        "golden_rules": "Altın Ticaretinin 10 Altın Kuralı",
        "macro_env": "Mevcut Makro Ortam",
        "overall_signal": "Genel Piyasa Sinyali",
        "bullish": "Yükseliş",
        "bearish": "Düşüş",
        "neutral": "Nötr",
        "support": "Destek",
        "resistance": "Direnç",
        "entry": "Giriş",
        "stop_loss": "Stop Loss",
        "take_profit": "Kâr Al",
        "settings": "Ayarlar",
        "design_theme": "Tasarım Teması",
        "display_prefs": "Görüntüleme Tercihleri",
        "show_purity_table": "Panelde saflık tablosunu göster",
        "default_period": "Varsayılan Grafik Dönemi",
        "active_markets": "Aktif Piyasalar",
        "active_stocks": "Aktif Hisse & Endeksler",
        "conversion_ref": "Birim × Saflık Dönüşüm Referansı",
        "not_found_data": "Eğitim verisi bulunamadı.",
        "profile": "Trader Profili",
        "profile_opts": ["Başlangıç 🌱", "Orta Düzey 📊", "İleri Düzey ⚡", "Uzun Vadeli Yatırımcı 🏛️"],
        "chatbot_title": "💬  YZ Altın Danışmanı",
        "chatbot_sub": "Altın ticareti hakkında her şeyi sorun · YZ destekli",
        "chatbot_placeholder": "Sorunuzu yazın... örn: Şimdi altın almalı mıyım?",
        "chatbot_send": "Gönder",
        "chatbot_clear": "Sohbeti Temizle",
        "chatbot_thinking": "Düşünüyor...",
        "chatbot_welcome": "Merhaba! Ben YZ Altın Danışmanınızım. Altın hakkında her şeyi sorabilirsiniz!",
        "chatbot_error": "Hata oluştu. Lütfen tekrar deneyin.",
        "models_demo_note": "⚠️ YZ modelleri bulunamadı. Demo tahminler gösteriliyor.",
        "no_csv": "Veri dosyası bulunamadı.",
        "indicators": "Göstergeler",
        "period": "Dönem",
        "chart_type": "Grafik Türü",
        "live_prices": "Canlı fiyatlar",
        "yf_delay": "Yahoo Finance · ~15 dk gecikme",
        "live_snapshot": "📊 Canlı Piyasa Özeti",
        "col_asset": "VARLIK",
        "col_price": "FİYAT",
        "col_change": "DEĞİŞİM",
        "col_status": "DURUM",
        "data_up_to": "Veri tarihi:",
        "added": "Eklendi",
        "new_rows_to": "yeni satır · Veri güncel:",
        "update_error": "Güncelleme hatası:",
        "latest": "Son",
        "rows_added": "satır eklendi",
        "rows_filtered": "filtreli satır",
        "total_lc": "toplam",
        "sparklines": "Mini grafikler · Son 12 ay",
        "quick_questions": "Hızlı Sorular",
        "brand_logos": "Logolar · Her tema için",
        "developer": "Geliştirici & Yaratıcı",
        "why_mansa": "Neden Mansa? · Mansa Musa'nın Hikayesi",
        "mansa_title": "Mansa Musa — Tarihin En Zengin İnsanı",
        "hist_highlights": "Tarihî Öne Çıkanlar",
        "mansa_caption": "Mansa Musa · Mali İmparatoru",
        "mansa_dates": "1280 – 1337",
        "mosque_caption": "Djinguereber Camii · Timbuktu",
        "mosque_built": "Mansa Musa tarafından yapıldı · 1327",
        "empire_lbl": "İmparatorluk",
        "trade_routes": "Ticaret Yolları",
        "empire_peak": "Mali İmparatorluğu Zirvede",
        "empire_century": "14. Yüzyıl · 2 Milyon km²",
        "about_platform": "Platform Hakkında · Own Al Ansari",
        "copyright": "© 2025 Own Al Ansari",
        "platform_name": "MANSA Altın Zekâ Platformu",
        "position_details": "Pozisyon Detayları",
        "results": "Sonuçlar",
        "risk_amount": "Risk Tutarı",
        "position_size_lbl": "Pozisyon Büyüklüğü",
        "position_cost": "Pozisyon Maliyeti",
        "risk_reward": "Risk/Ödül",
        "calc_pnl_sub": "Beklenen kâr veya zararı hesaplayın",
        "cost_lbl": "Maliyet",
        "value_lbl": "Değer",
        "calc_margin_sub": "Kaldıraçlı işlem için gerekli marjı hesaplayın",
        "notional": "Nominal Değer",
        "req_margin": "Gerekli Marj",
        "per_dollar": "$1 başına değer",
        "leverage_lbl": "Kaldıraç",
        "calc_be_sub": "İşlem maliyetleri dahil başabaş fiyatı hesaplayın",
        "breakeven": "Başabaş Fiyatı",
        "above_entry": "giriş üzerinde",
        "spread_lbl": "Fark",
        "commission_lbl": "Komisyon",
        "swap_lbl": "Swap maliyeti",
        "today_lbl": "BUGÜN ⚡",
        "forecast_lbl": "Tahmin:",
        "actual_lbl": "Gerçek:",
        "fear_lbl": "KORKU",
        "greed_lbl": "AÇGÖZLÜLÜK",
        "what_means_gold": "Bu altın için ne anlama gelir?",
        "index_components": "Endeks Bileşenleri",
        "market_status_now": "Piyasa Durumu Şu An",
        "arab_mkts_primary": "⭐ Arap Piyasaları · Ürdün Ana Piyasa",
        "intl_mkts_lbl": "🌐 Uluslararası Piyasalar",
        "timeline_24h": "24 Saatlik Zaman Çizelgesi (UTC)",
        "gold_corr_assets": "🥇 Altının Her Varlıkla Korelasyonu",
        "five_pillars": "Beş Sütun Analizi",
        "enter_holdings": "Altın Varlıklarınızı Girin",
        "gold24k": "24K Altın (gram)",
        "gold22k": "22K Altın (gram)",
        "gold21k": "21K Altın (gram)",
        "gold18k": "18K Altın (gram)",
        "gold14k": "14K Altın (gram)",
        "zakat_result": "Zekat Hesaplama Sonucu",
        "total_gold_lbl": "Toplam Altın",
        "nisab_lbl": "Nisap",
        "total_value_lbl": "Toplam Değer",
        "zakat_due": "Ödenecek Zekat (2,5%)",
        "returns_lb": "🏆 Getiri Sıralaması",
        "trade_log": "İşlem Günlüğü",
        "nisab_based": "Canlı gümüş fiyatına göre: 24K Altın ",
        "current_price_lbl": "Mevcut fiyat",
        "interactive_sim": "Etkileşimli Simülasyon",
        "cb_reserves": "🏦 Merkez Bankası Altın Rezervleri (ton) · 2025",
        "mine_prod": "⛏️ Altın Maden Üretimi (ton/yıl 2024)",
        "global_demand": "📊 Küresel Altın Talebi (ton 2024)",
        "major_etfs": "📊 Büyük Altın ETF'leri",
        "gram_arab": "Altın Gram Fiyatı Arap Para Birimlerinde",
        "auto_refresh_60": "Fiyatlar her 60 saniyede güncellenir",
        "overall_signal_ts": "MANSA GENEL SİNYAL · ",
        "confidence_lbl": "Güven",
        "buy_lbl": "AL",
        "sell_lbl": "SAT",
        "all_signals": "📋 Tüm Sinyal Detayları",
        "action_buy": "Önerilen Eylem: AL",
        "entry_lbl": "Giriş",
        "action_sell": "Önerilen Eylem: SAT veya BEKLE",
        "exit_sell": "Çıkış/Sat:",
        "action_wait": "Önerilen Eylem: Net sinyal için BEKLE",
        "bullish_lbl": "Yükseliş",
        "neutral_lbl": "Nötr",
        "bearish_lbl": "Düşüş",
        "very_bearish": "Çok Düşüş",
        "average_lbl": "Ortalama",
        "very_bullish": "Çok Yükseliş",
        "article_analysis": "📰 Makale Bazlı Analiz",
        "session_score": "Oturum Puanı",
        "high_score_lbl": "En Yüksek Puan",
        "start_game": "Oyunu Başlat",
        "amazing_10": "Harika! 10 altın sikke!",
        "game_over": "Oyun Bitti ☽",
        "gold_collected": "Toplanan altın",
        "play_again": "Tekrar Oyna",
        "restart_lbl": "Yeniden Başlat",
        "calc_pos_sub": "Risk toleransınıza göre doğru pozisyon büyüklüğünü hesaplayın",
        "tomorrow_lbl": "Yarın",
        "days_lbl": "içinde ",
        "neutral_sig": "NÖTR",
        "stop_loss_lbl": "Stop Loss",
        "news_sources": "Her 15 dakikada güncellenir · Kaynaklar: Reuters · Kitco · FXStreet · MarketWatch",
        "game_instructions": "⬆ Zıplamak için BOŞLUK ya da tıklayın · Altın toplayın · Rekor kırın!",
        "update_hs": "🏆 Skoru Güncelle",
        "feat_info": "Değişken Bilgisi · Tarih · İlişkiler · Sinyal",
        "history_lbl": "📖 Tarih",
        "relation_gold": "🔗 Altınla İlişki",
        "closes_in": "Kapanıyor",
        "opens_in": "Açılıyor",
        "neutral_lc": "NÖTR",
        "add_new_alert": "Yeni Uyarı Ekle",
        "target_price": "Hedef Fiyat (USD/oz)",
        "direction_lbl": "Yön",
        "alert_label": "Uyarı Etiketi",
        "why_level": "Bu seviye neden önemli?",
        "save_alert": "Uyarıyı Kaydet",
        "alert_saved": "🔔 Uyarı kaydedildi!",
        "alert_triggered_lbl": "UYARI TETİKLENDİ!",
        "current_lbl": "Mevcut",
        "no_alerts_msg": "Aktif uyarı yok — yukarıdan hedef fiyat ekleyin",
        "clear_triggered": "Tetiklenenleri temizle",
        "alert_at": "Uyarı:",
        "distance_lbl": "Mesafe",
        "nav_demo": "🎯  Demo Ticaret",
        "nav_savings": "🪙  Altın Birikim Planı",
        "nav_report": "📋  Haftalık Rapor",
        "nav_widget": "🔌  Gömme Widget",
        "nav_cb": "🏦  Merkez Bankası Rezervleri",
        "demo_title": "Demo Ticaret",
        "demo_sub": "Sanal para ile işlem yapın · Gerçek risk yok",
        "demo_balance": "Demo Bakiye",
        "demo_buy": "Altın Al",
        "demo_sell": "Altın Sat",
        "demo_reset": "Hesabı Sıfırla",
        "demo_pnl": "Kâr / Zarar",
        "demo_holdings": "Demo Portföy",
        "demo_trades": "Demo İşlem Günlüğü",
        "demo_note": "💡 Demo hesap — gerçek para kullanılmaz",
        "demo_qty": "Miktar (gram)",
        "demo_cleared": "Demo hesap sıfırlandı",
        "savings_title": "Altın Birikim Planı",
        "savings_sub": "Her ay altın biriktirin · Enflasyon koruması",
        "savings_monthly": "Aylık Tutar",
        "savings_since": "Başlangıç Tarihi",
        "savings_curr": "Para Birimi",
        "savings_add": "Plan Ekle",
        "savings_total": "Toplam Birikim",
        "savings_gold": "Biriken Altın",
        "savings_value": "Güncel Değer",
        "savings_gain": "Nakit birikime kıyasla kazanç",
        "savings_vs": "Karşılaştırma: Altın vs Nakit Birikim",
        "savings_note": "💡 Altında birikim, kur değer kaybına karşı koruma sağlar",
        "savings_plan": "Birikim Planım",
        "savings_delete": "Planı Sil",
        "report_title": "Haftalık Rapor",
        "report_sub": "Altın piyasası özeti · Otomatik oluşturulur",
        "report_gen": "Rapor Oluştur",
        "report_dl": "PDF İndir",
        "report_week": "Hafta Raporu",
        "report_perf": "Haftalık Performans",
        "report_outlook": "Gelecek Hafta Görünümü",
        "report_events": "Yaklaşan Ekonomik Olaylar",
        "report_signals": "Sinyal Özeti",
        "widget_title": "Gömme Widget",
        "widget_sub": "Web sitenize tek satırla canlı altın fiyatı ekleyin",
        "widget_copy": "Kodu Kopyala",
        "widget_preview": "Widget Önizleme",
        "widget_style": "Stil",
        "widget_curr2": "Para Birimi",
        "widget_copied": "✅ Kopyalandı!",
        "widget_instruct": "Bu kodu kopyalayıp web sitenize yapıştırın",
        "cb_title": "Merkez Bankası Rezervleri",
        "cb_sub": "Dünya altın rezervleri · WGC 2025 verileri",
        "cb_arab": "Arap Ülkeleri",
        "cb_world": "Dünyanın En Büyük Sahipleri",
        "cb_rank": "Sıra",
        "cb_country": "Ülke",
        "cb_tonnes": "Ton",
        "cb_pct": "Rezervlerin %'si",
        "cb_trend": "Trend",
        "cb_insight": "Analiz",
    },
    "اردو 🇵🇰": {
        "dir": "rtl",
        "app_name": "مانسا",
        "tagline": "سونے کی ذہانت",
        "nav_dashboard": "🏠  ڈیش بورڈ",
        "nav_markets":   "🌍  مارکیٹیں",
        "nav_charts":    "📈  چارٹس",
        "nav_simulator": "🔭  سمیولیٹر",
        "nav_predictions":"🤖  اے آئی پیشگوئی",
        "nav_data":      "📂  ڈیٹا ایکسپلورر",
        "nav_advisor":   "💬  اے آئی گولڈ مشیر",
        "nav_settings":  "⚙️  ترتیبات",

        "nav_signals":  "📡  ٹریڈنگ سگنل",
        "nav_newssent": "🧠  خبر تجزیہ",
        "nav_supply":  "⛏️  طلب و رسد",
        "nav_currency":"💱  کرنسی کنورٹر",
        "nav_alerts":     "🔔  قیمت الرٹ",
        "nav_heatmap":    "📊  ارتباط نقشہ",
        "nav_mansa_score":"🏆  مانسا سکور",
        "nav_zakat":      "☪️  زکوٰۃ کیلکولیٹر",
        "nav_compare":    "📈  اثاثہ موازنہ",
        "nav_journal":    "📓  ٹریڈ جرنل",
        "nav_goldmap":    "🌍  سونے کا نقشہ",
        "nav_drawdown":   "📉  اسٹریس ٹیسٹ",
        "nav_portfolio":  "💼  پورٹ فولیو",
        "nav_calculator": "🧮  حساب کتاب",
        "nav_calendar":   "📅  اقتصادی کیلنڈر",
        "nav_sentiment":  "🌡️  جذبات انڈیکس",
        "nav_sessions":   "🕐  مارکیٹ سیشن",
        "nav_game":   "🎮  مانسا گیم",
        "nav_about":  "🏛️  مانسا کے بارے میں",        "live": "لائیو",
        "not_financial": "مالی مشورہ نہیں",
        "quick_settings": "فوری ترتیبات",
        "weight_unit": "وزن کی اکائی",
        "purity": "سونے کا عیار",
        "theme": "ڈیزائن تھیم",
        "auto_refresh": "خودکار تازہ کاری (60 سیکنڈ)",
        "primary_market": "بنیادی مارکیٹ",
        "gold_intelligence": "سونے کی ذہانت پلیٹ فارم",
        "real_time": "ریئل ٹائم · عرب اور عالمی مارکیٹیں",
        "spot_price": "عالمی اسپاٹ قیمت",
        "key_stats": "سونے کے اہم اعداد و شمار",
        "wk52_high": "52 ہفتے کی بلند ترین",
        "wk52_low": "52 ہفتے کی کم ترین",
        "wk52_avg": "52 ہفتے کی اوسط",
        "ytd_return": "سال کا منافع",
        "gold_silver": "سونا/چاندی تناسب",
        "gold_oil": "سونا/تیل تناسب",
        "market_overview": "مارکیٹ کا جائزہ",
        "stocks_indices": "اسٹاکس اور انڈیکس",
        "all_purities": "تمام عیار",
        "prediction_date": "پیشگوئی کی تاریخ",
        "tomorrow": "کل",
        "best_model": "بہترین ماڈل",
        "algo_predictions": "الگورتھم پیشگوئیاں",
        "consensus": "اتفاق رائے",
        "model_high": "بلند ترین پیشگوئی",
        "model_low": "کم ترین پیشگوئی",
        "spread": "فرق",
        "vs_spot": "موجودہ قیمت کے مقابلے",
        "pred_multi_unit": "متعدد اکائیوں اور کرنسیوں میں پیشگوئی",
        "no_models": "کوئی ماڈل نہیں ملا۔ پہلے train_models.py چلائیں۔",
        "r2_scores": "ماڈل کی درستگی · R²",
        "prophet_forecast": "Prophet 30 دن کی پیشگوئی",
        "select_model": "ماڈل منتخب کریں",
        "disclaimer": "نوٹ: یہ معلومات صرف تعلیمی مقاصد کے لیے ہے۔ مالی مشورہ نہیں۔",
        "arab_markets": "عرب مارکیٹیں",
        "intl_markets": "بین الاقوامی مارکیٹیں",
        "purity_matrix": "عیار × مارکیٹ میٹرکس",
        "data_explorer": "ڈیٹا ایکسپلورر",
        "training_data": "ماڈل بنانے کے لیے استعمال شدہ ڈیٹا",
        "total_rows": "کل صفیں",
        "features": "خصوصیات",
        "from_date": "سے",
        "to_date": "تک",
        "filter_year": "سال کے مطابق فلٹر کریں",
        "columns_display": "کالم دکھائیں",
        "rows_show": "صفیں دکھائیں",
        "feat_desc": "خصوصیات کی تفصیل",
        "gold_history": "سونے کی قیمتوں کی تاریخ",
        "trading_advisor": "تجارتی مشیر",
        "live_signals": "لائیو تکنیکی اشارے",
        "price_levels": "قیمتوں کی سطحیں",
        "trade_setup": "ٹریڈ سیٹ اپ",
        "personalised_advice": "ذاتی نصیحت",
        "golden_rules": "سونے کی تجارت کے 10 سنہرے اصول",
        "macro_env": "موجودہ میکرو ماحول",
        "overall_signal": "مجموعی مارکیٹ سگنل",
        "bullish": "تیزی",
        "bearish": "مندی",
        "neutral": "غیر جانبدار",
        "support": "سپورٹ",
        "resistance": "مزاحمت",
        "entry": "داخلہ",
        "stop_loss": "اسٹاپ لاس",
        "take_profit": "منافع لیں",
        "settings": "ترتیبات",
        "design_theme": "ڈیزائن تھیم",
        "display_prefs": "ڈسپلے ترجیحات",
        "show_purity_table": "ڈیش بورڈ پر عیار جدول دکھائیں",
        "default_period": "پہلے سے طے شدہ چارٹ کی مدت",
        "active_markets": "فعال مارکیٹیں",
        "active_stocks": "فعال اسٹاکس اور انڈیکس",
        "conversion_ref": "اکائی × عیار تبادلہ حوالہ",
        "not_found_data": "تربیتی ڈیٹا نہیں ملا۔",
        "profile": "تاجر کا پروفائل",
        "profile_opts": ["ابتدائی 🌱", "درمیانی 📊", "اعلی درجے کا ⚡", "طویل مدتی سرمایہ کار 🏛️"],
        "chatbot_title": "💬  اے آئی گولڈ مشیر",
        "chatbot_sub": "سونے کی تجارت کے بارے میں کچھ بھی پوچھیں · اے آئی سے مدد",
        "chatbot_placeholder": "اپنا سوال لکھیں... مثلاً: کیا مجھے ابھی سونا خریدنا چاہیے؟",
        "chatbot_send": "بھیجیں",
        "chatbot_clear": "گفتگو صاف کریں",
        "chatbot_thinking": "سوچ رہا ہے...",
        "chatbot_welcome": "سلام! میں آپ کا اے آئی گولڈ مشیر ہوں۔ سونے کے بارے میں کچھ بھی پوچھیں!",
        "chatbot_error": "خطا ہوئی۔ دوبارہ کوشش کریں۔",
        "models_demo_note": "⚠️ اے آئی ماڈل نہیں ملے۔ ڈیمو پیشگوئیاں دکھائی جا رہی ہیں۔",
        "no_csv": "ڈیٹا فائل نہیں ملی۔",
        "indicators": "اشارے",
        "period": "مدت",
        "chart_type": "چارٹ کی قسم",
        "live_prices": "لائیو قیمتیں",
        "yf_delay": "Yahoo Finance · ~15 منٹ تاخیر",
        "live_snapshot": "📊 لائیو مارکیٹ جائزہ",
        "col_asset": "اثاثہ",
        "col_price": "قیمت",
        "col_change": "تبدیلی",
        "col_status": "حیثیت",
        "data_up_to": "ڈیٹا تاریخ:",
        "added": "شامل کیا",
        "new_rows_to": "نئی قطاریں · ڈیٹا اپ ٹو:",
        "update_error": "اپ ڈیٹ خطا:",
        "latest": "تازہ ترین",
        "rows_added": "قطاریں شامل",
        "rows_filtered": "فلٹر شدہ قطاریں",
        "total_lc": "کل",
        "sparklines": "اسپارک لائنز · آخری 12 ماہ",
        "quick_questions": "فوری سوالات",
        "brand_logos": "لوگو · ہر تھیم کے لیے",
        "developer": "ڈویلپر اور خالق",
        "why_mansa": "مانسا کیوں؟ · مانسا موسیٰ کی کہانی",
        "mansa_title": "مانسا موسیٰ — تاریخ کا سب سے امیر آدمی",
        "hist_highlights": "تاریخی نکات",
        "mansa_caption": "مانسا موسیٰ · مالی کا شہنشاہ",
        "mansa_dates": "1280 – 1337 عیسوی",
        "mosque_caption": "جنگریبر مسجد · ٹمبکٹو",
        "mosque_built": "مانسا موسیٰ نے بنائی · 1327 عیسوی",
        "empire_lbl": "سلطنت",
        "trade_routes": "تجارتی راستے",
        "empire_peak": "مالی سلطنت عروج پر",
        "empire_century": "14ویں صدی · 20 لاکھ کلومیٹر²",
        "about_platform": "پلیٹ فارم کے بارے میں · عون انصاری",
        "copyright": "© 2025 عون انصاری",
        "platform_name": "مانسا گولڈ انٹیلیجنس پلیٹ فارم",
        "position_details": "پوزیشن تفصیلات",
        "results": "نتائج",
        "risk_amount": "خطرے کی رقم",
        "position_size_lbl": "پوزیشن کا حجم",
        "position_cost": "پوزیشن کی لاگت",
        "risk_reward": "خطرہ/انعام",
        "calc_pnl_sub": "متوقع نفع یا نقصان کا حساب کریں",
        "cost_lbl": "لاگت",
        "value_lbl": "قدر",
        "calc_margin_sub": "لیوریج ٹریڈنگ کے لیے مطلوبہ مارجن کا حساب کریں",
        "notional": "برائے نام قدر",
        "req_margin": "مطلوبہ مارجن",
        "per_dollar": "فی $1 قدر",
        "leverage_lbl": "لیوریج",
        "calc_be_sub": "تجارتی اخراجات سمیت بریک ایون قیمت کا حساب کریں",
        "breakeven": "بریک ایون قیمت",
        "above_entry": "داخلے سے اوپر",
        "spread_lbl": "فرق",
        "commission_lbl": "کمیشن",
        "swap_lbl": "سویپ لاگت",
        "today_lbl": "آج ⚡",
        "forecast_lbl": "پیشگوئی:",
        "actual_lbl": "حقیقی:",
        "fear_lbl": "خوف",
        "greed_lbl": "لالچ",
        "what_means_gold": "یہ سونے کے لیے کیا مطلب رکھتا ہے؟",
        "index_components": "انڈیکس کے اجزاء",
        "market_status_now": "ابھی مارکیٹ کی صورتحال",
        "arab_mkts_primary": "⭐ عرب مارکیٹیں · اردن بنیادی",
        "intl_mkts_lbl": "🌐 بین الاقوامی مارکیٹیں",
        "timeline_24h": "24 گھنٹے کا ٹائم لائن (UTC)",
        "gold_corr_assets": "🥇 سونے کا ہر اثاثے سے تعلق",
        "five_pillars": "پانچ ستون",
        "enter_holdings": "اپنا سونا درج کریں",
        "gold24k": "24K سونا (گرام)",
        "gold22k": "22K سونا (گرام)",
        "gold21k": "21K سونا (گرام)",
        "gold18k": "18K سونا (گرام)",
        "gold14k": "14K سونا (گرام)",
        "zakat_result": "زکوٰۃ حساب کا نتیجہ",
        "total_gold_lbl": "کل سونا",
        "nisab_lbl": "نصاب",
        "total_value_lbl": "کل قدر",
        "zakat_due": "واجب الادا زکوٰۃ (2.5%)",
        "returns_lb": "🏆 منافع کی درجہ بندی",
        "trade_log": "تجارتی لاگ",
        "nisab_based": "لائیو چاندی کی قیمت پر: 24K سونا ",
        "current_price_lbl": "موجودہ قیمت",
        "interactive_sim": "انٹرایکٹو سمیولیشن",
        "cb_reserves": "🏦 مرکزی بینک سونے کے ذخائر (ٹن) · 2025",
        "mine_prod": "⛏️ سونے کی کان کنی (ٹن/سال 2024)",
        "global_demand": "📊 عالمی سونے کی طلب (ٹن 2024)",
        "major_etfs": "📊 بڑے گولڈ ETFs",
        "gram_arab": "عرب کرنسیوں میں سونے کی گرام قیمت",
        "auto_refresh_60": "قیمتیں ہر 60 سیکنڈ میں تازہ ہوتی ہیں",
        "overall_signal_ts": "مانسا مجموعی سگنل · ",
        "confidence_lbl": "اعتماد",
        "buy_lbl": "خریدیں",
        "sell_lbl": "بیچیں",
        "all_signals": "📋 تمام سگنل تفصیلات",
        "action_buy": "تجویز کردہ اقدام: خریدیں",
        "entry_lbl": "داخلہ",
        "action_sell": "تجویز کردہ اقدام: بیچیں یا انتظار کریں",
        "exit_sell": "خروج/فروخت",
        "action_wait": "تجویز کردہ اقدام: واضح سگنل کا انتظار",
        "bullish_lbl": "تیزی",
        "neutral_lbl": "غیر جانبدار",
        "bearish_lbl": "مندی",
        "very_bearish": "بہت مندی",
        "average_lbl": "اوسط",
        "very_bullish": "بہت تیزی",
        "article_analysis": "📰 ہر مضمون کا تجزیہ",
        "session_score": "سیشن اسکور",
        "high_score_lbl": "سب سے زیادہ اسکور",
        "start_game": "گیم شروع کریں",
        "amazing_10": "شاندار! 10 سونے کے سکے!",
        "game_over": "گیم ختم ☽",
        "gold_collected": "اکٹھا کیا سونا",
        "play_again": "دوبارہ کھیلیں",
        "restart_lbl": "دوبارہ شروع",
        "calc_pos_sub": "اپنے خطرے کی برداشت کے مطابق صحیح پوزیشن کا حجم معلوم کریں",
        "tomorrow_lbl": "کل",
        "days_lbl": " دن میں",
        "neutral_sig": "غیر جانبدار",
        "stop_loss_lbl": "اسٹاپ لاس",
        "news_sources": "ہر 15 منٹ میں تازہ · ذرائع: Reuters · Kitco · FXStreet · MarketWatch",
        "game_instructions": "⬆ SPACE یا کلک کریں · سونے کے سکے اکٹھے کریں · بہترین اسکور کریں!",
        "update_hs": "🏆 اعلیٰ اسکور اپ ڈیٹ",
        "feat_info": "اشارے کی معلومات · تاریخ · تعلقات · سگنل",
        "history_lbl": "📖 تاریخ",
        "relation_gold": "🔗 سونے سے تعلق",
        "closes_in": "بند ہوتا ہے",
        "opens_in": "کھلتا ہے",
        "neutral_lc": "غیر جانبدار",
        "add_new_alert": "نیا الرٹ شامل کریں",
        "target_price": "ہدف قیمت (USD/oz)",
        "direction_lbl": "سمت",
        "alert_label": "الرٹ کا عنوان",
        "why_level": "یہ سطح کیوں اہم ہے؟",
        "save_alert": "الرٹ محفوظ کریں",
        "alert_saved": "🔔 الرٹ محفوظ ہو گیا!",
        "alert_triggered_lbl": "الرٹ فعال ہو گیا!",
        "current_lbl": "موجودہ",
        "no_alerts_msg": "کوئی فعال الرٹ نہیں — اوپر ہدف قیمت شامل کریں",
        "clear_triggered": "فعال شدہ صاف کریں",
        "alert_at": "الرٹ بقیمت",
        "distance_lbl": "فاصلہ",
        "nav_demo": "🎯  ڈیمو ٹریڈنگ",
        "nav_savings": "🪙  گولڈ بچت پلان",
        "nav_report": "📋  ہفتہ وار رپورٹ",
        "nav_widget": "🔌  ایمبیڈ وجٹ",
        "nav_cb": "🏦  مرکزی بینک ذخائر",
        "demo_title": "ڈیمو ٹریڈنگ",
        "demo_sub": "مجازی رقم سے تجارت کریں · کوئی حقیقی خطرہ نہیں",
        "demo_balance": "ڈیمو بیلنس",
        "demo_buy": "سونا خریدیں",
        "demo_sell": "سونا بیچیں",
        "demo_reset": "اکاؤنٹ ری سیٹ کریں",
        "demo_pnl": "نفع / نقصان",
        "demo_holdings": "ڈیمو پورٹ فولیو",
        "demo_trades": "ڈیمو تجارتی لاگ",
        "demo_note": "💡 یہ ڈیمو اکاؤنٹ ہے — کوئی حقیقی رقم استعمال نہیں ہوتی",
        "demo_qty": "مقدار (گرام)",
        "demo_cleared": "ڈیمو اکاؤنٹ ری سیٹ ہو گیا",
        "savings_title": "گولڈ بچت پلان",
        "savings_sub": "ہر ماہ سونے میں بچت کریں · افراطِ زر سے تحفظ",
        "savings_monthly": "ماہانہ رقم",
        "savings_since": "شروع کی تاریخ",
        "savings_curr": "کرنسی",
        "savings_add": "پلان شامل کریں",
        "savings_total": "کل بچت",
        "savings_gold": "جمع شدہ سونا",
        "savings_value": "موجودہ قیمت",
        "savings_gain": "نقد بچت کے مقابلے فائدہ",
        "savings_vs": "موازنہ: سونا بمقابلہ نقد بچت",
        "savings_note": "💡 سونے میں بچت کرنسی کی قدر میں کمی سے بچاتی ہے",
        "savings_plan": "میرا بچت پلان",
        "savings_delete": "پلان حذف کریں",
        "report_title": "ہفتہ وار رپورٹ",
        "report_sub": "سونے کی مارکیٹ کا خلاصہ · خودکار تیار",
        "report_gen": "رپورٹ بنائیں",
        "report_dl": "PDF ڈاؤنلوڈ",
        "report_week": "ہفتے کی رپورٹ",
        "report_perf": "ہفتہ وار کارکردگی",
        "report_outlook": "اگلے ہفتے کا جائزہ",
        "report_events": "آنے والے اقتصادی واقعات",
        "report_signals": "سگنل خلاصہ",
        "widget_title": "ایمبیڈ وجٹ",
        "widget_sub": "اپنی ویب سائٹ پر ایک لائن سے لائیو سونے کی قیمت شامل کریں",
        "widget_copy": "کوڈ کاپی کریں",
        "widget_preview": "وجٹ پریویو",
        "widget_style": "انداز",
        "widget_curr2": "کرنسی",
        "widget_copied": "✅ کاپی ہو گیا!",
        "widget_instruct": "یہ کوڈ کاپی کریں اور اپنی ویب سائٹ میں پیسٹ کریں",
        "cb_title": "مرکزی بینک ذخائر",
        "cb_sub": "عالمی سونے کے ذخائر · WGC 2025 ڈیٹا",
        "cb_arab": "عرب ممالک",
        "cb_world": "دنیا کے سب سے بڑے ذخائر",
        "cb_rank": "درجہ",
        "cb_country": "ملک",
        "cb_tonnes": "ٹن",
        "cb_pct": "ذخائر کا %",
        "cb_trend": "رجحان",
        "cb_insight": "تجزیہ",
    },
}

# ═══════════════════════════════════════════════════════════════════════════════
# THEME DEFINITIONS  — Islamic & Arab is the default
# ═══════════════════════════════════════════════════════════════════════════════
THEMES = {
    "الحضارة الإسلامية ☽": {
        "bg":"#050408","bg2":"#080610","card":"#0D0A18","card2":"#110E20",
        "border":"#251540","border2":"#321C55",
        "gold":"#D4A017","gold_hi":"#F5C842","gold_pale":"#FAE5A0","gold_dark":"#7A5A00",
        "gold_glow":"rgba(212,160,23,0.27)","text":"#F0E8D5","muted":"#806050","dim":"#4A3828",
        "green":"#5CC86A","red":"#D9534F","blue":"#7DAACC","accent":"#B8860B",
        "brand":"☽","font_h":"Amiri","font_b":"Amiri","font_m":"JetBrains Mono",
        "desc":"الحضارة الإسلامية والعربية",
        "arabesque":"rgba(212,160,23,0.06)",
    },
    "العملة الذهبية القديمة ⬡": {
        "bg":"#080807","bg2":"#0D0C0A","card":"#111109","card2":"#161410",
        "border":"#2C2510","border2":"#3A3018",
        "gold":"#C9960C","gold_hi":"#F2C94C","gold_pale":"#F5DFA0","gold_dark":"#7A5A04",
        "gold_glow":"rgba(201,150,12,0.27)","text":"#EDE8D8","muted":"#7A7060","dim":"#4A4535",
        "green":"#52B788","red":"#E05C5C","blue":"#6EA8C8","accent":"#C9960C",
        "brand":"⬡","font_h":"Cinzel","font_b":"Cormorant Garamond","font_m":"JetBrains Mono",
        "desc":"العملات الذهبية القديمة",
        "arabesque":"rgba(201,150,12,0.04)",
    },
    "قاعة التداول ◈": {
        "bg":"#050A0F","bg2":"#080F16","card":"#0C1520","card2":"#101C28",
        "border":"#162030","border2":"#1E2E40",
        "gold":"#00C9A7","gold_hi":"#00FFD4","gold_pale":"#A0F0E0","gold_dark":"#007A66",
        "gold_glow":"rgba(0,201,167,0.27)","text":"#D0ECE8","muted":"#507060","dim":"#304540",
        "green":"#39D98A","red":"#FF4D6D","blue":"#4DA6FF","accent":"#F2C94C",
        "brand":"◈","font_h":"Share Tech Mono","font_b":"IBM Plex Sans","font_m":"Share Tech Mono",
        "desc":"قاعة التداول / بلومبرغ",
        "arabesque":"rgba(0,201,167,0.04)",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# LOGO SVGs — one per theme, matching the uploaded brand image
# ─────────────────────────────────────────────────────────────────────────────
def get_logo_svg(theme_key, width=180):
    """Return inline SVG logo matching the theme brand image."""

    if "الحضارة الإسلامية" in theme_key:
        # ── Islamic Logo v3 — precisely matching the new uploaded image:
        #   · Purple-violet-to-gold gradient mosque (richer purples)
        #   · Very tall slender minarets with long pointed gold spires
        #   · Large bright purple dome dominating the center
        #   · Gold crescent moon floating above
        #   · Dark shield/badge with angular pentagon outline in gold
        #   · Dark starry ground layer with sparkle dots
        #   · Bold gold diagonal arrow across bottom
        #   · MANSA in wide-spaced gold-gradient bold text
        return f"""<svg width="{width}" height="{int(width*0.85)}" viewBox="0 0 320 272" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <!-- Dark purple background gradient -->
    <linearGradient id="g_bg" x1="0" y1="0" x2="0.6" y2="1">
      <stop offset="0%" stop-color="#1E0840"/>
      <stop offset="100%" stop-color="#07030F"/>
    </linearGradient>
    <!-- Mosque body: deep purple-blue like the image -->
    <linearGradient id="g_body" x1="0" y1="0" x2="0.4" y2="1">
      <stop offset="0%" stop-color="#8B35C8"/>
      <stop offset="55%" stop-color="#6A1FA0"/>
      <stop offset="100%" stop-color="#4A0E78"/>
    </linearGradient>
    <!-- Main dome: bright purple top, deep bottom -->
    <linearGradient id="g_dome" x1="0.2" y1="0" x2="0.8" y2="1">
      <stop offset="0%" stop-color="#C060FF"/>
      <stop offset="35%" stop-color="#9B35D8"/>
      <stop offset="100%" stop-color="#5010A0"/>
    </linearGradient>
    <!-- Dome soft highlight -->
    <radialGradient id="g_dome_hl" cx="38%" cy="28%" r="50%">
      <stop offset="0%" stop-color="#E0A8FF" stop-opacity="0.55"/>
      <stop offset="100%" stop-color="#9B35D8" stop-opacity="0"/>
    </radialGradient>
    <!-- Purple glow behind mosque -->
    <radialGradient id="g_glow" cx="50%" cy="55%" r="50%">
      <stop offset="0%" stop-color="#8B35C8" stop-opacity="0.45"/>
      <stop offset="100%" stop-color="#4A0E78" stop-opacity="0"/>
    </radialGradient>
    <!-- Gold text gradient: yellow-gold left to darker gold right -->
    <linearGradient id="g_text" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#FFE050"/>
      <stop offset="40%" stop-color="#F5C830"/>
      <stop offset="100%" stop-color="#C8920A"/>
    </linearGradient>
    <!-- Arrow gradient -->
    <linearGradient id="g_arrow" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#B87A08"/>
      <stop offset="50%" stop-color="#F5C830"/>
      <stop offset="100%" stop-color="#FFE050"/>
    </linearGradient>
    <!-- Shield outer gradient (subtle) -->
    <linearGradient id="g_shield_bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#2A0860" stop-opacity="0.9"/>
      <stop offset="100%" stop-color="#08030E" stop-opacity="0.95"/>
    </linearGradient>
  </defs>

  <!-- ═══ SHIELD / BADGE SHAPE ═══ -->
  <!-- Outer gold border — angular pentagon matching the image -->
  <path d="M160 6 L298 46 L298 148 Q298 222 160 268 Q22 222 22 148 L22 46 Z"
        fill="none" stroke="#C8920A" stroke-width="3"/>
  <!-- Second inner gold line — double border like the image -->
  <path d="M160 14 L290 51 L290 148 Q290 214 160 260 Q30 214 30 148 L30 51 Z"
        fill="url(#g_shield_bg)" stroke="#F5C830" stroke-width="1" stroke-opacity="0.4"/>

  <!-- ═══ BACKGROUND GLOW ═══ -->
  <ellipse cx="160" cy="150" rx="115" ry="105" fill="url(#g_glow)"/>

  <!-- ═══ CITY SILHOUETTE (dark buildings in background) ═══ -->
  <rect x="36"  y="168" width="16" height="52" fill="#180630" opacity="0.8"/>
  <rect x="54"  y="176" width="12" height="44" fill="#180630" opacity="0.65"/>
  <rect x="67"  y="160" width="14" height="60" fill="#180630" opacity="0.55"/>
  <rect x="238" y="160" width="14" height="60" fill="#180630" opacity="0.55"/>
  <rect x="253" y="176" width="12" height="44" fill="#180630" opacity="0.65"/>
  <rect x="266" y="168" width="16" height="52" fill="#180630" opacity="0.8"/>

  <!-- ═══ LEFT TALL MINARET (slender, very tall) ═══ -->
  <!-- Main shaft -->
  <rect x="72" y="140" width="20" height="88" rx="2" fill="url(#g_body)"/>
  <!-- Upper shaft (narrower) -->
  <rect x="75" y="110" width="14" height="34" rx="1" fill="url(#g_body)"/>
  <!-- Balcony 1 (wider band) -->
  <rect x="67" y="155" width="30" height="6" rx="2" fill="#C8920A"/>
  <!-- Balcony 2 -->
  <rect x="70" y="123" width="24" height="4" rx="1" fill="#C8920A" opacity="0.85"/>
  <!-- Spire (long, pointed, gold) -->
  <polygon points="82,76 90,110 74,110" fill="#C8920A"/>
  <!-- Spire tip finial -->
  <circle cx="82" cy="73" r="4.5" fill="#FFE050"/>
  <line x1="82" y1="73" x2="82" y2="64" stroke="#FFE050" stroke-width="1.5"/>
  <circle cx="82" cy="62" r="2" fill="#FFE050"/>
  <!-- Arch windows -->
  <path d="M79 148 Q79 140 82 138 Q85 140 85 148 Z" fill="#F5C830" opacity="0.45"/>
  <path d="M79 170 Q79 162 82 160 Q85 162 85 170 Z" fill="#F5C830" opacity="0.3"/>

  <!-- ═══ RIGHT TALL MINARET ═══ -->
  <rect x="228" y="140" width="20" height="88" rx="2" fill="url(#g_body)"/>
  <rect x="231" y="110" width="14" height="34" rx="1" fill="url(#g_body)"/>
  <rect x="223" y="155" width="30" height="6" rx="2" fill="#C8920A"/>
  <rect x="226" y="123" width="24" height="4" rx="1" fill="#C8920A" opacity="0.85"/>
  <polygon points="238,76 246,110 230,110" fill="#C8920A"/>
  <circle cx="238" cy="73" r="4.5" fill="#FFE050"/>
  <line x1="238" y1="73" x2="238" y2="64" stroke="#FFE050" stroke-width="1.5"/>
  <circle cx="238" cy="62" r="2" fill="#FFE050"/>
  <path d="M235 148 Q235 140 238 138 Q241 140 241 148 Z" fill="#F5C830" opacity="0.45"/>
  <path d="M235 170 Q235 162 238 160 Q241 162 241 170 Z" fill="#F5C830" opacity="0.3"/>

  <!-- ═══ INNER SIDE MINARETS (smaller pair) ═══ -->
  <!-- Left inner -->
  <rect x="114" y="163" width="13" height="62" rx="1" fill="url(#g_body)" opacity="0.9"/>
  <rect x="111" y="174" width="19" height="3.5" rx="1" fill="#C8920A" opacity="0.75"/>
  <polygon points="120,146 126,163 114,163" fill="#C8920A"/>
  <circle cx="120" cy="144" r="3" fill="#FFE050"/>

  <!-- Right inner -->
  <rect x="193" y="163" width="13" height="62" rx="1" fill="url(#g_body)" opacity="0.9"/>
  <rect x="190" y="174" width="19" height="3.5" rx="1" fill="#C8920A" opacity="0.75"/>
  <polygon points="199,146 205,163 193,163" fill="#C8920A"/>
  <circle cx="199" cy="144" r="3" fill="#FFE050"/>

  <!-- ═══ MOSQUE BODY ═══ -->
  <rect x="112" y="188" width="96" height="38" rx="2" fill="url(#g_body)"/>
  <!-- Arch windows (3) -->
  <path d="M124 226 Q124 212 131 209 Q138 212 138 226 Z" fill="#F5C830" opacity="0.4"/>
  <path d="M150 226 Q150 212 157 209 Q164 212 164 226 Z" fill="#F5C830" opacity="0.4"/>
  <path d="M176 226 Q176 212 183 209 Q190 212 190 226 Z" fill="#F5C830" opacity="0.4"/>
  <!-- Body collar -->
  <rect x="108" y="183" width="104" height="9" rx="2" fill="url(#g_body)"/>

  <!-- ═══ SIDE SMALL DOMES ═══ -->
  <path d="M112 186 Q112 165 126 161 Q140 165 140 186 Z" fill="url(#g_body)" opacity="0.88"/>
  <path d="M180 186 Q180 165 194 161 Q208 165 208 186 Z" fill="url(#g_body)" opacity="0.88"/>

  <!-- ═══ MAIN CENTER DOME (large, bright purple) ═══ -->
  <!-- Dome base drum -->
  <rect x="125" y="181" width="70" height="10" rx="3" fill="url(#g_body)"/>
  <!-- Main dome arch -->
  <path d="M112 188 Q112 122 160 116 Q208 122 208 188 Z" fill="url(#g_dome)"/>
  <!-- Dome highlight (no filter — pure SVG) -->
  <path d="M112 188 Q112 122 160 116 Q208 122 208 188 Z" fill="url(#g_dome_hl)"/>
  <!-- Dome sheen line -->
  <path d="M130 162 Q127 136 160 126 Q182 133 184 162"
        fill="none" stroke="#E8B8FF" stroke-width="1.8" opacity="0.45" stroke-linecap="round"/>
  <!-- Finial pole -->
  <line x1="160" y1="116" x2="160" y2="99" stroke="#C8920A" stroke-width="2.5"/>
  <circle cx="160" cy="96" r="4.5" fill="#FFE050"/>

  <!-- ═══ CRESCENT MOON ═══ -->
  <!-- Large gold crescent — outer circle minus offset inner circle -->
  <circle cx="160" cy="70" r="18" fill="#F5C830"/>
  <circle cx="168" cy="65" r="15" fill="#07030F"/>
  <!-- Small 5-point star beside crescent -->
  <g transform="translate(184,60)">
    <polygon points="0,-7 1.7,-2.2 6.7,-2.2 2.8,1 4.2,6 0,3.5 -4.2,6 -2.8,1 -6.7,-2.2 -1.7,-2.2"
             fill="#F5C830" opacity="0.95"/>
  </g>

  <!-- ═══ SCATTERED STARS ═══ -->
  <circle cx="46"  cy="82"  r="2"   fill="#F5C830" opacity="0.9"/>
  <circle cx="274" cy="82"  r="2"   fill="#F5C830" opacity="0.9"/>
  <circle cx="38"  cy="110" r="1.5" fill="#F5C830" opacity="0.7"/>
  <circle cx="282" cy="110" r="1.5" fill="#F5C830" opacity="0.7"/>
  <circle cx="55"  cy="132" r="1.2" fill="#C8920A" opacity="0.8"/>
  <circle cx="265" cy="132" r="1.2" fill="#C8920A" opacity="0.8"/>
  <!-- Tiny sparkle dots on ground area -->
  <circle cx="90"  cy="230" r="1"   fill="#F5C830" opacity="0.5"/>
  <circle cx="130" cy="240" r="1"   fill="#F5C830" opacity="0.4"/>
  <circle cx="160" cy="245" r="1.2" fill="#F5C830" opacity="0.6"/>
  <circle cx="195" cy="240" r="1"   fill="#F5C830" opacity="0.4"/>
  <circle cx="230" cy="230" r="1"   fill="#F5C830" opacity="0.5"/>

  <!-- ═══ GROUND STEPS ═══ -->
  <rect x="94"  y="226" width="132" height="6"  rx="2" fill="#C8920A" opacity="0.75"/>
  <rect x="80"  y="232" width="160" height="5"  rx="2" fill="#C8920A" opacity="0.48"/>
  <rect x="64"  y="237" width="192" height="4"  rx="2" fill="#C8920A" opacity="0.25"/>

  <!-- ═══ UPWARD ARROW (bold, gold, diagonal) ═══ -->
  <line x1="72" y1="258" x2="235" y2="240"
        stroke="url(#g_arrow)" stroke-width="3.5" stroke-linecap="round"/>
  <polygon points="235,240 219,231 224,244" fill="#FFE050"/>
  <!-- Arrow sparkle accents -->
  <circle cx="105" cy="254" r="2.2" fill="#F5C830" opacity="0.65"/>
  <circle cx="150" cy="250" r="2.2" fill="#F5C830" opacity="0.65"/>
  <circle cx="195" cy="246" r="2.2" fill="#F5C830" opacity="0.65"/>

  <!-- ═══ MANSA TEXT (bold, wide, gold gradient) ═══ -->
  <text x="160" y="270" text-anchor="middle"
        font-family="Georgia,'Times New Roman',serif"
        font-size="30" font-weight="900" letter-spacing="7"
        fill="url(#g_text)">MANSA</text>
</svg>"""

    elif "العملة الذهبية" in theme_key:
        # Logo 2: Bar chart + upward curve arrow + gold text (middle logo from image)
        return f"""<svg width="{width}" height="{int(width*0.65)}" viewBox="0 0 180 117" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="gBar1" x1="0%" y1="100%" x2="0%" y2="0%">
      <stop offset="0%" style="stop-color:#E05C5C"/>
      <stop offset="100%" style="stop-color:#FF8C42"/>
    </linearGradient>
    <linearGradient id="gBar2" x1="0%" y1="100%" x2="0%" y2="0%">
      <stop offset="0%" style="stop-color:#FF8C42"/>
      <stop offset="100%" style="stop-color:#F5C842"/>
    </linearGradient>
    <linearGradient id="gBar3" x1="0%" y1="100%" x2="0%" y2="0%">
      <stop offset="0%" style="stop-color:#52B788"/>
      <stop offset="100%" style="stop-color:#00C9A7"/>
    </linearGradient>
    <linearGradient id="gBar4" x1="0%" y1="100%" x2="0%" y2="0%">
      <stop offset="0%" style="stop-color:#52B788"/>
      <stop offset="100%" style="stop-color:#39D98A"/>
    </linearGradient>
    <linearGradient id="gArrow" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" style="stop-color:#6EA8C8"/>
      <stop offset="100%" style="stop-color:#00C9A7"/>
    </linearGradient>
  </defs>
  <!-- Bars -->
  <rect x="28" y="70" width="16" height="22" rx="2" fill="url(#gBar1)"/>
  <rect x="50" y="56" width="16" height="36" rx="2" fill="url(#gBar2)"/>
  <rect x="72" y="44" width="16" height="48" rx="2" fill="url(#gBar3)"/>
  <rect x="94" y="30" width="16" height="62" rx="2" fill="url(#gBar3)"/>
  <rect x="116" y="18" width="16" height="74" rx="2" fill="url(#gBar4)"/>
  <!-- Curve arrow -->
  <path d="M30 80 Q70 40 148 16" fill="none" stroke="url(#gArrow)" stroke-width="3.5" stroke-linecap="round"/>
  <polygon points="148,16 138,22 144,30" fill="#00C9A7"/>
  <!-- MANSA text -->
  <text x="90" y="105" text-anchor="middle" font-family="serif" font-size="20"
        font-weight="900" letter-spacing="5" fill="#F5DFA0">MANSA</text>
  <!-- SMART TRADING subtext -->
  <text x="90" y="115" text-anchor="middle" font-family="sans-serif" font-size="7"
        letter-spacing="3" fill="#C9960C">SMART TRADING</text>
</svg>"""

    else:
        # Logo 3: Rainbow circle + bar chart + arrow (right logo from image)
        return f"""<svg width="{width}" height="{int(width*0.7)}" viewBox="0 0 180 126" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="gRainbow" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" style="stop-color:#E05C5C"/>
      <stop offset="25%" style="stop-color:#F5C842"/>
      <stop offset="50%" style="stop-color:#39D98A"/>
      <stop offset="75%" style="stop-color:#4DA6FF"/>
      <stop offset="100%" style="stop-color:#9B59B6"/>
    </linearGradient>
    <linearGradient id="gB1" x1="0%" y1="100%" x2="0%" y2="0%">
      <stop offset="0%" style="stop-color:#E05C5C"/><stop offset="100%" style="stop-color:#FF8C42"/>
    </linearGradient>
    <linearGradient id="gB2" x1="0%" y1="100%" x2="0%" y2="0%">
      <stop offset="0%" style="stop-color:#F5C842"/><stop offset="100%" style="stop-color:#39D98A"/>
    </linearGradient>
    <linearGradient id="gB3" x1="0%" y1="100%" x2="0%" y2="0%">
      <stop offset="0%" style="stop-color:#39D98A"/><stop offset="100%" style="stop-color:#4DA6FF"/>
    </linearGradient>
  </defs>
  <!-- Rainbow ring -->
  <circle cx="90" cy="60" r="52" fill="none" stroke="url(#gRainbow)" stroke-width="7"/>
  <!-- Dark fill -->
  <circle cx="90" cy="60" r="44" fill="#060A10"/>
  <!-- Bars inside -->
  <rect x="60" y="52" width="9" height="22" rx="1.5" fill="url(#gB1)"/>
  <rect x="73" y="44" width="9" height="30" rx="1.5" fill="url(#gB2)"/>
  <rect x="86" y="36" width="9" height="38" rx="1.5" fill="url(#gB3)"/>
  <rect x="99" y="28" width="9" height="46" rx="1.5" fill="url(#gB3)"/>
  <!-- Arrow inside -->
  <path d="M62 60 Q90 30 122 20" fill="none" stroke="#4DA6FF" stroke-width="2.5" stroke-linecap="round"/>
  <polygon points="122,20 114,24 118,32" fill="#4DA6FF"/>
  <!-- MANSA text inside circle -->
  <text x="90" y="85" text-anchor="middle" font-family="sans-serif" font-size="14"
        font-weight="900" letter-spacing="3" fill="white">MANSA</text>
  <!-- Bottom text -->
  <text x="90" y="118" text-anchor="middle" font-family="sans-serif" font-size="8"
        letter-spacing="2" fill="#507060">GOLD INTELLIGENCE</text>
</svg>"""

# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════
UNITS = {
    "Troy Ounce (oz t)":      {"factor": 1,            "symbol": "oz t"},
    "Gram (g)":               {"factor": 1/31.1035,    "symbol": "g"},
    "Kilogram (kg)":          {"factor": 1/0.0311035,  "symbol": "kg"},
    "Tola (11.66 g)":         {"factor": 1/2.6667,     "symbol": "tola"},
    "Baht Thailand (15.2 g)": {"factor": 1/2.04545,    "symbol": "baht"},
    "Pennyweight (dwt)":      {"factor": 20,            "symbol": "dwt"},
    "Grain":                  {"factor": 480,           "symbol": "gr"},
}

PURITIES = {
    "24K — 999.9":  {"mult":1.0000,"karat":24,"fine":"999.9","label":"24K"},
    "22K — 916":    {"mult":0.9167,"karat":22,"fine":"916",  "label":"22K"},
    "21K — 875":    {"mult":0.8750,"karat":21,"fine":"875",  "label":"21K"},
    "18K — 750":    {"mult":0.7500,"karat":18,"fine":"750",  "label":"18K"},
    "14K — 585":    {"mult":0.5833,"karat":14,"fine":"585",  "label":"14K"},
    "10K — 417":    {"mult":0.4167,"karat":10,"fine":"417",  "label":"10K"},
    "9K  — 375":    {"mult":0.3750,"karat": 9,"fine":"375",  "label":"9K"},
}

MARKETS = {
    "Jordan (JOD)":      {"flag":"🇯🇴","currency":"JOD","fx_ticker":"USDJOD=X","fx_approx":0.709,  "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"سوق عمّان للذهب",        "note_en":"Amman Gold Market",         "fx_inverse":False},
    "Saudi Arabia (SAR)":{"flag":"🇸🇦","currency":"SAR","fx_ticker":"USDSAR=X","fx_approx":3.75,   "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"سوق الذهب بالرياض",      "note_en":"Riyadh Gold Market",         "fx_inverse":False},
    "UAE (AED)":         {"flag":"🇦🇪","currency":"AED","fx_ticker":"USDAED=X","fx_approx":3.6725, "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"سوق دبي للذهب",          "note_en":"Dubai Gold Souk",           "fx_inverse":False},
    "Egypt (EGP)":       {"flag":"🇪🇬","currency":"EGP","fx_ticker":"USDEGP=X","fx_approx":50.9,   "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"سوق القاهرة",            "note_en":"Cairo Gold Market",          "fx_inverse":False},
    "Kuwait (KWD)":      {"flag":"🇰🇼","currency":"KWD","fx_ticker":"USDKWD=X","fx_approx":0.307,  "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"سوق الكويت للذهب",       "note_en":"Kuwait Gold Market",         "fx_inverse":False},
    "Qatar (QAR)":       {"flag":"🇶🇦","currency":"QAR","fx_ticker":"USDQAR=X","fx_approx":3.64,   "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"سوق الدوحة",             "note_en":"Doha Gold Market",           "fx_inverse":False},
    "Bahrain (BHD)":     {"flag":"🇧🇭","currency":"BHD","fx_ticker":"USDBHD=X","fx_approx":0.376,  "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"سوق المنامة",            "note_en":"Manama Gold Market",         "fx_inverse":False},
    "Oman (OMR)":        {"flag":"🇴🇲","currency":"OMR","fx_ticker":"USDOMR=X","fx_approx":0.385,  "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"سوق مسقط",               "note_en":"Muscat Gold Market",         "fx_inverse":False},
    "Iraq (IQD)":        {"flag":"🇮🇶","currency":"IQD","fx_ticker":"USDIQD=X","fx_approx":1310.0, "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"سوق بغداد",              "note_en":"Baghdad Gold Market",        "fx_inverse":False},
    "Turkey (TRY)":      {"flag":"🇹🇷","currency":"TRY","fx_ticker":"USDTRY=X","fx_approx":38.0,   "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"البازار الكبير - إسطنبول","note_en":"Grand Bazaar - Istanbul",    "fx_inverse":False},
    "USA (USD)":         {"flag":"🇺🇸","currency":"USD","fx_ticker":None,      "fx_approx":1.0,    "unit_label":"troy oz","unit_factor_from_oz":1.0,       "note":"COMEX Spot",             "note_en":"COMEX Spot",                "fx_inverse":False},
    "UK (GBP)":          {"flag":"🇬🇧","currency":"GBP","fx_ticker":"GBPUSD=X","fx_approx":1.27,   "unit_label":"troy oz","unit_factor_from_oz":1.0,       "note":"London Bullion Market",  "note_en":"London Bullion Market",     "fx_inverse":True},
    "EU (EUR)":          {"flag":"🇪🇺","currency":"EUR","fx_ticker":"EURUSD=X","fx_approx":1.08,   "unit_label":"troy oz","unit_factor_from_oz":1.0,       "note":"Frankfurt / Paris",      "note_en":"Frankfurt / Paris",         "fx_inverse":True},
    "India (INR)":       {"flag":"🇮🇳","currency":"INR","fx_ticker":"USDINR=X","fx_approx":84.5,   "unit_label":"10g",    "unit_factor_from_oz":10/31.1035,"note":"MCX Mumbai",             "note_en":"MCX Mumbai",                "fx_inverse":False},
    "China (CNY)":       {"flag":"🇨🇳","currency":"CNY","fx_ticker":"USDCNY=X","fx_approx":7.27,   "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"SGE Shanghai",           "note_en":"SGE Shanghai",              "fx_inverse":False},
    "Lebanon (USD)":     {"flag":"🇱🇧","currency":"USD","fx_ticker":None,      "fx_approx":1.0,    "unit_label":"gram",   "unit_factor_from_oz":1/31.1035,"note":"بيروت (USD)",            "note_en":"Beirut (USD)",              "fx_inverse":False},
}

STOCK_OPTIONS = {
    "S&P 500":"^GSPC","NASDAQ":"^IXIC","Dow Jones":"^DJI",
    "Apple":"AAPL","Microsoft":"MSFT","Amazon":"AMZN","Google":"GOOGL",
    "Tesla":"TSLA","NVIDIA":"NVDA","Meta":"META",
    "Aramco":"2222.SR","Bitcoin":"BTC-USD","Ethereum":"ETH-USD",
}

# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS  — all tuneable parameters in one place
# ═══════════════════════════════════════════════════════════════════════════════

#: Directory containing serialised ML model files (produced by train_models.py)
MODELS_DIR: str = "models"

#: LSTM input sequence length (number of timesteps)
TIME_STEP: int = 10

#: Live-price cache TTL — slightly under 60 s so cache rarely serves stale zeros
CACHE_TTL_PRICES: int = 55

#: General history/analytics cache TTL
CACHE_TTL_HISTORY: int = 300

#: Google Drive download cache TTL (10 min — infrequent, large payload)
CACHE_TTL_DRIVE: int = 600

#: Score/sentiment analytics cache TTL (15 min)
CACHE_TTL_SCORE: int = 900

#: Auto-refresh countdown (seconds)
REFRESH_INTERVAL: int = 60

MODEL_FILES = {
    "Linear Regression": ("model1_lr.pkl",     "sklearn"),
    "Random Forest":     ("model2_rf.pkl",      "sklearn"),
    "Gradient Boosting": ("model3_gb.pkl",      "sklearn"),
    "XGBoost":           ("model4_xgb.pkl",     "sklearn"),
    "LSTM":              ("model5_lstm.keras",  "keras"),
    "Prophet":           ("model6_prophet.pkl", "prophet"),
}
FEATURE_COLS = [
    "SPX_Close","CPI","EFFR","USD_Index","Oil_Price","Silver_Price",
    "Real_Interest_Rate","VIX","US10Y_Yield",
    "Gold_VIX_Ratio","Gold_US10Y_Ratio","Gold_Oil_Ratio","Gold_Silver_Ratio",
    "Gold_SPX_Ratio","Gold_DXY_Ratio","Gold_CPI_Ratio","Gold_EFFR_Ratio",
    "Gold_RealRate_Ratio",
]

# ═══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ═══════════════════════════════════════════════════════════════════════════════
DEFAULTS = {
    "theme":             list(THEMES.keys())[0],   # Islamic & Arab default
    "lang":              "العربية 🇸🇦",
    "unit":              "Gram (g)",
    "purity":            "21K — 875",
    "primary_mkt":       "Jordan (JOD)",
    "active_mkts":       ["Jordan (JOD)","Saudi Arabia (SAR)","UAE (AED)","Egypt (EGP)",
                          "Kuwait (KWD)","Qatar (QAR)","Bahrain (BHD)","Turkey (TRY)",
                          "USA (USD)","UK (GBP)","EU (EUR)","India (INR)"],
    "period":            "1y",
    "auto_refresh":      True,   # ON by default — JS handles refresh without sleep loop
    "show_purity_table": True,
    "active_stocks":     ["S&P 500","Bitcoin","NVIDIA","Aramco"],
    "nav":               "dashboard",
    "advisor_profile":   None,
    # Portfolio tracker
    "portfolio_entries": [],      # list of {qty, unit, buy_price, currency, date, label}
    # Calculator
    "calc_history":      [],
    # Price alerts
    "price_alerts":      [],   # [{id, price, direction, label, triggered}]
    # Trade journal
    "trade_journal":     [],   # [{id, date, direction, entry, exit, qty, unit, pnl, note, ai_rec}]
    # User profile
    "user_name":         "",
    "user_risk":         "Medium",
    # Demo trading account
    "demo_balance":      10000.0,    # virtual USD starting balance
    "demo_holdings_g":   0.0,        # virtual gold in grams
    "demo_trades":       [],         # [{id, type, qty_g, price_usd, ts, pnl}]
    "demo_total_bought": 0.0,        # cumulative cost basis
    # Gold savings plans
    "savings_plans":     [],         # [{id, monthly, currency, start, label}]
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ═══════════════════════════════════════════════════════════════════════════════
# SUPABASE PERSISTENCE LAYER
# ───────────────────────────────────────────────────────────────────────────────
# Set these in .streamlit/secrets.toml to enable cross-session persistence:
#
#   [secrets]
#   SUPABASE_URL  = "https://xxxx.supabase.co"
#   SUPABASE_KEY  = "eyJ..."   # anon/public key
#
# Required Supabase table (run once in the SQL Editor):
#
#   create table if not exists mansa_user_data (
#     user_id      text primary key,
#     portfolio    jsonb default '[]'::jsonb,
#     alerts       jsonb default '[]'::jsonb,
#     journal      jsonb default '[]'::jsonb,
#     profile      jsonb default '{}'::jsonb,
#     updated_at   timestamptz default now()
#   );
#   alter table mansa_user_data enable row level security;
#   create policy "Users can manage own data"
#     on mansa_user_data for all
#     using  (user_id = current_user)
#     with check (user_id = current_user);
#
# Without Supabase credentials everything works exactly as before — all data
# lives in session_state only (lost on browser close).
# ═══════════════════════════════════════════════════════════════════════════════

def _get_sb_config() -> tuple:
    """Return (supabase_url, supabase_key) from secrets or env vars, or (None, None)."""
    try:
        url = st.secrets["SUPABASE_URL"]
        key = st.secrets["SUPABASE_KEY"]
        if url and key:
            return url, key
    except Exception:
        # st.secrets raises KeyError when the key is absent — not an error
        _log.debug("SUPABASE_URL/KEY not in secrets, trying env vars")
    url = os.environ.get("SUPABASE_URL", "")
    key = os.environ.get("SUPABASE_KEY", "")
    return (url, key) if (url and key) else (None, None)


def _sb_user_id() -> str:
    """Return a stable anonymous user ID stored in session_state.

    Uses the Streamlit session ID when available, otherwise generates a
    random UUID on first call and persists it for the session lifetime.
    """
    if "sb_user_id" not in st.session_state:
        import hashlib, random
        # Stable within a session; anonymous — no PII stored
        seed = str(random.getrandbits(128))
        st.session_state["sb_user_id"] = "mansa_" + hashlib.md5(seed.encode()).hexdigest()[:16]
    return st.session_state["sb_user_id"]


def _sb_load() -> None:
    """Load persisted user data from Supabase into session_state.

    Called once per session on first render.  Silently no-ops when
    Supabase credentials are not configured.
    """
    if st.session_state.get("_sb_loaded"):
        return
    st.session_state["_sb_loaded"] = True

    url, key = _get_sb_config()
    if not url:
        return  # No credentials — use session_state only

    user_id = _sb_user_id()
    try:
        import urllib.request as _sbr, json as _sbj
        endpoint = f"{url}/rest/v1/mansa_user_data?user_id=eq.{user_id}&select=*"
        req = _sbr.Request(
            endpoint,
            headers={
                "apikey":        key,
                "Authorization": f"Bearer {key}",
                "Content-Type":  "application/json",
            },
        )
        with _sbr.urlopen(req, timeout=8) as resp:
            rows = _sbj.loads(resp.read())

        if rows:
            row = rows[0]
            # Only overwrite if session_state is still at defaults (fresh session)
            if not st.session_state.get("portfolio_entries"):
                st.session_state["portfolio_entries"] = row.get("portfolio", [])
            if not st.session_state.get("price_alerts"):
                st.session_state["price_alerts"] = row.get("alerts", [])
            if not st.session_state.get("trade_journal"):
                st.session_state["trade_journal"] = row.get("journal", [])
            profile = row.get("profile", {})
            if profile.get("user_name") and not st.session_state.get("user_name"):
                st.session_state["user_name"] = profile["user_name"]
            if profile.get("user_risk"):
                st.session_state["user_risk"] = profile["user_risk"]
            _log.debug("Supabase: loaded user data for %s", user_id)
    except Exception:
        _log.warning("Supabase load failed — using session_state only", exc_info=True)


def _sb_save() -> None:
    """Upsert current session_state data to Supabase.

    Called automatically after any mutation to portfolio, alerts or journal.
    Silently no-ops when Supabase credentials are not configured.
    """
    url, key = _get_sb_config()
    if not url:
        return

    user_id = _sb_user_id()
    payload = {
        "user_id":    user_id,
        "portfolio":  st.session_state.get("portfolio_entries", []),
        "alerts":     st.session_state.get("price_alerts", []),
        "journal":    st.session_state.get("trade_journal", []),
        "profile": {
            "user_name": st.session_state.get("user_name", ""),
            "user_risk": st.session_state.get("user_risk", "Medium"),
        },
        "updated_at": datetime.datetime.utcnow().isoformat() + "Z",
    }
    try:
        import urllib.request as _sbw, json as _sbj2
        body = _sbj2.dumps(payload).encode()
        endpoint = f"{url}/rest/v1/mansa_user_data"
        req = _sbw.Request(
            endpoint,
            data=body,
            method="POST",
            headers={
                "apikey":        key,
                "Authorization": f"Bearer {key}",
                "Content-Type":  "application/json",
                "Prefer":        "resolution=merge-duplicates",  # upsert
            },
        )
        with _sbw.urlopen(req, timeout=8) as resp:
            _ = resp.read()
        _log.debug("Supabase: saved user data for %s", user_id)
    except Exception:
        _log.warning("Supabase save failed", exc_info=True)


# ── Load persisted data on first render ───────────────────────────────────────
_sb_load()

# ── Language shortcut ─────────────────────────────────────────────────────────
L  = LANGS.get(st.session_state["lang"], LANGS["العربية 🇸🇦"])

def is_rtl() -> bool:
    """Returns True when the active language uses right-to-left script (Arabic / Urdu)."""
    return st.session_state["lang"].startswith("ال") or st.session_state["lang"].startswith("اردو")

def t(key: str, fallback_ar: str = "", fallback_en: str = "") -> str:
    """Shortcut: fetch translation key from active LANGS dict, with optional fallback."""
    return L.get(key, fallback_ar if is_rtl() else fallback_en)
# nav is always dashboard in this single-page version
# ── Active theme colours ──────────────────────────────────────────────────────
C  = THEMES[st.session_state["theme"]]

# ═══════════════════════════════════════════════════════════════════════════════
# CSS  — rebuilt on every run so theme change is instant
# ═══════════════════════════════════════════════════════════════════════════════
def build_css(C):
    """Generate and inject the full CSS stylesheet for the active theme.
    
        Parameters
        ----------
        C : dict
            Active theme colour/font dictionary from ``THEMES``.
        """
    is_arabic = C["font_h"] == "Amiri"
    if is_arabic:
        fi = "@import url('https://fonts.googleapis.com/css2?family=Amiri:wght@400;700&family=Cairo:wght@400;600;700;900&family=JetBrains+Mono:wght@300;400;500&display=swap');"
    elif C["font_h"] == "Share Tech Mono":
        fi = "@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=IBM+Plex+Sans:wght@300;400;600&display=swap');"
    else:
        fi = "@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;600;700;900&family=Cormorant+Garamond:ital,wght@0,300;0,400;0,600;1,300;1,400&family=JetBrains+Mono:wght@300;400;500&display=swap');"

    return f"""
<style>
{fi}
*, *::before, *::after {{ box-sizing:border-box; margin:0; padding:0; }}
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"], .main .block-container {{
    background:{C['bg']} !important; color:{C['text']};
    font-family:'{C['font_b']}','Cairo',Georgia,sans-serif;
    font-size:{'15px' if is_arabic else '14px'};
}}
.main .block-container {{ padding:1.5rem 2rem 3rem !important; max-width:1600px !important; }}
[data-testid="stSidebar"] {{ background:{C['bg2']} !important; border-right:1px solid {C['border2']}; }}
[data-testid="stSidebar"] * {{ color:{C['text']} !important; }}
.mansa-divider {{
    height:1px;
    background:linear-gradient(90deg,transparent,{C['gold']}66 30%,{C['gold']} 50%,{C['gold']}66 70%,transparent);
    margin:1.5rem 0;
}}
.section-label {{
    font-family:'{C['font_h']}','Cairo',serif; font-size:{'13px' if is_arabic else '9px'}; font-weight:700;
    letter-spacing:{'0' if is_arabic else '.3em'}; text-transform:{'none' if is_arabic else 'uppercase'}; color:{C['gold']};
    margin:1.4rem 0 1rem; padding-bottom:.5rem; border-bottom:1px solid {C['border2']};
}}
.hero-wrap {{
    background:linear-gradient(160deg,{C['card2']} 0%,{C['card']} 60%,{C['bg']} 100%);
    border:1px solid {C['border2']}; border-radius:6px; padding:2rem 2.5rem;
    position:relative; overflow:hidden;
}}
.hero-wrap::after {{
    content:""; position:absolute; top:0; left:0; right:0; height:2px;
    background:linear-gradient(90deg,transparent,{C['gold']},{C['gold_hi']},{C['gold']},transparent);
}}
/* hero / stat-card / ticker base styles defined in full below (with animations) */
/* ── Keyframe animations ──────────────────────────────────────────────────── */
@keyframes pulse        {{ 0%,100%{{opacity:1}} 50%{{opacity:.5}} }}
@keyframes fadeInUp     {{ from{{opacity:0;transform:translateY(18px)}} to{{opacity:1;transform:translateY(0)}} }}
@keyframes fadeInLeft   {{ from{{opacity:0;transform:translateX(-18px)}} to{{opacity:1;transform:translateX(0)}} }}
@keyframes fadeInRight  {{ from{{opacity:0;transform:translateX(18px)}} to{{opacity:1;transform:translateX(0)}} }}
@keyframes scaleIn      {{ from{{opacity:0;transform:scale(.94)}} to{{opacity:1;transform:scale(1)}} }}
@keyframes shimmer      {{
  0%   {{background-position:-200% 0}}
  100% {{background-position: 200% 0}}
}}
@keyframes goldPulse    {{
  0%,100% {{box-shadow:0 0 0 0 {C['gold']}44}}
  50%     {{box-shadow:0 0 12px 4px {C['gold']}22}}
}}
@keyframes slideDown    {{
  from {{opacity:0; max-height:0; transform:translateY(-8px)}}
  to   {{opacity:1; max-height:1000px; transform:translateY(0)}}
}}
@keyframes borderGlow   {{
  0%,100% {{border-color:{C['border2']}}}
  50%     {{border-color:{C['gold']}88}}
}}
@keyframes countUp      {{
  from {{opacity:0; transform:translateY(6px)}}
  to   {{opacity:1; transform:translateY(0)}}
}}
@keyframes spinGold     {{
  from {{transform:rotate(0deg)}}
  to   {{transform:rotate(360deg)}}
}}

/* ── Global transition defaults ──────────────────────────────────────────── */
*, *::before, *::after {{
  transition-property: background-color, border-color, color, opacity, transform, box-shadow;
  transition-duration: 0.22s;
  transition-timing-function: cubic-bezier(.4,0,.2,1);
}}

/* ── Page entry animation ─────────────────────────────────────────────────── */
.main .block-container {{
  animation: fadeInUp 0.35s cubic-bezier(.4,0,.2,1) both;
}}

/* ── Stat cards ───────────────────────────────────────────────────────────── */
.stat-card {{
    background:{C['card']}; border:1px solid {C['border']}; border-radius:4px;
    padding:14px 16px; position:relative; overflow:hidden; margin-bottom:6px;
    animation: scaleIn 0.3s cubic-bezier(.4,0,.2,1) both;
    transition: transform .22s cubic-bezier(.4,0,.2,1),
                box-shadow .22s cubic-bezier(.4,0,.2,1),
                border-color .22s cubic-bezier(.4,0,.2,1),
                background .22s !important;
}}
.stat-card:hover {{
    transform: translateY(-3px);
    box-shadow: 0 8px 24px {C['gold']}18;
    border-color: {C['gold']}55;
}}
.stat-card::after {{
    content:""; position:absolute; bottom:0; left:0; right:0; height:1px;
    background:linear-gradient(90deg,transparent,{C['gold']}33,transparent);
}}

/* ── Hero section ─────────────────────────────────────────────────────────── */
.hero-wrap {{
    background:linear-gradient(160deg,{C['card2']} 0%,{C['card']} 60%,{C['bg']} 100%);
    border:1px solid {C['border2']}; border-radius:6px; padding:2rem 2.5rem;
    position:relative; overflow:hidden;
    animation: fadeInLeft 0.4s cubic-bezier(.4,0,.2,1) both;
    transition: box-shadow .3s, border-color .3s !important;
}}
.hero-wrap:hover {{
    box-shadow: 0 0 32px {C['gold']}22;
    border-color: {C['gold']}44;
}}
.hero-wrap::after {{
    content:""; position:absolute; top:0; left:0; right:0; height:2px;
    background:linear-gradient(90deg,transparent,{C['gold']},{C['gold_hi']},{C['gold']},transparent);
    background-size:200% 100%;
    animation: shimmer 3s linear infinite;
}}
.hero-price {{
    font-family:'{C['font_h']}','Cairo',serif; font-size:52px; font-weight:900;
    color:{C['gold_pale']}; line-height:1.1;
    animation: countUp 0.5s cubic-bezier(.4,0,.2,1) both;
}}
.hero-unit  {{ font-family:'{C['font_b']}',serif; font-size:18px; font-style:italic; color:{C['muted']}; margin-left:8px; }}
.hero-change {{
    font-family:'{C['font_m']}',monospace; font-size:16px; font-weight:500; margin-top:12px;
    animation: fadeInUp 0.6s cubic-bezier(.4,0,.2,1) both;
    animation-delay: 0.1s;
}}
.hero-meta   {{ font-family:'{C['font_h']}',serif; font-size:8px; letter-spacing:.3em; color:{C['dim']}; margin-top:10px; text-transform:uppercase; }}

/* ── Section labels ───────────────────────────────────────────────────────── */
.section-label {{
    font-family:'{C['font_h']}','Cairo',serif; font-size:{'13px' if is_arabic else '9px'}; font-weight:700;
    letter-spacing:{'0' if is_arabic else '.3em'}; text-transform:{'none' if is_arabic else 'uppercase'};
    color:{C['gold']}; margin:1.4rem 0 1rem; padding-bottom:.5rem;
    border-bottom:1px solid {C['border2']};
    animation: fadeInLeft 0.3s cubic-bezier(.4,0,.2,1) both;
}}

/* ── Live badge ───────────────────────────────────────────────────────────── */
.live-badge {{
    display:inline-flex; align-items:center; gap:6px;
    background:{C['green']}18; border:1px solid {C['green']}44; border-radius:20px;
    padding:4px 12px;
    animation: scaleIn 0.3s cubic-bezier(.4,0,.2,1) both;
    transition: background .22s, border-color .22s !important;
}}
.live-badge:hover {{
    background:{C['green']}28;
    border-color:{C['green']}88;
}}
.live-dot   {{
    width:7px; height:7px; border-radius:50%; background:{C['green']};
    animation: pulse 2s infinite;
}}
.live-text  {{ font-family:'{C['font_h']}','Cairo',serif; font-size:{'12px' if is_arabic else '8px'}; letter-spacing:{'0' if is_arabic else '.2em'}; color:{C['green']}; text-transform:{'none' if is_arabic else 'uppercase'}; }}

/* ── Market cards ─────────────────────────────────────────────────────────── */
.mkt-card {{
    background:{C['card2']}; border:1px solid {C['border2']}; border-radius:5px;
    padding:16px 18px; margin-bottom:8px; position:relative; overflow:hidden;
    transition: transform .22s cubic-bezier(.4,0,.2,1),
                box-shadow .22s,
                border-color .22s !important;
    animation: fadeInUp 0.3s cubic-bezier(.4,0,.2,1) both;
}}
.mkt-card:hover {{
    transform: translateY(-2px) scale(1.005);
    box-shadow: 0 6px 20px {C['gold']}14;
    border-color: {C['gold']}44;
}}
.mkt-card::after {{
    content:""; position:absolute; top:0; left:0; right:0; height:1px;
    background:linear-gradient(90deg,transparent,{C['gold']}55,transparent);
    transition: opacity .22s !important;
}}
.mkt-card:hover::after {{ opacity:1.5; }}
.mkt-name  {{ font-family:'{C['font_h']}','Cairo',serif; font-size:{'13px' if is_arabic else '9px'}; letter-spacing:{'0' if is_arabic else '.2em'}; color:{C['gold']}; text-transform:{'none' if is_arabic else 'uppercase'}; margin-bottom:6px; transition:color .22s !important; }}
.mkt-price {{ font-family:'{C['font_m']}',monospace; font-size:20px; color:{C['gold_pale']}; transition:color .22s !important; }}
.mkt-unit  {{ font-family:'{C['font_b']}',serif; font-size:11px; font-style:italic; color:{C['muted']}; margin-left:4px; }}
.mkt-chg   {{ font-family:'{C['font_m']}',monospace; font-size:11px; margin-top:4px; transition:color .22s !important; }}

/* ── Purity badge ─────────────────────────────────────────────────────────── */
.purity-badge {{
    display:inline-block; background:{C['gold_dark']}44; border:1px solid {C['gold']}66;
    border-radius:3px; padding:2px 8px; font-family:'{C['font_h']}',serif;
    font-size:8px; letter-spacing:.15em; color:{C['gold']}; margin-right:4px;
    transition: background .22s, border-color .22s, transform .18s !important;
}}
.purity-badge:hover {{
    background:{C['gold_dark']}66;
    border-color:{C['gold']}aa;
    transform:scale(1.05);
}}

/* ── Prediction cards ─────────────────────────────────────────────────────── */
.pred-card {{
    background:{C['card2']}; border:1px solid {C['border2']}; border-radius:6px;
    padding:16px 20px; margin-bottom:10px; position:relative; overflow:hidden;
    animation: slideDown 0.35s cubic-bezier(.4,0,.2,1) both;
    transition: transform .22s, box-shadow .22s, border-color .22s !important;
}}
.pred-card:hover {{
    transform: translateX(4px);
    box-shadow: 4px 0 16px {C['gold']}14;
    border-color: {C['gold']}44;
}}
.pred-card::before {{
    content:""; position:absolute; left:0; top:0; bottom:0; width:3px;
    background:linear-gradient(180deg,{C['gold']},{C['gold_dark']});
    transition: width .22s !important;
}}
.pred-card:hover::before {{ width:5px; }}
.pred-best::before {{ background:linear-gradient(180deg,{C['gold_hi']},{C['gold']}) !important; }}
.pred-algo  {{ font-family:'{C['font_h']}','Cairo',serif; font-size:{'12px' if is_arabic else '8px'}; letter-spacing:{'0' if is_arabic else '.25em'}; color:{C['muted']}; text-transform:{'none' if is_arabic else 'uppercase'}; margin-bottom:4px; }}
.pred-price {{ font-family:'{C['font_m']}',monospace; font-size:26px; color:{C['gold_hi']}; font-weight:700; transition:color .22s !important; }}
.pred-diff  {{ font-family:'{C['font_m']}',monospace; font-size:12px; margin-top:4px; }}
.pred-r2    {{ font-family:'{C['font_h']}',serif; font-size:8px; letter-spacing:.2em; color:{C['dim']}; margin-top:6px; }}

/* ── Ticker cards ─────────────────────────────────────────────────────────── */
.ticker-card {{
    background:{C['card']}; border:1px solid {C['border']}; border-radius:4px;
    padding:10px 12px; text-align:center;
    transition: transform .22s, box-shadow .22s, border-color .22s !important;
    animation: fadeInUp 0.3s cubic-bezier(.4,0,.2,1) both;
}}
.ticker-card:hover {{
    transform:translateY(-2px);
    box-shadow:0 4px 14px {C['gold']}14;
    border-color:{C['gold']}44;
}}
.ticker-name  {{ font-family:'{C['font_h']}','Cairo',serif; font-size:{'12px' if is_arabic else '8px'}; letter-spacing:{'0' if is_arabic else '.2em'}; color:{C['muted']}; text-transform:{'none' if is_arabic else 'uppercase'}; transition:color .22s !important; }}
.ticker-price {{ font-family:'{C['font_m']}',monospace; font-size:13px; color:{C['gold_pale']}; margin:3px 0; transition:color .22s !important; }}
.ticker-chg   {{ font-family:'{C['font_m']}',monospace; font-size:11px; transition:color .22s !important; }}

/* ── Settings cards ───────────────────────────────────────────────────────── */
.settings-card {{
    background:{C['card2']}; border:1px solid {C['border2']}; border-radius:5px;
    padding:20px 22px; margin-bottom:12px;
    transition: border-color .22s, box-shadow .22s !important;
    animation: fadeInUp 0.35s cubic-bezier(.4,0,.2,1) both;
}}
.settings-card:hover {{
    border-color:{C['gold']}44;
    box-shadow:0 2px 12px {C['gold']}0f;
}}
.settings-title {{
    font-family:'{C['font_h']}',serif; font-size:10px; font-weight:700;
    letter-spacing:.25em; color:{C['gold']}; text-transform:uppercase;
    margin-bottom:14px; padding-bottom:8px; border-bottom:1px solid {C['border']};
}}

/* ── Buttons ──────────────────────────────────────────────────────────────── */
.stButton > button {{
    font-family:'{C['font_h']}',serif !important; font-size:10px !important;
    letter-spacing:.2em !important; text-transform:uppercase !important;
    background:linear-gradient(135deg,{C['gold_dark']},{C['gold']}) !important;
    color:#050400 !important; border:none !important; border-radius:3px !important;
    padding:10px 28px !important;
    transition: opacity .2s, transform .18s, box-shadow .2s !important;
    position:relative; overflow:hidden;
}}
.stButton > button::after {{
    content:''; position:absolute; top:0; left:-100%; width:100%; height:100%;
    background:linear-gradient(90deg,transparent,rgba(255,255,255,.15),transparent);
    transition:left .4s !important;
}}
.stButton > button:hover {{
    opacity:.9 !important;
    transform:translateY(-1px) !important;
    box-shadow:0 4px 14px {C['gold']}33 !important;
}}
.stButton > button:hover::after {{ left:100%; }}
.stButton > button:active {{ transform:translateY(0) !important; opacity:.8 !important; }}

/* ── Sidebar nav items ────────────────────────────────────────────────────── */
[data-testid="stSidebar"] .stRadio label,
[data-testid="stSidebar"] button {{
    transition: color .18s, background .18s, padding-left .18s !important;
}}
[data-testid="stSidebar"] .stRadio label:hover {{
    color:{C['gold']} !important;
    padding-left:6px;
}}

/* ── Inputs ───────────────────────────────────────────────────────────────── */
.stTextInput input, .stNumberInput input, .stTextArea textarea {{
    transition: border-color .22s, box-shadow .22s, background .22s !important;
    border-radius:4px !important;
}}
.stTextInput input:focus, .stNumberInput input:focus, .stTextArea textarea:focus {{
    border-color:{C['gold']}88 !important;
    box-shadow:0 0 0 2px {C['gold']}22 !important;
}}

/* ── Select / Slider ──────────────────────────────────────────────────────── */
.stSelectbox > div, .stSlider > div {{
    transition:opacity .22s !important;
}}
.stSlider [data-baseweb="slider"] {{
    transition:filter .22s !important;
}}
[data-baseweb="slider"]:hover {{
    filter: brightness(1.1);
}}
/* Gold track color for sliders */
[data-testid="stSlider"] [role="slider"] {{
    background:{C['gold']} !important;
    transition:transform .18s, box-shadow .18s !important;
}}
[data-testid="stSlider"] [role="slider"]:hover {{
    transform:scale(1.25) !important;
    box-shadow:0 0 0 4px {C['gold']}33 !important;
}}

/* ── Expanders ────────────────────────────────────────────────────────────── */
[data-testid="stExpander"] {{
    transition:border-color .22s, box-shadow .22s !important;
    border-radius:6px !important;
    overflow:hidden;
}}
[data-testid="stExpander"]:hover {{
    border-color:{C['gold']}44 !important;
    box-shadow:0 2px 10px {C['gold']}0f !important;
}}
[data-testid="stExpander"] > div:first-child {{
    transition:background .22s !important;
}}
[data-testid="stExpander"] > div:first-child:hover {{
    background:{C['gold']}0a !important;
}}

/* ── Tabs ─────────────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab"] {{
    transition:color .2s, border-color .2s, background .2s !important;
}}
.stTabs [data-baseweb="tab"]:hover {{
    color:{C['gold']} !important;
    background:{C['gold']}0a !important;
}}
.stTabs [aria-selected="true"] {{
    color:{C['gold_hi']} !important;
    border-bottom:2px solid {C['gold']} !important;
}}
.stTabs [data-baseweb="tab-list"] {{
    border-bottom:1px solid {C['border2']} !important;
    gap:4px !important;
}}

/* ── Dataframes ───────────────────────────────────────────────────────────── */
[data-testid="stDataFrame"] {{
    animation: fadeInUp 0.35s cubic-bezier(.4,0,.2,1) both;
    border-radius:6px !important; overflow:hidden;
}}
[data-testid="stDataFrame"] tbody tr {{
    transition:background .18s !important;
}}
[data-testid="stDataFrame"] tbody tr:hover {{
    background:{C['gold']}0a !important;
}}

/* ── Alerts / messages ────────────────────────────────────────────────────── */
[data-testid="stAlert"] {{
    animation: slideDown 0.3s cubic-bezier(.4,0,.2,1) both;
    transition: opacity .22s !important;
}}

/* ── Charts ───────────────────────────────────────────────────────────────── */
[data-testid="stVegaLiteChart"],
[data-testid="stPlotlyChart"] {{
    animation: scaleIn 0.4s cubic-bezier(.4,0,.2,1) both;
}}

/* ── Plotly chart background ──────────────────────────────────────────────── */
.js-plotly-plot .plotly {{
    border-radius:6px;
}}

/* ── Spinner ──────────────────────────────────────────────────────────────── */
[data-testid="stSpinner"] > div {{
    border-top-color:{C['gold']} !important;
    animation:spinGold 0.7s linear infinite;
}}

/* ── Sidebar ──────────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {{
    background:{C['bg2']} !important;
    border-right:1px solid {C['border2']};
    transition:width .3s cubic-bezier(.4,0,.2,1) !important;
}}
[data-testid="stSidebar"] * {{ color:{C['text']} !important; }}

/* ── Page nav buttons in sidebar ─────────────────────────────────────────── */
[data-testid="stSidebar"] [data-testid="stRadio"] label {{
    padding:4px 8px; border-radius:4px;
    transition:background .18s, color .18s, transform .18s !important;
    display:block;
}}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
    background:{C['gold']}14;
    color:{C['gold']} !important;
    transform:translateX(4px);
}}

/* ── Toggle switches ──────────────────────────────────────────────────────── */
[data-testid="stToggle"] [role="switch"] {{
    transition:background .22s !important;
}}
[data-testid="stToggle"] [role="switch"][aria-checked="true"] {{
    background:{C['gold']} !important;
}}

/* ── Columns fade-in stagger ──────────────────────────────────────────────── */
[data-testid="column"]:nth-child(1) {{ animation:fadeInUp .3s ease both; }}
[data-testid="column"]:nth-child(2) {{ animation:fadeInUp .3s ease .05s both; }}
[data-testid="column"]:nth-child(3) {{ animation:fadeInUp .3s ease .10s both; }}
[data-testid="column"]:nth-child(4) {{ animation:fadeInUp .3s ease .15s both; }}
[data-testid="column"]:nth-child(5) {{ animation:fadeInUp .3s ease .20s both; }}
[data-testid="column"]:nth-child(6) {{ animation:fadeInUp .3s ease .25s both; }}

/* ── Divider ──────────────────────────────────────────────────────────────── */
.mansa-divider {{
    height:1px;
    background:linear-gradient(90deg,transparent,{C['gold']}66 30%,{C['gold']} 50%,{C['gold']}66 70%,transparent);
    margin:1.5rem 0;
    animation:shimmer 4s linear infinite;
    background-size:200% 100%;
}}

/* ── Stat label / value ──────────────────────────────────────────────────── */
.stat-label {{
    font-family:'{C['font_h']}','Cairo',serif; font-size:{'12px' if is_arabic else '8px'};
    letter-spacing:{'0' if is_arabic else '.2em'};
    color:{C['muted']}; text-transform:{'none' if is_arabic else 'uppercase'};
    margin-bottom:6px; transition:color .22s !important;
}}
.stat-value {{
    font-family:'{C['font_m']}',monospace; font-size:18px; color:{C['gold_pale']};
    line-height:1.1; transition:color .22s !important;
}}

/* ── Radio buttons ────────────────────────────────────────────────────────── */
.stRadio > div {{ gap:6px; }}
.stRadio label {{
    transition:color .18s, background .18s !important;
    border-radius:3px; padding:2px 6px;
}}
.stRadio label:hover {{ color:{C['gold']} !important; }}

/* ── Number input arrows ──────────────────────────────────────────────────── */
.stNumberInput button {{
    transition:background .18s, color .18s !important;
}}
.stNumberInput button:hover {{
    background:{C['gold']}22 !important;
    color:{C['gold']} !important;
}}

/* ── Respect prefers-reduced-motion ──────────────────────────────────────── */
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
  }}
}}
</style>"""

st.markdown(build_css(C), unsafe_allow_html=True)

# ── PWA: Progressive Web App support ─────────────────────────────────────────
# Allows "Add to Home Screen" on mobile — installs like a native app
_pwa_theme = C["bg"]
_pwa_gold  = C["gold"]
st.markdown(f"""
<link rel="manifest" href="data:application/json,{{
  %22name%22:%22MANSA+Gold+Intelligence%22,
  %22short_name%22:%22MANSA%22,
  %22description%22:%22Professional+Gold+Trading+Intelligence+Platform%22,
  %22start_url%22:%22/%22,
  %22display%22:%22standalone%22,
  %22background_color%22:%22{_pwa_theme}%22,
  %22theme_color%22:%22{_pwa_gold}%22,
  %22orientation%22:%22any%22,
  %22icons%22:[
    {{%22src%22:%22data:image/svg+xml,%3Csvg+xmlns%3D'http%3A//www.w3.org/2000/svg'+viewBox%3D'0+0+192+192'%3E%3Crect+width%3D'192'+height%3D'192'+fill%3D'%23{_pwa_theme.replace("#","")}'/%3E%3Ctext+x%3D'96'+y%3D'130'+text-anchor%3D'middle'+font-size%3D'120'+fill%3D'%23{_pwa_gold.replace("#","")}'%3E%E2%98%BD%3C/text%3E%3C/svg%3E%22,
      %22sizes%22:%22192x192%22,%22type%22:%22image/svg+xml%22}}
  ]
}}">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="MANSA Gold">
<meta name="theme-color" content="{_pwa_gold}">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<style>
/* ── Mobile optimizations ────────────────────────────────────────────────── */
@media (max-width: 768px) {{
  .main .block-container {{ padding:0.8rem 0.8rem 2rem !important; }}
  .hero-price {{ font-size:36px !important; }}
  .hero-unit  {{ font-size:13px !important; }}
  .stat-card  {{ padding:10px 12px !important; }}
  .mkt-card   {{ padding:12px 14px !important; }}
  /* Larger tap targets */
  .stButton > button {{ padding:12px 20px !important; min-height:44px !important; }}
  .stRadio label      {{ min-height:40px !important; display:flex !important; align-items:center !important; }}
  /* Stack columns on small screens */
  [data-testid="column"] {{ min-width:140px !important; }}
  /* Readable font sizes */
  .stat-value  {{ font-size:15px !important; }}
  .section-label {{ font-size:12px !important; }}
}}
@media (max-width: 480px) {{
  .hero-price {{ font-size:28px !important; }}
  [data-testid="column"] {{ min-width:100px !important; }}
}}
/* ── Install prompt button ─────────────────────────────────────────────────── */
#pwa-install-btn {{
  display:none; position:fixed; bottom:20px; right:20px;
  background:linear-gradient(135deg,{C['gold_dark']},{C['gold']});
  color:#050400; border:none; border-radius:24px;
  padding:12px 22px; font-size:13px; font-weight:700;
  cursor:pointer; z-index:9999;
  box-shadow:0 4px 20px {C['gold']}55;
  animation:fadeInUp 0.4s cubic-bezier(.4,0,.2,1) both;
  letter-spacing:.1em;
}}
#pwa-install-btn:hover {{ transform:translateY(-2px); box-shadow:0 6px 24px {C['gold']}77; }}
</style>
<button id="pwa-install-btn" onclick="installPWA()">
  📱 {'تثبيت التطبيق' if st.session_state.get('lang','').startswith('ال') else 'Install App'}
</button>
<script>
let deferredPrompt;
window.addEventListener('beforeinstallprompt', (e) => {{
  e.preventDefault();
  deferredPrompt = e;
  document.getElementById('pwa-install-btn').style.display = 'block';
}});
function installPWA() {{
  if (deferredPrompt) {{
    deferredPrompt.prompt();
    deferredPrompt.userChoice.then((r) => {{
      deferredPrompt = null;
      document.getElementById('pwa-install-btn').style.display = 'none';
    }});
  }}
}}
window.addEventListener('appinstalled', () => {{
  document.getElementById('pwa-install-btn').style.display = 'none';
}});
// Service Worker registration for offline support
if ('serviceWorker' in navigator) {{
  navigator.serviceWorker.register('data:application/javascript,' +
    encodeURIComponent(`
      const CACHE='mansa-v1';
      const ASSETS=['/'];
      self.addEventListener('install', e=>{{
        e.waitUntil(caches.open(CACHE).then(c=>c.addAll(ASSETS)));
      }});
      self.addEventListener('fetch', e=>{{
        e.respondWith(
          caches.match(e.request).then(r=>r||fetch(e.request))
        );
      }});
    `)
  ).catch(()=>{{}});
}}
</script>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# DATA HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
# ── Twelve Data symbol map (real-time primary source) ─────────────────────────
# Keys match the internal asset names used in fetch_live().
# Set TWELVE_DATA_API_KEY in .streamlit/secrets.toml or as an env var to
# activate real-time prices (<1 min latency) instead of Yahoo (~15 min).
_TD_SYMBOLS: dict = {
    "gold":  "XAU/USD",
    "silver":"XAG/USD",
    "oil":   "WTI/USD",
    "spx":   "SPX",
    "dxy":   "DXY",
    "vix":   "VIX",
    "us10y": "US10Y",
    "btc":   "BTC/USD",
    "plat":  "XPT/USD",
}

_TD_BASE_URL: str = "https://api.twelvedata.com"


def _get_td_key() -> str:
    """Resolve Twelve Data API key from secrets → env var."""
    try:
        return st.secrets["TWELVE_DATA_API_KEY"]
    except Exception:
        # st.secrets raises KeyError when the key is absent — expected, not an error
        _log.debug("TWELVE_DATA_API_KEY not in secrets, trying env var")
    return os.environ.get("TWELVE_DATA_API_KEY", "")


def _td_price(asset_key: str) -> tuple:
    """Fetch real-time price from Twelve Data for a single asset.

    Parameters
    ----------
    asset_key : str
        Internal asset key, e.g. ``"gold"``.  Must exist in ``_TD_SYMBOLS``.

    Returns
    -------
    tuple[float, float]
        *(price, prev_close)* or *(0.0, 0.0)* on failure.
    """
    api_key = _get_td_key()
    if not api_key:
        return 0.0, 0.0
    symbol = _TD_SYMBOLS.get(asset_key)
    if not symbol:
        return 0.0, 0.0
    try:
        import urllib.request as _ur2, json as _j2
        url = (f"{_TD_BASE_URL}/quote"
               f"?symbol={symbol}&apikey={api_key}")
        req = _ur2.Request(url, headers={"User-Agent": "MANSA/4.0"})
        with _ur2.urlopen(req, timeout=6) as resp:
            data = _j2.loads(resp.read())
        if data.get("status") == "error":
            _log.debug("Twelve Data error for %s: %s", asset_key, data.get("message"))
            return 0.0, 0.0
        price = float(data.get("close", 0) or 0)
        prev  = float(data.get("previous_close", price) or price)
        if price > 0:
            return price, prev
    except Exception:
        _log.debug("Twelve Data fetch failed for %s", asset_key, exc_info=True)
    return 0.0, 0.0


@st.cache_data(ttl=CACHE_TTL_PRICES)
def _td_batch_prices() -> dict:
    """Fetch all assets in a single Twelve Data batch request.

    Returns
    -------
    dict
        Mapping of asset_key → *(price, prev_close)* tuples.
        Empty dict when no API key is set or the request fails.
    """
    api_key = _get_td_key()
    if not api_key:
        return {}
    symbols_param = ",".join(_TD_SYMBOLS.values())
    try:
        import urllib.request as _ur3, json as _j3
        url = (f"{_TD_BASE_URL}/batch"
               f"?symbols={symbols_param}&apikey={api_key}")
        req = _ur3.Request(url, headers={"User-Agent": "MANSA/4.0"})
        with _ur3.urlopen(req, timeout=10) as resp:
            raw = _j3.loads(resp.read())
        result = {}
        # raw is a list of quote objects when using batch endpoint
        items = raw if isinstance(raw, list) else raw.get("data", [])
        sym_to_key = {v: k for k, v in _TD_SYMBOLS.items()}
        for item in items:
            sym  = item.get("symbol", "")
            key  = sym_to_key.get(sym)
            if not key:
                continue
            price = float(item.get("close", 0) or 0)
            prev  = float(item.get("previous_close", price) or price)
            if price > 0:
                result[key] = (price, prev)
        if result:
            _log.debug("Twelve Data batch: received %d/%d symbols",
                       len(result), len(_TD_SYMBOLS))
        return result
    except Exception:
        _log.warning("Twelve Data batch fetch failed", exc_info=True)
        return {}


def _yf_price(sym: str) -> tuple:
    """Fetch price via Yahoo Finance — used as fallback when Twelve Data is unavailable.

    Robust price fetch — 4 methods in order.
    Returns (price, prev_close).
    Never returns (0, 0) if any method succeeds.
    """
    # Method 1: yf.Ticker.history — cleanest, works on all yfinance versions
    try:
        hist = yf.Ticker(sym).history(period="5d", interval="1d")
        if not hist.empty and "Close" in hist.columns:
            closes = hist["Close"].dropna()
            if len(closes) >= 2:
                return float(closes.iloc[-1]), float(closes.iloc[-2])
            elif len(closes) == 1:
                p = float(closes.iloc[0])
                return p, p
    except Exception:
        _log.debug("Suppressed %s", exc_info=True)
    # Method 2: yf.download
    try:
        df = yf.download(sym, period="5d", auto_adjust=True,
                         progress=False, show_errors=False)
        if not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = ['_'.join(str(c) for c in col2).strip('_')
                              for col2 in df.columns]
            cc = next((c for c in df.columns if c.lower().startswith("close")), None)
            if cc:
                closes = df[cc].dropna()
                if len(closes) >= 2:
                    return float(closes.iloc[-1]), float(closes.iloc[-2])
                elif len(closes) == 1:
                    p = float(closes.iloc[0])
                    return p, p
    except Exception:
        _log.debug("Suppressed %s", exc_info=True)
    # Method 3: fast_info
    try:
        fi = yf.Ticker(sym).fast_info
        p  = float(fi["last_price"])
        pv = float(fi.get("previous_close", p) or p)
        if p > 0:
            return p, pv
    except Exception:
        _log.debug("Suppressed %s", exc_info=True)
    # Method 4: Free open metals price API (gold/silver only)
    try:
        import urllib.request as _ur, json as _j
        _FREE_METALS = {
            "GC=F": "https://query1.finance.yahoo.com/v8/finance/chart/GC=F?interval=1d&range=5d",
            "SI=F": "https://query1.finance.yahoo.com/v8/finance/chart/SI=F?interval=1d&range=5d",
        }
        if sym in _FREE_METALS:
            req = _ur.Request(_FREE_METALS[sym],
                              headers={"User-Agent":"Mozilla/5.0"})
            with _ur.urlopen(req, timeout=8) as r:
                data = _j.loads(r.read())
            closes = data["chart"]["result"][0]["indicators"]["quote"][0]["close"]
            closes = [x for x in closes if x is not None]
            if len(closes) >= 2:
                return float(closes[-1]), float(closes[-2])
    except Exception:
        _log.debug("Suppressed %s", exc_info=True)
    return 0.0, 0.0

# Cache that auto-clears if all prices are zero (avoids caching failures)
_live_cache = {"ts": 0, "data": None}

def _live_cache_valid():
    """Return True when the in-process price cache holds fresh, non-zero data."""
    import time as _t
    if _live_cache["data"] is None: return False
    if _t.time() - _live_cache["ts"] > 60: return False
    # Invalidate if gold came back 0 (means fetch failed)
    if _live_cache["data"].get("gold",{}).get("price",0) == 0: return False
    return True

# Reasonable fallback prices (updated quarterly) — shown when ALL fetches fail
_FALLBACK = {
    # Updated March 2026 — gold ~$5000/oz, silver ~$33/oz
    "gold":  (5000.0, 4980.0), "silver": (33.0,  32.8),
    "oil":   (70.0,   69.5),   "spx":    (5400.0, 5380.0),
    "dxy":   (104.0,  103.8),  "vix":    (16.0,   15.8),
    "us10y": (4.3,    4.28),   "btc":    (85000.0,84000.0),
    "plat":  (980.0,  975.0),
}

#: Yahoo Finance ticker map (fallback data source)
_YF_TICKERS: dict = {
    "gold":  "GC=F",   "silver": "SI=F",    "oil":   "CL=F",
    "spx":   "^GSPC",  "dxy":   "DX-Y.NYB", "vix":   "^VIX",
    "us10y": "^TNX",   "btc":   "BTC-USD",  "plat":  "PL=F",
}


@st.cache_data(ttl=CACHE_TTL_PRICES)
def fetch_live() -> dict:
    """Fetch live prices for gold, silver, oil, indices and crypto.

    Data source priority
    --------------------
    1. **Twelve Data** (real-time, <1 min latency) — activated when
       ``TWELVE_DATA_API_KEY`` is set in secrets or environment.
    2. **Yahoo Finance** (~15 min delay) — always-available fallback.
    3. **_FALLBACK** static values — used only when both live sources fail
       (exchange closed, network unavailable).

    Returns
    -------
    dict
        Mapping of asset key → ``{price, prev, change, pct, live, source}``.
    """
    # ── Try Twelve Data batch first (real-time) ───────────────────────────────
    td_prices = _td_batch_prices() if _get_td_key() else {}
    using_td  = bool(td_prices)

    out      = {}
    all_zero = True

    for k, yf_sym in _YF_TICKERS.items():
        # 1. Twelve Data
        if using_td and k in td_prices:
            p, pv = td_prices[k]
            source = "twelvedata"
        else:
            # 2. Yahoo Finance fallback
            p, pv = _yf_price(yf_sym)
            source = "yahoo"

        if p > 0:
            all_zero = False
        else:
            # 3. Static fallback — never show zeros to the user
            p, pv   = _FALLBACK.get(k, (0.0, 0.0))
            source  = "fallback"

        ch  = p - pv
        pct = (ch / pv * 100) if pv else 0.0
        out[k] = {
            "price":  p,
            "prev":   pv,
            "change": ch,
            "pct":    pct,
            "live":   source != "fallback",
            "source": source,
        }

    if all_zero:
        # Nothing came back — clear cache so next rerun retries immediately
        fetch_live.clear()

    return out

@st.cache_data(ttl=CACHE_TTL_PRICES)
def fetch_stock(sym: str) -> dict:
    """Fetch latest price and daily change for a single Yahoo Finance ticker.
    
        Parameters
        ----------
        sym : str
            Yahoo Finance ticker symbol, e.g. ``"BTC-USD"``.
        """
    p, pv = _yf_price(sym)
    ch  = p - pv
    pct = (ch / pv * 100) if pv else 0.0
    return {"price": p, "prev": pv, "change": ch, "pct": pct}

@st.cache_data(ttl=CACHE_TTL_HISTORY // 2)
def fetch_fx(ticker: Optional[str], fx_inverse: bool, fx_approx: float) -> float:
    """Return the current FX rate for a currency pair.
    
        Parameters
        ----------
        ticker : str or None
            Yahoo Finance FX ticker (``None`` → return *fx_approx* directly).
        fx_inverse : bool
            When ``True`` the ticker is quoted as CCY/USD, so the rate is inverted.
        fx_approx : float
            Fallback rate used when the live fetch fails.
        """
    if ticker is None:
        return fx_approx
    p, _ = _yf_price(ticker)
    return p if p > 0 else fx_approx

@st.cache_data(ttl=CACHE_TTL_HISTORY)
def fetch_history(period: str = "1y", ticker: str = "GC=F") -> pd.DataFrame:
    """Download OHLCV history for *ticker* over *period*.
    
        Parameters
        ----------
        period : str
            yfinance period string, e.g. ``"1y"``, ``"6mo"``, ``"5d"``.
        ticker : str
            Yahoo Finance symbol.
    
        Returns
        -------
        pd.DataFrame
            Reset-index DataFrame with a ``Date`` column and OHLCV columns.
            Empty DataFrame on failure.
        """
    try:
        df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
        df = df.reset_index()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = ['_'.join(str(c) for c in col).strip('_') for col in df.columns]
        return df
    except Exception:
        return pd.DataFrame()

def find_col(df: pd.DataFrame, candidates: list) -> Optional[str]:
    """Return the first column name from *candidates* that exists in *df*, or ``None``."""
    for c in candidates:
        if c in df.columns: return c
    return None

def mkt_price(spot_usd_oz, mkt_cfg, purity_key):
    """Convert a USD/oz spot price to a local-market price.
    
        Parameters
        ----------
        spot_usd_oz : float
            Gold spot price in USD per troy ounce.
        mkt_cfg : dict
            Market configuration entry from ``MARKETS``.
        purity_key : str
            Active purity key, e.g. ``"21K — 875"``.
    
        Returns
        -------
        tuple[float, float]
            *(local_price, fx_rate)* where *local_price* is in the market's
            currency and unit, and *fx_rate* is USD → local.
        """
    pm   = PURITIES[purity_key]["mult"]
    uf   = mkt_cfg["unit_factor_from_oz"]
    rate = fetch_fx(mkt_cfg["fx_ticker"], mkt_cfg.get("fx_inverse",False), mkt_cfg["fx_approx"])
    fx   = 1.0/rate if mkt_cfg.get("fx_inverse",False) else rate
    return spot_usd_oz * pm * uf * fx, fx

# ── Writable CSV path (always tries to write here for updates) ────────────────
_CSV_WRITE_PATH = "updated_financial_data.csv"

def _get_csv_read_path():
    """Return first readable CSV path."""
    for p in [_CSV_WRITE_PATH,
              "merged_financial_data.csv",
              "/mnt/user-data/uploads/merged_financial_data.csv",
              "/mnt/user-data/uploads/1986_updated.csv"]:
        if os.path.exists(p):
            return p
    return None

# ── Google Drive fallback (Streamlit Cloud) ──────────────────────────────────
_GDRIVE_ID = "1eLCj83FImzFDsm1iAhvXSGuESzSn7P_H"
_GDRIVE_DL = ("https://drive.usercontent.google.com/download"
              "?id=1eLCj83FImzFDsm1iAhvXSGuESzSn7P_H&export=download&confirm=t")

@st.cache_data(ttl=CACHE_TTL_DRIVE)
def _load_from_drive():
    """Download training CSV from Google Drive when no local file exists."""
    try:
        import urllib.request as _ur3, io as _io3
        req = _ur3.Request(_GDRIVE_DL, headers={"User-Agent":"Mozilla/5.0"})
        with _ur3.urlopen(req, timeout=30) as _r3:
            raw = _r3.read()
        if raw[:20].strip().lower().startswith(b"<!doctype"):
            url2 = f"https://drive.google.com/uc?export=download&id={_GDRIVE_ID}&confirm=t"
            with _ur3.urlopen(_ur3.Request(url2,headers={"User-Agent":"Mozilla/5.0"}),timeout=30) as _r3b:
                raw = _r3b.read()
        df = pd.read_csv(_io3.BytesIO(raw), parse_dates=["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        try: df.to_csv(_CSV_WRITE_PATH, index=False)
        except Exception:
            _log.debug("Suppressed %s", exc_info=True)
        return df
    except Exception:
        _log.warning("Google Drive CSV fallback failed", exc_info=True)
        return pd.DataFrame()

@st.cache_data(ttl=CACHE_TTL_HISTORY)
def load_csv():
    """Load the training CSV, falling back to Google Drive if no local file exists.
    
        Returns
        -------
        pd.DataFrame
            Date-sorted DataFrame of historical gold and macro features.
            Empty DataFrame when all sources fail.
        """
    p = _get_csv_read_path()
    if p is not None:
        df = pd.read_csv(p, parse_dates=["Date"])
        return df.sort_values("Date").reset_index(drop=True)
    return _load_from_drive()  # fallback: download from Google Drive

def load_csv_fresh() -> pd.DataFrame:
    """Load CSV bypassing cache — used after an update."""
    p = _get_csv_read_path()
    if p is None:
        return pd.DataFrame()
    df = pd.read_csv(p, parse_dates=["Date"])
    return df.sort_values("Date").reset_index(drop=True)

def _compute_ratios(row, gold_col="Gold_Price"):
    """Recompute all ratio columns for a row dict."""
    gp = row.get(gold_col, 0) or 0
    def sr(a, b): return round(a / b, 6) if b and b != 0 else 0.0
    row["Gold_VIX_Ratio"]      = sr(gp, row.get("VIX", 1))
    row["Gold_US10Y_Ratio"]    = sr(gp, row.get("US10Y_Yield", 1))
    row["Gold_Oil_Ratio"]      = sr(gp, row.get("Oil_Price", 1))
    row["Gold_Silver_Ratio"]   = sr(gp, row.get("Silver_Price", 1))
    row["Gold_SPX_Ratio"]      = sr(gp, row.get("SPX_Close", 1))
    row["Gold_DXY_Ratio"]      = sr(gp, row.get("USD_Index", 1))
    row["Gold_CPI_Ratio"]      = sr(gp, row.get("CPI", 1))
    row["Gold_EFFR_Ratio"]     = sr(gp, row.get("EFFR", 1))
    row["Gold_RealRate_Ratio"] = sr(gp, row.get("Real_Interest_Rate", 1))
    return row

def fetch_new_rows(last_date):
    """
    Download new daily rows from Yahoo Finance since last_date.
    Returns a DataFrame of new rows (may be empty if already up-to-date).
    """
    import datetime as _dt
    today  = _dt.date.today()
    start  = (last_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    if pd.Timestamp(start).date() > today:
        return pd.DataFrame()   # already up-to-date

    tickers = {
        "Gold_Price":   "GC=F",
        "Silver_Price": "SI=F",
        "Oil_Price":    "CL=F",
        "SPX_Close":    "^GSPC",
        "USD_Index":    "DX-Y.NYB",
        "VIX":          "^VIX",
        "US10Y_Yield":  "^TNX",
    }

    dfs = {}
    for col, sym in tickers.items():
        try:
            df_t = yf.download(sym, start=start, auto_adjust=True, progress=False)
            if df_t.empty:
                continue
            df_t = df_t.reset_index()
            if isinstance(df_t.columns, pd.MultiIndex):
                df_t.columns = ["_".join(str(c) for c in col2).strip("_")
                                 for col2 in df_t.columns]
            cc = next((c for c in df_t.columns if c.lower().startswith("close")), None)
            dt = next((c for c in df_t.columns if c.lower() in ("date","datetime")), None)
            if cc and dt:
                dfs[col] = df_t[[dt, cc]].rename(columns={dt: "Date", cc: col})
                dfs[col]["Date"] = pd.to_datetime(dfs[col]["Date"])
        except Exception:
            _log.debug("Suppressed %s", exc_info=True)
    if not dfs:
        return pd.DataFrame()

    # Merge all on Date
    merged = None
    for col, df_c in dfs.items():
        if merged is None:
            merged = df_c
        else:
            merged = pd.merge(merged, df_c, on="Date", how="outer")

    if merged is None or merged.empty:
        return pd.DataFrame()

    merged = merged.sort_values("Date").reset_index(drop=True)

    # Fill FRED-sourced columns (CPI, EFFR, Real_Interest_Rate) with last known values
    # These update monthly so forward-fill is acceptable for daily rows
    for col in ["CPI", "EFFR", "Real_Interest_Rate"]:
        merged[col] = float("nan")

    # Compute ratio columns
    merged = merged.apply(lambda r: pd.Series(_compute_ratios(r.to_dict())), axis=1)

    # Ensure all original columns exist (fill missing with NaN)
    base_df = load_csv_fresh()
    if not base_df.empty:
        for c in base_df.columns:
            if c not in merged.columns:
                merged[c] = float("nan")
        merged = merged[base_df.columns]

    return merged

def update_csv_with_new_rows(new_rows_df, base_df):
    """
    Append new_rows_df to base_df, deduplicate on Date, save to CSV.
    Returns (updated_df, n_new_rows_added).
    """
    combined = pd.concat([base_df, new_rows_df], ignore_index=True)
    combined["Date"] = pd.to_datetime(combined["Date"])
    combined = combined.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    n_new = len(combined) - len(base_df)

    # For FRED columns, forward-fill from the existing data
    for col in ["CPI", "EFFR", "Real_Interest_Rate"]:
        if col in combined.columns:
            combined[col] = combined[col].ffill()

    try:
        combined.to_csv(_CSV_WRITE_PATH, index=False)
    except Exception:
        _log.debug("Suppressed", exc_info=True)   # read-only filesystem — still return updated df in memory

    return combined, n_new

@st.cache_resource
def load_models():
    """Load all serialised ML models from ``MODELS_DIR``.
    
        Returns
        -------
        tuple[dict, dict]
            *(models, r2_scores)* where *models* maps model name → *(obj, type)*
            and *r2_scores* maps model name → R² float.
        """
    models, r2s = {}, {}
    for name,(fname,mtype) in MODEL_FILES.items():
        path = os.path.join(MODELS_DIR, fname)
        if os.path.exists(path):
            try:
                if mtype == "keras":
                    from tensorflow.keras.models import load_model as lm
                    models[name] = (lm(path), mtype)
                else:
                    import joblib
                    models[name] = (joblib.load(path), mtype)
            except Exception:
                    _log.debug("Suppressed", exc_info=True)
    r2p = os.path.join(MODELS_DIR,"r2_scores.csv")
    if os.path.exists(r2p):
        try:
            r2df = pd.read_csv(r2p, index_col=0, names=["Model","R2"], header=0)
            r2s  = r2df["R2"].to_dict()
        except Exception:
                    _log.debug("Suppressed", exc_info=True)
    return models, r2s

def run_prediction(model_obj, mtype, feat_row):
    """
    feat_row: dict with all FEATURE_COLS keys.
    Returns float USD/oz or None.
    Prophet predicts the NEXT day properly.
    """
    try:
        if mtype == "prophet":
            # Prophet next-day: make 1 future date beyond last training date
            train_df = load_csv()
            if not train_df.empty and "Date" in train_df.columns:
                last_ds = train_df["Date"].max()
            else:
                last_ds = pd.Timestamp.today()
            future = model_obj.make_future_dataframe(periods=1)
            fc = model_obj.predict(future)
            return float(fc[fc["ds"] > last_ds]["yhat"].iloc[0])
        elif mtype == "keras":
            row = pd.DataFrame([feat_row])[FEATURE_COLS].values    # (1, 18)
            seq = np.tile(row, (TIME_STEP, 1))[np.newaxis]          # (1,10,18)
            return float(model_obj.predict(seq, verbose=0).flatten()[0])
        else:
            row = pd.DataFrame([feat_row])[FEATURE_COLS]
            return float(model_obj.predict(row)[0])
    except Exception:
        _log.debug("run_prediction failed", exc_info=True)
        return None

# ── Build feature row from last CSV row + live prices ─────────────────────────
def rgba(hex_color: str, alpha: float = 0.15) -> str:
    """Convert #RRGGBB to rgba(r,g,b,alpha) for plotly compatibility."""
    h = hex_color.lstrip('#')
    if len(h) == 6:
        r,g,b = int(h[0:2],16),int(h[2:4],16),int(h[4:6],16)
        return f'rgba({r},{g},{b},{alpha})'
    return hex_color

def _fmt_val(val: float) -> str:
    """Format a numeric value with adaptive decimal places for currency display."""
    if val < 100:
        return f"{val:,.4f}"
    if val < 1_000_000:
        return f"{val:,.2f}"
    return f"{val:,.0f}"

def build_features(g_ref: float, live: dict) -> dict:
    """Use last clean row from CSV as base, overwrite with today's live prices."""
    train_df = load_csv()
    base = {}
    if not train_df.empty:
        valid = train_df.dropna(subset=FEATURE_COLS)
        if not valid.empty:
            base = valid.iloc[-1][FEATURE_COLS].to_dict()

    sp  = live["silver"]["price"] or base.get("Silver_Price", 33.0)
    op  = live["oil"]["price"]    or base.get("Oil_Price",    72.0)
    sx  = live["spx"]["price"]    or base.get("SPX_Close",  5500.0)
    dx  = live["dxy"]["price"]    or base.get("USD_Index",   104.0)
    vx  = live["vix"]["price"]    or base.get("VIX",          17.0)
    t   = live["us10y"]["price"]  or base.get("US10Y_Yield",   4.3)
    cpi = base.get("CPI",  314.0)
    eff = base.get("EFFR",   4.33)
    rir = base.get("Real_Interest_Rate", 2.0)

    def s(a,b): return round(a/b,6) if b and b!=0 else 0.0
    return {
        "SPX_Close":           sx,  "CPI":          cpi, "EFFR":         eff,
        "USD_Index":           dx,  "Oil_Price":     op,  "Silver_Price":  sp,
        "Real_Interest_Rate":  rir, "VIX":           vx,  "US10Y_Yield":   t,
        "Gold_VIX_Ratio":      s(g_ref,vx),  "Gold_US10Y_Ratio":  s(g_ref,t),
        "Gold_Oil_Ratio":      s(g_ref,op),  "Gold_Silver_Ratio": s(g_ref,sp),
        "Gold_SPX_Ratio":      s(g_ref,sx),  "Gold_DXY_Ratio":    s(g_ref,dx),
        "Gold_CPI_Ratio":      s(g_ref,cpi), "Gold_EFFR_Ratio":   s(g_ref,eff),
        "Gold_RealRate_Ratio": s(g_ref,rir),
    }


def demo_predictions(g_ref: float) -> tuple:
    """
    Generate plausible demo predictions when model files are not found.
    Uses simple linear extrapolation and statistical offsets from the CSV.
    Returns dict of {model_name: predicted_price}.
    """
    tdf = load_csv()
    results = {}
    offsets = {
        "Linear Regression": 0.003,
        "Random Forest":     0.006,
        "Gradient Boosting": 0.008,
        "XGBoost":           0.009,
        "LSTM":              0.005,
        "Prophet":           0.004,
    }
    # Use recent 30-day momentum as base signal
    momentum = 0.0
    if not tdf.empty and "Gold_Price" in tdf.columns:
        recent = tdf["Gold_Price"].dropna().tail(30)
        if len(recent) >= 2:
            momentum = (float(recent.iloc[-1]) - float(recent.iloc[0])) / float(recent.iloc[0])
    for name, base_offset in offsets.items():
        noise = (hash(name) % 100 - 50) / 10000.0
        pred = g_ref * (1 + base_offset + momentum * 0.3 + noise)
        results[name] = round(pred, 2)
    # Demo R2 scores
    demo_r2 = {
        "Linear Regression": 0.8234,
        "Random Forest":     0.9512,
        "Gradient Boosting": 0.9678,
        "XGBoost":           0.9721,
        "LSTM":              0.9344,
        "Prophet":           0.8891,
    }
    return results, demo_r2

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    C2 = THEMES[st.session_state["theme"]]
    logo_svg = get_logo_svg(st.session_state["theme"], width=148)
    # Use components.html so SVG gradients/defs are NOT stripped by Streamlit
    st.components.v1.html(f"""
    <div style="text-align:center;padding:8px 0 4px;background:transparent;">
      {logo_svg}
      <div style="font-family:Georgia,serif;font-size:11px;font-style:italic;
                  color:{C2['muted']};margin-top:4px;">{L['tagline']}</div>
    </div>""", height=int(148*0.85)+40, scrolling=False)
    st.markdown("<div class='mansa-divider'></div>", unsafe_allow_html=True)

    # ── User Profile (quick name + risk) ─────────────────────────────────────
    with st.expander("👤 " + ("ملفي الشخصي" if st.session_state["lang"].startswith("ال") else "My Profile"), expanded=False):
        uname = st.text_input("الاسم / Name", value=st.session_state.get("user_name",""), key="sb_uname",
                               placeholder="عون الانصاري / Own Al Ansari")
        urisk = st.select_slider("المخاطرة / Risk", options=["Low","Medium","High","Aggressive"],
                                  value=st.session_state.get("user_risk","Medium"), key="sb_risk")
        if uname != st.session_state.get("user_name",""):
            st.session_state["user_name"] = uname
            _sb_save()
        if urisk != st.session_state.get("user_risk","Medium"):
            st.session_state["user_risk"] = urisk
            _sb_save()
        if st.session_state.get("user_name"):
            st.markdown(f"""
            <div style='background:{C2["card2"]};border:1px solid {C2["gold"]}44;border-radius:6px;
                        padding:8px 12px;margin-top:6px;font-size:11px;color:{C2["gold"]};'>
              👤 {st.session_state["user_name"]} · ⚖️ {urisk}
            </div>""", unsafe_allow_html=True)
        # Quick P&L if portfolio exists
        if st.session_state.get("portfolio_entries"):
            # live is fetched after the sidebar block; use fallback price for preview
            _g_preview = _FALLBACK["gold"][0]
            pnl_q = sum(
                (e["qty"]/({"gram":31.1035,"oz":1,"kg":31103.5,"tola":26.717}.get(e["unit"],31.1035)))
                * _g_preview - e["buy_price"] * e["qty"] /
                ({"gram":31.1035,"oz":1,"kg":31103.5,"tola":26.717}.get(e["unit"],31.1035))
                * {"USD":1,"JOD":1/0.709,"SAR":1/3.75,"AED":1/3.6725,"EGP":1/50.9,
                   "KWD":1/0.307,"QAR":1/3.64,"BHD":1/0.377,"GBP":1.27,"EUR":1.08,"TRY":1/32.0
                   }.get(e.get("currency","USD"),1)
                for e in st.session_state["portfolio_entries"]
            )
            pnl_col = C2["green"] if pnl_q >= 0 else C2["red"]
            st.markdown(f"""
            <div style='background:{C2["card2"]};border:1px solid {pnl_col}44;border-radius:6px;
                        padding:8px 12px;margin-top:6px;font-size:11px;'>
              <span style='color:{C2["muted"]};'>P&L: </span>
              <span style='color:{pnl_col};font-weight:700;'>${pnl_q:+,.2f}</span>
            </div>""", unsafe_allow_html=True)
        # Alert badge
        active_alerts = [a for a in st.session_state.get("price_alerts",[]) if not a.get("triggered")]
        if active_alerts:
            gold_col2 = C2["gold"]
            st.markdown(f"<div style='font-size:10px;color:{gold_col2};margin-top:4px;'>🔔 {len(active_alerts)} active alert(s)</div>", unsafe_allow_html=True)

    # Language selector  ── first so L is correct before nav
    lang_opts = list(LANGS.keys())
    new_lang  = st.selectbox("🌐 Language / اللغة", lang_opts,
                              index=lang_opts.index(st.session_state["lang"]),
                              key="lang_sel")
    if new_lang != st.session_state["lang"]:
        st.session_state["lang"] = new_lang
        st.session_state["nav"]  = LANGS[new_lang]["nav_dashboard"]
        st.rerun()

    L = LANGS[st.session_state["lang"]]
    nav = L["nav_dashboard"]  # single page version

    # ── API key (for Claude chatbot) ─────────────────────────────────────────
    if not get_api_key():
        with st.expander("🔑 " + ("مفتاح API للمستشار الذكي" if st.session_state["lang"].startswith("ال") or st.session_state["lang"].startswith("اردو") else "Anthropic API Key"), expanded=False):
            _ki = st.text_input(
                "Key",
                value=st.session_state.get("_api_key",""),
                type="password",
                placeholder="sk-ant-...",
                label_visibility="collapsed",
                help="Get free key: console.anthropic.com · Stored in session only"
            )
            if _ki:
                st.session_state["_api_key"] = _ki
                st.success("✓")
    else:
        st.markdown(f"<div style='font-size:10px;color:{C2['green']};padding:2px 4px;'>🟢 Claude API active · Unlimited chat</div>", unsafe_allow_html=True)

    # ── Single page: Dashboard only ─────────────────────────────────────────

    st.markdown("<div class='mansa-divider'></div>", unsafe_allow_html=True)

    # Quick settings
    unit_list = list(UNITS.keys())
    st.session_state["unit"] = st.selectbox(
        L["weight_unit"], unit_list, index=unit_list.index(st.session_state["unit"]))

    pur_list = list(PURITIES.keys())
    idx_p = pur_list.index(st.session_state["purity"]) if st.session_state["purity"] in pur_list else 2
    st.session_state["purity"] = st.selectbox(L["purity"], pur_list, index=idx_p)

    theme_list = list(THEMES.keys())
    new_theme  = st.selectbox(L["theme"], theme_list,
                              index=theme_list.index(st.session_state["theme"]))
    if new_theme != st.session_state["theme"]:
        st.session_state["theme"] = new_theme
        st.rerun()

    # Auto-refresh is on by default; user can pause it
    _ar_label = ("⏸ إيقاف التحديث التلقائي" if is_rtl() else "⏸ Pause auto-refresh")                 if st.session_state["auto_refresh"] else                 ("▶ تفعيل التحديث التلقائي" if is_rtl() else "▶ Enable auto-refresh")
    st.session_state["auto_refresh"] = st.checkbox(
        _ar_label, st.session_state["auto_refresh"])

    st.markdown("<div class='mansa-divider'></div>", unsafe_allow_html=True)
    ts = datetime.datetime.now().strftime("%H:%M:%S")

    # Mini gold sparkline in sidebar
    try:
        _sb_df = fetch_history("1mo","GC=F")
        if not _sb_df.empty:
            _sb_cl = find_col(_sb_df, ["Close","Close_GC=F"])
            _sb_dt = find_col(_sb_df, ["Date","Datetime"])
            if _sb_cl and _sb_dt:
                import plotly.graph_objects as _pgo
                _sb_fig = _pgo.Figure(_pgo.Scatter(
                    x=_sb_df[_sb_dt], y=_sb_df[_sb_cl],
                    line=dict(color=C2["gold"], width=2),
                    fill="tozeroy", fillcolor=rgba(C2["gold_dark"], 0.18),
                ))
                _sb_fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    height=70, margin=dict(l=0,r=0,t=0,b=0),
                    xaxis=dict(visible=False), yaxis=dict(visible=False),
                    showlegend=False,
                )
                st.plotly_chart(_sb_fig, use_container_width=True, config={"displayModeBar":False})
    except Exception:
        _log.debug("Suppressed %s", exc_info=True)
    st.markdown(f"""
    <div style='text-align:center;'>
      <span class='live-badge'><span class='live-dot'></span>
        <span class='live-text'>{L['live']} · {ts}</span></span>
    </div>
    <p style='text-align:center;font-family:{C['font_h']},serif;font-size:8px;
              color:{C2['dim']};margin-top:.8rem;letter-spacing:.1em;'>
      Yahoo Finance · ~15 min<br>{L['not_financial']}
    </p>""", unsafe_allow_html=True)

# ── Auto-refresh with visible countdown timer ────────────────────────────────
if "refresh_counter" not in st.session_state:
    st.session_state["refresh_counter"] = 60


# ── Auto-refresh via JavaScript (no CPU polling, no sleep loop) ──────────────
# When enabled: a silent JS timer fires after REFRESH_INTERVAL seconds,
# clears the price cache server-side, then reloads the page.
# The user sees a live badge update — no manual button needed anywhere.
_refresh_interval_ms = REFRESH_INTERVAL * 1000

if st.session_state["auto_refresh"]:
    # Inject a JS countdown that reloads the page after REFRESH_INTERVAL seconds
    # st.cache_data uses TTL so by the time the page reloads, fresh data is served.
    st.sidebar.markdown(f"""
    <div id="ar-ring" style='display:flex;align-items:center;gap:10px;
                              padding:6px 4px;'>
      <svg width="40" height="40" viewBox="0 0 40 40" id="ar-svg">
        <circle cx="20" cy="20" r="16" fill="none"
                stroke="{C['border2']}" stroke-width="3"/>
        <circle cx="20" cy="20" r="16" fill="none"
                stroke="{C['green']}" stroke-width="3"
                stroke-dasharray="100.5" stroke-dashoffset="0"
                stroke-linecap="round" transform="rotate(-90 20 20)"
                id="ar-arc"/>
        <text x="20" y="24" text-anchor="middle" font-family="monospace"
              font-size="9" fill="{C['green']}" font-weight="700"
              id="ar-txt">{REFRESH_INTERVAL}s</text>
      </svg>
      <div style='font-size:10px;color:{C["muted"]};'>
        <div style='color:{C["green"]};font-weight:700;font-size:9px;
                    letter-spacing:.1em;'>{"تحديث تلقائي" if L.get("dir")=="rtl" else "AUTO-REFRESH"}</div>
        <div id="ar-lbl">{"يُحدَّث خلال {REFRESH_INTERVAL}s" if L.get("dir")=="rtl"
                          else f"Refreshes in {REFRESH_INTERVAL}s"}</div>
      </div>
    </div>
    <script>
    (function() {{
      var total = {REFRESH_INTERVAL};
      var circ  = 2 * Math.PI * 16;   // 100.53
      var arc   = document.getElementById('ar-arc');
      var txt   = document.getElementById('ar-txt');
      var lbl   = document.getElementById('ar-lbl');
      var rem   = total;
      function tick() {{
        rem--;
        if (rem <= 0) {{
          window.location.reload();
          return;
        }}
        var pct  = rem / total;
        var dash = circ * (1 - pct);
        if (arc) arc.style.strokeDashoffset = dash;
        var col  = rem > 20 ? '{C["green"]}' : (rem > 10 ? '{C["gold"]}' : '{C["red"]}');
        if (arc) arc.style.stroke = col;
        if (txt) {{ txt.textContent = rem + 's'; txt.style.fill = col; }}
        if (lbl) lbl.textContent = '{("يُحدَّث خلال" if L.get("dir")=="rtl" else "Refreshes in")} ' + rem + 's';
      }}
      setInterval(tick, 1000);
    }})();
    </script>
    """, unsafe_allow_html=True)
    # Also pre-clear the cache so when JS reloads the page, fresh data is ready
    # (cache TTL handles this naturally, but explicit clear ensures it)
    if st.session_state.get("_refresh_pre_cleared") != int(datetime.datetime.now().minute):
        if st.session_state["refresh_counter"] <= 5:
            fetch_live.clear()
            st.session_state["_refresh_pre_cleared"] = int(datetime.datetime.now().minute)
    # Decrement counter for cache pre-clear trigger only (no sleep/rerun loop)
    st.session_state["refresh_counter"] = max(0, st.session_state["refresh_counter"] - 1)
    if st.session_state["refresh_counter"] <= 0:
        st.session_state["refresh_counter"] = REFRESH_INTERVAL
        fetch_live.clear()

# ── Shared live values ────────────────────────────────────────────────────────
live      = fetch_live()
g_ref     = live["gold"]["price"] if live["gold"]["price"] > 0 else _FALLBACK["gold"][0]
unit_cfg  = UNITS[st.session_state["unit"]]
pur_cfg   = PURITIES[st.session_state["purity"]]
U_FACTOR  = unit_cfg["factor"]
P_MULT    = pur_cfg["mult"]
U_SYM     = unit_cfg["symbol"]
P_LABEL   = pur_cfg["label"]
PM        = MARKETS[st.session_state["primary_mkt"]]
pm_price, pm_fx = mkt_price(g_ref, PM, st.session_state["purity"])
pm_change = live["gold"]["change"] * P_MULT * PM["unit_factor_from_oz"] * pm_fx
pm_col    = C["green"] if pm_change >= 0 else C["red"]
pm_arr    = "▲" if pm_change >= 0 else "▼"
tomorrow  = (datetime.date.today() + datetime.timedelta(days=1)).strftime("%d %b %Y")

# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL LIVE TICKER STRIP — shown on every page
# ══════════════════════════════════════════════════════════════════════════════
def render_ticker_strip():
    """Render the animated live-price ticker bar at the top of every page."""
    """Scrolling live price ticker rendered above every page."""
    ticker_items = [
        ("XAU/USD",  live["gold"],   "$",  "/oz"),
        ("XAG/USD",  live["silver"], "$",  "/oz"),
        ("WTI Oil",  live["oil"],    "$",  "/bbl"),
        ("S&P 500",  live["spx"],    "",   ""),
        ("DXY",      live["dxy"],    "",   ""),
        ("VIX",      live["vix"],    "",   ""),
        ("US 10Y",   live["us10y"],  "",   "%"),
        ("BTC/USD",  live["btc"],    "$",  ""),
        ("Platinum", live["plat"],   "$",  "/oz"),
    ]
    # Build ticker HTML items (doubled for seamless loop)
    items_html = ""
    for name, d, pfx, sfx in ticker_items:
        p   = d["price"]; pct = d["pct"]
        col = "#52D98A" if pct >= 0 else "#FF5555"
        arr = "▲" if pct >= 0 else "▼"
        is_gold = name == "XAU/USD"
        items_html += f"""
        <span class='tk-item {"tk-gold" if is_gold else ""}'>
          <span class='tk-name'>{name}</span>
          <span class='tk-price'>{pfx}{p:,.2f}{sfx}</span>
          <span class='tk-chg' style='color:{col};'>{arr}{abs(pct):.2f}%</span>
        </span>
        <span class='tk-sep'>◆</span>"""
    # Double for seamless infinite scroll
    full = items_html + items_html

    now_str = datetime.datetime.now().strftime("%H:%M:%S UTC")
    live_col = "#52D98A" if live["gold"].get("live", True) else "#F5C830"

    st.components.v1.html(f"""
    <style>
      @keyframes ticker-scroll {{
        0%   {{ transform:translateX(0); }}
        100% {{ transform:translateX(-50%); }}
      }}
      .tk-wrap {{
        width:100%; overflow:hidden; background:{C['bg2']};
        border-bottom:1px solid {C['gold']}33;
        display:flex; align-items:center;
        padding:0; position:relative;
        font-family:'JetBrains Mono','Share Tech Mono',monospace;
      }}
      .tk-label {{
        background:linear-gradient(135deg,{C['gold_dark']},{C['gold']});
        color:#050400; font-size:9px; font-weight:900;
        letter-spacing:.2em; padding:6px 12px;
        white-space:nowrap; flex-shrink:0; z-index:2;
        text-transform:uppercase;
      }}
      .tk-scroll-outer {{
        flex:1; overflow:hidden; position:relative;
      }}
      .tk-scroll-outer::before, .tk-scroll-outer::after {{
        content:''; position:absolute; top:0; bottom:0; width:40px;
        z-index:1; pointer-events:none;
      }}
      .tk-scroll-outer::before {{ left:0; background:linear-gradient(90deg,{C['bg2']},transparent); }}
      .tk-scroll-outer::after  {{ right:0; background:linear-gradient(-90deg,{C['bg2']},transparent); }}
      .tk-scroll {{
        display:flex; align-items:center;
        white-space:nowrap;
        animation:ticker-scroll 38s linear infinite;
      }}
      .tk-scroll:hover {{ animation-play-state:paused; }}
      .tk-item {{
        display:inline-flex; align-items:center; gap:6px;
        padding:6px 14px; font-size:11px;
      }}
      .tk-gold {{
        background:{C['gold']}14;
        border-radius:3px;
      }}
      .tk-name  {{ color:{C['muted']}; font-size:9px; letter-spacing:.1em; }}
      .tk-price {{ color:{C['gold_pale']}; font-weight:700; }}
      .tk-chg   {{ font-size:10px; }}
      .tk-sep   {{ color:{C['gold']}33; font-size:8px; margin:0 2px; }}
      .tk-ts    {{
        background:{C['bg2']}; color:{live_col};
        font-size:9px; padding:0 10px; flex-shrink:0;
        letter-spacing:.1em; white-space:nowrap;
        border-left:1px solid {C['border2']};
      }}
    </style>
    <div class='tk-wrap'>
      <div class='tk-label'>{'● مباشر' if L.get('dir')=='rtl' else '● LIVE'}</div>
      <div class='tk-scroll-outer'>
        <div class='tk-scroll'>{full}</div>
      </div>
      <div class='tk-ts'>⏱ {now_str}</div>
    </div>
    """, height=34, scrolling=False)

# Render ticker at top of every page
render_ticker_strip()

# ── Page header helper ────────────────────────────────────────────────────────
def ph(title: str, sub: str = "") -> None:
    """Render a consistent page header with title, optional subtitle, and a gold divider.
    
        Parameters
        ----------
        title : str
            Primary heading text (supports HTML entities).
        sub : str, optional
            Secondary subtitle rendered in italic muted text.
        """
    rtl = "direction:rtl;text-align:right;" if L["dir"]=="rtl" else ""
    st.markdown(f"""
    <h1 style='font-family:{C['font_h']},serif;font-size:26px;font-weight:900;
               color:{C['gold_pale']};letter-spacing:.06em;margin-bottom:2px;{rtl}'>{title}</h1>
    <p style='font-family:{C['font_b']},serif;font-size:14px;font-style:italic;
              color:{C['muted']};{rtl}'>{sub}</p>""", unsafe_allow_html=True)
    st.markdown("<div class='mansa-divider'></div>", unsafe_allow_html=True)

def stat_card(label: str, value: str, sub: str = "", col_override: Optional[str] = None) -> str:
    """Return the HTML string for a single stat card widget.
    
        Parameters
        ----------
        label : str
            Small uppercase label shown above the value.
        value : str
            Primary metric value (formatted string).
        sub : str, optional
            Small secondary annotation shown below the value.
        col_override : str, optional
            CSS colour override for the value text.
        """
    vc = col_override or C["gold_pale"]
    return f"""
    <div class='stat-card'>
      <div class='stat-label'>{label}</div>
      <div class='stat-value' style='color:{vc};'>{value}</div>
      {"<div style='font-size:11px;color:"+C['dim']+"';>"+sub+"</div>" if sub else ""}
    </div>"""

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
# ── Dashboard ────────────────────────────────────────────────────────────────
ph(f"{C['brand']}  {L['app_name']} · {L['gold_intelligence']}", L["real_time"])

# ── Live status + refresh ─────────────────────────────────────────────────
is_live_data = live["gold"].get("live", True) and live["gold"]["price"] > 0
use_ar = is_rtl()
db_c1, db_c2, db_c3 = st.columns([4, 2, 1])
with db_c1:
    if not is_live_data:
        st.warning("⚠️ تعذّر جلب الأسعار الحية — تُعرض أسعار تقريبية. اضغط 🔄 للمحاولة." if use_ar else
                   "⚠️ Live prices unavailable — showing estimated values. Press 🔄 to retry.")
    else:
        # Show which data source is active
        src = live["gold"].get("source", "yahoo")
        src_badge = ("🟢 Twelve Data · Real-time"
                     if src == "twelvedata"
                     else "🟡 Yahoo Finance · ~15 min delay")
        src_col  = C["green"] if src == "twelvedata" else C["gold"]
        st.markdown(
            f"<div style='font-size:11px;color:{src_col};padding-top:4px;'>"
            f"{src_badge} · {datetime.datetime.now().strftime('%H:%M:%S')} UTC"
            f"</div>",
            unsafe_allow_html=True,
        )
with db_c2:
    st.markdown(f"<div style='font-size:10px;color:{C['dim']};padding-top:6px;'>{(L['yf_delay'])}</div>", unsafe_allow_html=True)
with db_c3:
    # Manual refresh still available but auto-refresh handles it silently
    if st.button("🔄", key="dash_refresh_btn",
                 help=("تحديث يدوي" if use_ar else "Manual refresh"),
                 use_container_width=True):
        fetch_live.clear()
        fetch_stock.clear()
        st.session_state["refresh_counter"] = REFRESH_INTERVAL
        st.rerun()

st.markdown("<br>", unsafe_allow_html=True)

# ── Hero ──────────────────────────────────────────────────────────────────
h1, h2 = st.columns([3, 2], gap="medium")
with h1:
    gold_chg_col = C["green"] if live["gold"]["change"] >= 0 else C["red"]
    gold_arr     = "▲" if live["gold"]["change"] >= 0 else "▼"
    st.markdown(f"""
    <div class='hero-wrap'>
      <div class='stat-label'>{PM['flag']} {st.session_state['primary_mkt']} · {L['primary_market']}</div>
      <div class='hero-price'>{pm_price:,.3f}<span class='hero-unit'>{PM['currency']} / {PM['unit_label']}</span></div>
      <div class='hero-change' style='color:{pm_col};'>
        {pm_arr} {abs(pm_change):,.4f} ({live['gold']['pct']:+.2f}%)
      </div>
      <div style='margin-top:10px;'>
        <span class='purity-badge'>{P_LABEL} · {pur_cfg['fine']}‰</span>
        <span class='purity-badge'>{U_SYM}</span>
      </div>
      <div class='hero-meta'>{datetime.datetime.now().strftime('%d %b %Y · %H:%M')} UTC</div>
    </div>""", unsafe_allow_html=True)
with h2:
    spot_unit = g_ref * U_FACTOR * P_MULT
    st.markdown(f"""
    <div class='hero-wrap' style='height:100%;'>
      <div class='stat-label'>🌐 {L['spot_price']} · XAU/USD</div>
      <div class='hero-price' style='font-size:40px;'>${g_ref:,.2f}<span class='hero-unit'>USD/oz</span></div>
      <div class='hero-change' style='color:{gold_chg_col};font-size:13px;'>
        {gold_arr} ${abs(live['gold']['change']):,.2f} ({live['gold']['pct']:+.2f}%)
      </div>
      <div style='margin-top:12px;'>
        <div class='stat-label' style='margin-bottom:4px;'>{P_LABEL} · {U_SYM}</div>
        <div style='font-family:{C['font_m']},monospace;font-size:22px;color:{C['gold_hi']};'>
          ${spot_unit:,.5f}
        </div>
      </div>
      <div class='hero-meta'>24K ref: ${g_ref:,.2f} / oz t</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Live market strip ─────────────────────────────────────────────────────
st.markdown(f"<div class='section-label'>{L['market_overview']}</div>", unsafe_allow_html=True)
strip_data = [
    ("Silver",   live["silver"], "$", "/oz"),
    ("Crude Oil",live["oil"],    "$", "/bbl"),
    ("DXY",      live["dxy"],    "",  ""),
    ("VIX",      live["vix"],    "",  ""),
    ("US 10Y",   live["us10y"],  "",  "%"),
    ("Platinum", live["plat"],   "$", "/oz"),
]
scols = st.columns(len(strip_data))
for col, (name, d, pfx, sfx) in zip(scols, strip_data):
    p   = d["price"]; pct = d["pct"]; ch = d["change"]
    pct_col = C["green"] if pct >= 0 else C["red"]
    arr_s   = "▲" if pct >= 0 else "▼"
    with col:
        st.markdown(f"""
        <div class='ticker-card'>
          <div class='ticker-name'>{name}</div>
          <div class='ticker-price'>{pfx}{p:,.2f}{sfx}</div>
          <div class='ticker-chg' style='color:{pct_col};'>{arr_s} {pct:+.2f}%</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Live market snapshot table ────────────────────────────────────────────
st.markdown(f"<div class='section-label'>{L['live_snapshot']}</div>", unsafe_allow_html=True)
mkt_table_rows = [
    ("XAU/USD — Gold",   live["gold"],   "$", "/oz",  "🥇"),
    ("XAG/USD — Silver", live["silver"], "$", "/oz",  "🪙"),
    ("WTI Crude Oil",    live["oil"],    "$", "/bbl", "🛢️"),
    ("S&P 500",          live["spx"],    "",  "pts",  "📈"),
    ("USD Index (DXY)",  live["dxy"],    "",  "",     "💵"),
    ("VIX Fear Index",   live["vix"],    "",  "",     "😨"),
    ("US 10Y Yield",     live["us10y"],  "",  "%",    "🏦"),
    ("Bitcoin",          live["btc"],    "$", "",     "₿"),
    ("Platinum",         live["plat"],   "$", "/oz",  "⬡"),
]
tbl_html = f"""<table style='width:100%;border-collapse:collapse;font-family:{C['font_m']},monospace;font-size:13px;'>
  <thead><tr style='border-bottom:1px solid {C['border2']};'>
    <th style='text-align:left;padding:8px 10px;font-size:9px;letter-spacing:.2em;color:{C['muted']};'>{L['col_asset']}</th>
    <th style='text-align:right;padding:8px 10px;font-size:9px;letter-spacing:.2em;color:{C['muted']};'>{L['col_price']}</th>
    <th style='text-align:right;padding:8px 10px;font-size:9px;letter-spacing:.2em;color:{C['muted']};'>{L['col_change']}</th>
    <th style='text-align:right;padding:8px 10px;font-size:9px;letter-spacing:.2em;color:{C['muted']};'>%</th>
    <th style='text-align:center;padding:8px 10px;font-size:9px;color:{C['muted']};'>{L['col_status']}</th>
  </tr></thead><tbody>"""
for name, d, pfx, sfx, icon in mkt_table_rows:
    p = d["price"]; ch = d["change"]; pct = d["pct"]; is_lv = d.get("live", True)
    ch_col = C["green"] if ch >= 0 else C["red"]
    arr    = "▲" if ch >= 0 else "▼"
    bar_w  = min(abs(pct)*8, 100)
    badge  = f"<span style='color:{C['green']};font-size:9px;'>🟢 Live</span>" if is_lv else f"<span style='color:{C['gold']};font-size:9px;'>🟡 Est.</span>"
    tbl_html += f"""<tr style='border-bottom:1px solid {C['border']}22;'>
      <td style='padding:10px;color:{C['text']};'><span style='font-size:16px;margin-right:8px;'>{icon}</span>{name}</td>
      <td style='text-align:right;padding:10px;color:{C['gold_pale']};font-weight:700;font-size:15px;'>{pfx}{p:,.3f}{sfx}</td>
      <td style='text-align:right;padding:10px;color:{ch_col};'>{arr} {pfx}{abs(ch):,.3f}</td>
      <td style='text-align:right;padding:10px;'>
        <div style='display:flex;align-items:center;justify-content:flex-end;gap:6px;'>
          <div style='width:50px;height:4px;background:{C['border']};border-radius:2px;'>
            <div style='width:{bar_w:.0f}%;height:100%;background:{ch_col};border-radius:2px;'></div>
          </div>
          <span style='color:{ch_col};min-width:52px;text-align:right;'>{pct:+.2f}%</span>
        </div>
      </td>
      <td style='text-align:center;padding:10px;'>{badge}</td>
    </tr>"""
tbl_html += "</tbody></table>"
st.markdown(f"<div style='background:{C['card2']};border:1px solid {C['border2']};border-radius:6px;overflow:hidden;'>{tbl_html}</div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Key stats ─────────────────────────────────────────────────────────────
st.markdown(f"<div class='section-label'>{L['key_stats']}</div>", unsafe_allow_html=True)
@st.cache_data(ttl=CACHE_TTL_HISTORY * 12)
def get_52w():
    """Return the 52-week high and low for gold (XAU/USD).
    
        Returns
        -------
        tuple[float, float]
            *(high, low)* in USD per troy ounce.
        """
    df = fetch_history("1y","GC=F")
    if df.empty: return None, None, None
    cl = find_col(df,["Close","Close_GC=F"])
    if not cl: return None, None, None
    c = df[cl].dropna()
    return float(c.max()), float(c.min()), float(c.mean())
hi52, lo52, avg52 = get_52w()
ytd_ret = (g_ref / avg52 - 1) * 100 if avg52 else 0
gsr     = g_ref / live["silver"]["price"] if live["silver"]["price"] > 0 else 0
gor     = g_ref / live["oil"]["price"]    if live["oil"]["price"]    > 0 else 0
k1,k2,k3,k4,k5,k6 = st.columns(6)
for col, lbl, val in [
    (k1, L["wk52_high"],   f"${hi52:,.0f}"   if hi52  else "—"),
    (k2, L["wk52_low"],    f"${lo52:,.0f}"   if lo52  else "—"),
    (k3, L["wk52_avg"],    f"${avg52:,.0f}"  if avg52 else "—"),
    (k4, L["ytd_return"],  f"{ytd_ret:+.1f}%"),
    (k5, L["gold_silver"], f"{gsr:.1f}x"),
    (k6, L["gold_oil"],    f"{gor:.1f}x"),
]:
    with col:
        st.markdown(f"""<div class='stat-card' style='text-align:center;'>
          <div class='stat-label'>{lbl}</div>
          <div class='stat-value' style='font-size:15px;'>{val}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── All purities table ────────────────────────────────────────────────────
if st.session_state.get("show_purity_table", True):
    st.markdown(f"<div class='section-label'>{L['all_purities']} · {PM['flag']} {st.session_state['primary_mkt']}</div>", unsafe_allow_html=True)
    pur_rows = []
    for pn, pc2 in PURITIES.items():
        pv, _ = mkt_price(g_ref, PM, pn)
        pur_rows.append({
            ("العيار" if use_ar else "Karat"): pc2["label"], "Fineness": f"{pc2['fine']}‰",
            f"{PM['currency']}/{PM['unit_label']}": f"{pv:,.4f}",
            "USD/oz": f"${g_ref * pc2['mult']:,.2f}",
        })
    st.dataframe(pd.DataFrame(pur_rows), use_container_width=True, hide_index=True)

# ── Stocks strip ──────────────────────────────────────────────────────────
active_stks = st.session_state.get("active_stocks", ["GLD","SLV","NEM","GOLD","WPM"])
if active_stks:
    st.markdown(f"<div class='section-label'>{L['stocks_indices']}</div>", unsafe_allow_html=True)
    stk_cols = st.columns(len(active_stks))
    for col, stk in zip(stk_cols, active_stks):
        sd = fetch_stock(stk)
        sc2 = C["green"] if sd["pct"] >= 0 else C["red"]
        sa  = "▲" if sd["pct"] >= 0 else "▼"
        with col:
            st.markdown(f"""
            <div class='ticker-card'>
              <div class='ticker-name'>{stk}</div>
              <div class='ticker-price'>${sd['price']:,.2f}</div>
              <div class='ticker-chg' style='color:{sc2};'>{sa} {sd['pct']:+.2f}%</div>
            </div>""", unsafe_allow_html=True)


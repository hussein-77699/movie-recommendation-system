import os
import sys

# إضافة مسار المجلد utils إلى نظام المسارات
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils'))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import joblib
from datetime import datetime
import re
import ast
import os

# Utilities
from utils.data_loader import load_imdb_data
from utils.data_preprocessor import DataPreprocessor
from utils.recommender import AdvancedMovieRecommender
from utils.predictor import AdvancedMoviePredictor
from utils.analytics import AnalyticsEngine
from utils.actor_director_predictor import ActorDirectorPredictor
from utils.advanced_predictor import AdvancedFuturePredictor
from utils.simulation_engine import RealTimeSimulationEngine


# إعداد صفحة Streamlit
st.set_page_config(
    page_title="🎬 نظام توصيات وتنبؤ الأفلام المتقدم",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# تحميل الأنماط المخصصة مع دعم الوضع الداكن
def load_css(theme='light', font_size='medium'):
    """تحميل CSS مع ديناميكية للوضع الداكن والفاتح"""
    
    # قيم افتراضية في حالة الخطأ
    try:
        theme = st.session_state.theme if hasattr(st.session_state, 'theme') else 'light'
        font_size = st.session_state.font_size if hasattr(st.session_state, 'font_size') else 'medium'
    except:
        theme = 'light'
        font_size = 'medium'
    
    if theme == 'dark':
        background_color = "#0e1117"
        text_color = "#fafafa"
        card_background = "#262730"
        border_color = "#555555"
    else:
        background_color = "#ffffff"
        text_color = "#000000"
        card_background = "#f8f9fa"
        border_color = "#dee2e6"
    
    # أحجام الخطوط
    font_sizes = {
        'small': '0.8rem',
        'medium': '1rem',
        'large': '1.2rem'
    }
    
    current_font_size = font_sizes.get(font_size, '1rem')
    
    st.markdown(f"""
    <style>
    /* الأنماط الأساسية */
    .stApp {{
        background-color: {background_color};
        color: {text_color};
    }}
    
    .main-header {{
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }}
    
    .feature-card {{
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        padding: 20px;
        margin: 10px 0;
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }}
    
    .prediction-result {{
        background: {card_background};
        border-radius: 10px;
        padding: 20px;
        margin: 15px 0;
        border-left: 5px solid #667eea;
        color: {text_color};
    }}
    
    .metric-card {{
        background: {card_background};
        border-radius: 10px;
        padding: 15px;
        margin: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        color: {text_color};
        border: 1px solid {border_color};
    }}
    
    .movie-card {{
        background: {card_background};
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        border-left: 4px solid #667eea;
        color: {text_color};
        border: 1px solid {border_color};
    }}
    
    .movie-item {{
        background: {card_background};
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        transition: transform 0.3s ease;
        color: {text_color};
        border: 1px solid {border_color};
    }}
    
    .movie-item:hover {{
        transform: translateY(-5px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }}
    
    .success-prediction {{ 
        background-color: #d4edda; 
        border-left: 5px solid #28a745; 
        color: #000000;
    }}
    .warning-prediction {{ 
        background-color: #fff3cd; 
        border-left: 5px solid #ffc107; 
        color: #000000;
    }}
    .danger-prediction {{ 
        background-color: #f8d7da; 
        border-left: 5px solid #dc3545; 
        color: #000000;
    }}
    
    /* أحجام الخطوط */
    body {{
        font-size: {current_font_size} !important;
    }}
    
    .custom-settings {{
        background: {card_background};
        padding: 20px;
        border-radius: 10px;
        margin: 15px 0;
        border: 1px solid {border_color};
    }}
    
    /* تحسينات التنسيق */
    .movie-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
        gap: 20px;
        margin: 20px 0;
    }}
    
    .movie-title {{
        font-size: 1.2rem;
        font-weight: bold;
        margin-bottom: 8px;
        color: #1f77b4;
    }}
    
    .movie-info {{
        display: flex;
        justify-content: space-between;
        margin-bottom: 8px;
    }}
    
    .movie-genres {{
        color: #666;
        font-size: 0.9rem;
        margin-bottom: 10px;
    }}
    
    /* تحسينات للوضع الداكن */
    .dark-text {{ color: {text_color} !important; }}
    .dark-bg {{ background-color: {background_color} !important; }}
    
    </style>
    """, unsafe_allow_html=True)
load_css()

# دالة لتحميل الصور من الإنترنت كبديل
# دالة لتحميل الصور من الإنترنت كبديل
def get_movie_poster(movie_title, year=None):
    """الحصول على poster افتراضي بناءً على نوع الفيلم"""
    colors = ['667eea', '764ba2', 'f093fb', '4facfe', '00f2fe']
    color = np.random.choice(colors)
    text = f"🎬 {movie_title[:15]}..." if len(movie_title) > 15 else f"🎬 {movie_title}"
    if year:
        text += f" ({year})"
    return f"https://via.placeholder.com/300x450/{color}/ffffff?text={text}"

# تحميل البيانات والنماذج
@st.cache_data
def load_data():
    """تحميل البيانات من ملف IMDB"""
    try:
        df = load_imdb_data()
        preprocessor = DataPreprocessor()
        processed_df = preprocessor.preprocess_data(df)
        return df, processed_df
    except Exception as e:
        st.error(f"❌ خطأ في تحميل البيانات: {e}")
        return None, None

@st.cache_resource(show_spinner=False)
def load_models():
    """تحميل النماذج المدربة مع إمكانية التحديث"""
    try:
        from utils.recommender import AdvancedMovieRecommender
        from utils.predictor import AdvancedMoviePredictor
        from utils.analytics import AnalyticsEngine
        from utils.actor_director_predictor import ActorDirectorPredictor
        from utils.advanced_predictor import AdvancedFuturePredictor
        from utils.simulation_engine import RealTimeSimulationEngine
        
        recommender = AdvancedMovieRecommender()
        predictor = AdvancedMoviePredictor()
        analytics = AnalyticsEngine()
        actor_director_predictor = ActorDirectorPredictor()
        future_predictor = AdvancedFuturePredictor()
        simulation_engine = RealTimeSimulationEngine()
        
        return recommender, predictor, analytics, actor_director_predictor, future_predictor, simulation_engine
        
    except Exception as e:
        print(f"❌ خطأ في تحميل النماذج: {e}")
        # العودة إلى النماذج الأساسية
        return create_fallback_models()
    
def create_fallback_predictor():
    """إنشاء متنبئ بديل في حالة الخطأ"""
    class FallbackPredictor:
        def analyze_user_preferences(self, user_preferences, df):
            return {
                'favorite_genres': user_preferences.get('favorite_genres', []),
                'preferred_rating': user_preferences.get('min_rating', 7.0),
                'user_type': 'general'
            }
        
        def generate_personalized_predictions(self, user_analysis, df):
            return [{
                'type': 'info',
                'message': 'نظام التنبؤات قيد التطوير حالياً',
                'confidence': 50
            }]
        
        # إضافة الدوال الأخرى المطلوبة...
    
    return FallbackPredictor()

def create_fallback_models():
    """إنشاء نماذج بديلة في حالة فشل التحميل"""
    from utils.recommender import AdvancedMovieRecommender
    from utils.predictor import AdvancedMoviePredictor
    from utils.analytics import AnalyticsEngine
    from utils.actor_director_predictor import ActorDirectorPredictor
    
    recommender = AdvancedMovieRecommender()
    predictor = AdvancedMoviePredictor()
    analytics = AnalyticsEngine()
    actor_director_predictor = ActorDirectorPredictor()
    future_predictor = create_fallback_predictor()
    simulation_engine = RealTimeSimulationEngine()
    
    return recommender, predictor, analytics, actor_director_predictor, future_predictor, simulation_engine
# تهيئة حالة الجلسة
def initialize_session_state():
    """تهيئة كاملة لحالة الجلسة"""
    # التفضيلات الأساسية
    if 'user_preferences' not in st.session_state:
        st.session_state.user_preferences = {
            'favorite_genres': [],
            'min_rating': 7.0,
            'min_year': 2000,
            'favorite_actors': [],
            'favorite_directors': []
        }

    if 'recommendations' not in st.session_state:
        st.session_state.recommendations = None

    if 'prediction_result' not in st.session_state:
        st.session_state.prediction_result = None

    if 'actor_prediction_result' not in st.session_state:
        st.session_state.actor_prediction_result = None

    if 'director_prediction_result' not in st.session_state:
        st.session_state.director_prediction_result = None

    if 'viewed_movies' not in st.session_state:
        st.session_state.viewed_movies = []

    # إعدادات التخصيص - الإصلاح هنا
    if 'theme' not in st.session_state:
        st.session_state.theme = 'light'

    if 'font_size' not in st.session_state:
        st.session_state.font_size = 'medium'

    if 'recommendation_count' not in st.session_state:
        st.session_state.recommendation_count = 10

    if 'image_quality' not in st.session_state:
        st.session_state.image_quality = 'متوسطة'

    if 'compared_movies' not in st.session_state:
        st.session_state.compared_movies = []

    if 'user_profile' not in st.session_state:
        st.session_state.user_profile = {
            'name': 'مستخدم',
            'joined_date': datetime.now().strftime('%Y-%m-%d'),
            'preferences_updated': datetime.now().strftime('%Y-%m-%d')
        }

    if 'personalized_predictions' not in st.session_state:
        st.session_state.personalized_predictions = {}

    if 'last_update_type' not in st.session_state:
        st.session_state.last_update_type = "عادية"


# تطبيق الإعدادات
def apply_settings():
    """تطبيق الإعدادات المختارة"""
    theme = st.session_state.theme
    font_size = st.session_state.font_size
    
    # تطبيق الوضع الداكن/الفاتح
    if theme == 'dark':
        st.markdown('<div class="dark-mode">', unsafe_allow_html=True)
    else:
        st.markdown('<div class="light-mode">', unsafe_allow_html=True)
    
    # تطبيق حجم الخط
    font_class = f"font-{font_size}"
    st.markdown(f'<div class="{font_class}">', unsafe_allow_html=True)

# الواجهة الرئيسية
def main():
    # تهيئة حالة الجلسة أولاً
    initialize_session_state()
    
    # تطبيق الإعدادات الحالية أولاً بشكل آمن
    try:
        theme = st.session_state.theme
        font_size = st.session_state.font_size
    except AttributeError:
        # إذا حدث خطأ، استخدم القيم الافتراضية
        st.session_state.theme = 'light'
        st.session_state.font_size = 'medium'
        theme = 'light'
        font_size = 'medium'
    
    load_css(theme, font_size)
    
    

    
    # تطبيق الإعدادات الحالية أولاً
    load_css(st.session_state.theme, st.session_state.font_size)
    
    st.markdown('<h1 class="main-header">🎬 نظام توصيات وتنبؤ الأفلام المتقدم</h1>', unsafe_allow_html=True)
    
    # تحميل البيانات والنماذج
    raw_df, processed_df = load_data()
    recommender, predictor, analytics, actor_director_predictor, future_predictor, simulation_engine = load_models()
    
    if raw_df is None or processed_df is None:
        st.error("تعذر تحميل البيانات. يرجى التأكد من وجود ملف imdb.csv في المجلد الصحيح.")
        return
    
    # شريط التنقل الجانبي المحسن
    # شريط التنقل الجانبي المحسن
    with st.sidebar:
        st.markdown("## 🎯 القائمة الرئيسية")
    
        menu_option = st.selectbox(
            "اختر القسم:",
            ["🏠 الصفحة الرئيسية", "📊 لوحة التحكم", "🎯 نظام التوصيات المتقدم", 
             "🔮 تنبؤ الفيلم الجديد", "🎭 تنبؤ الممثلين والمخرجين", "📈 التنبؤات المتقدمة",
             "👤 الملف الشخصي", "⚖️ مقارنة الأفلام", "⚙️ الإعدادات", "ℹ️ حول النظام"],
            key="main_menu_select"
        )
    
        st.markdown("---")
        st.markdown("### 📈 إحصائيات سريعة")
    
        if processed_df is not None:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("إجمالي الأفلام", f"{len(processed_df):,}")
                st.metric("أعلى تقييم", f"{processed_df['rating'].max():.1f}")
            with col2:
                st.metric("متوسط التقييم", f"{processed_df['rating'].mean():.1f}")
                st.metric("أحدث فيلم", int(processed_df['year'].max()))
    
        st.markdown("---")
    
        # بحث متقدم واحد فقط
                st.markdown("### 🔍 بحث متقدم")
        search_query = st.text_input(
            "ابحث عن فيلم، نوع، ممثل، أو مخرج...",
            key="main_search_input",
            placeholder="مثال: Leonardo أو Action أو Inception"
        ) 

        if search_query and processed_df is not None:
            with st.spinner("🔍 جاري البحث في قاعدة البيانات..."):
                try:
                    # استخدام البحث المتقدم الجديد
                    search_results = advanced_search(processed_df, search_query)
            
                    if not search_results.empty:
                        st.success(f"✅ تم العثور على {len(search_results)} نتيجة")
                
                        for idx, (_, movie) in enumerate(search_results.iterrows()):
                            # إنشاء بطاقة نتيجة بحث
                            with st.container():
                                st.markdown('<div class="movie-card">', unsafe_allow_html=True)
                          
                                col1, col2 = st.columns([1, 3])
                        
                                with col1:
                                    poster_url = get_movie_poster(movie.get('title', ''), movie.get('year'))
                                    st.image(poster_url, use_container_width=True)
                        
                                with col2:
                                    st.write(f"**🎬 {movie.get('title', 'N/A')}** ({movie.get('year', 'N/A')})")
                                    st.write(f"⭐ **التقييم:** {movie.get('rating', 'N/A')}")
                            
                                   # عرض المعلومات الإضافية
                                    if 'genre' in movie and movie.get('genre'):
                                        st.write(f"🎭 **النوع:** {movie.get('genre', 'N/A')}")
                            
                                    if 'director' in movie and movie.get('director'):
                                        st.write(f"🎥 **المخرج:** {movie.get('director', 'N/A')}")
                            
                                    if 'cast' in movie and movie.get('cast'):
                                        # عرض أول 3 ممثلين فقط
                                        cast_list = str(movie['cast']).split(',')[:3]
                                        st.write(f"👥 **طاقم التمثيل:** {', '.join(cast_list)}")
                            
                                    # أزرار التفاعل
                                    col_btn1, col_btn2, col_btn3 = st.columns(3)
                                    with col_btn1:
                                        if st.button("عرض التفاصيل", key=f"search_details_{idx}", use_container_width=True):
                                            show_movie_details(movie)
                                    with col_btn2:
                                        if st.button("إضافة للمشاهدة", key=f"search_watch_{idx}", use_container_width=True):
                                            add_to_viewed(movie.to_dict())
                                    with col_btn3:
                                        if st.button("مقارنة", key=f"search_compare_{idx}", use_container_width=True):
                                            add_to_comparison(movie)
                        
                                st.markdown('</div>', unsafe_allow_html=True)
                                st.markdown("---")
                    else:
                        st.warning("⚠️ لم يتم العثور على نتائج مطابقة")
                        st.info("""
                        **💡 جرب هذه الخطوات:**
                        - اكتب جزء من اسم الممثل أو المخرج
                        - ابحث بنوع الفيلم (مثل: Action, Drama)
                        - استخدم الكلمات الإنجليزية للبحث في الأفلام العالمية
                        """)
                        
                except Exception as e:
                    st.error(f"❌ خطأ في البحث: {str(e)}")
                  # البحث البسيط كبديل
                    st.info("🔄 جرب البحث البسيط...")
                    try:
                       # إنشاء أقنعة بحث آمنة
                        title_mask = pd.Series([False] * len(processed_df))
                        cast_mask = pd.Series([False] * len(processed_df))
                        director_mask = pd.Series([False] * len(processed_df))
        
                       # البحث في العنوان
                        if 'title' in processed_df.columns:
                            try:
                                title_mask = processed_df['title'].astype(str).str.contains(search_query, case=False, na=False)
                            except:
                                title_mask = pd.Series([False] * len(processed_df))
         
                         # البحث في طاقم التمثيل
                        if 'cast' in processed_df.columns:
                            try:
                                cast_mask = processed_df['cast'].astype(str).str.contains(search_query, case=False, na=False)
                            except:
                                cast_mask = pd.Series([False] * len(processed_df))
        
                        # البحث في المخرجين
                        if 'director' in processed_df.columns:
                            try:
                                director_mask = processed_df['director'].astype(str).str.contains(search_query, case=False, na=False)
                            except:
                                director_mask = pd.Series([False] * len(processed_df))
        
                        # تطبيق البحث
                        simple_results = processed_df[title_mask | cast_mask | director_mask].head(10)
        
                        if not simple_results.empty:
                            st.success(f"✅ تم العثور على {len(simple_results)} نتيجة بالبحث البسيط")
            
                            for idx, (_, movie) in enumerate(simple_results.iterrows()):
                                with st.container():
                                    st.markdown('<div class="movie-card">', unsafe_allow_html=True)
                    
                                    col1, col2 = st.columns([1, 3])
                    
                                    with col1:
                                        poster_url = get_movie_poster(movie.get('title', ''), movie.get('year'))
                                        st.image(poster_url, use_container_width=True)
                    
                                    with col2:
                                        st.write(f"**🎬 {movie.get('title', 'N/A')}** ({movie.get('year', 'N/A')})")
                                        st.write(f"⭐ **التقييم:** {movie.get('rating', 'N/A')}")
                        
                                        if 'genre' in movie and movie.get('genre'):
                                            st.write(f"🎭 **النوع:** {movie.get('genre', 'N/A')}")
                        
                                        if 'director' in movie and movie.get('director'):
                                            st.write(f"🎥 **المخرج:** {movie.get('director', 'N/A')}")
                        
                                        # أزرار التفاعل
                                        col_btn1, col_btn2 = st.columns(2)
                                        with col_btn1:
                                            if st.button("عرض التفاصيل", key=f"simple_details_{idx}", use_container_width=True):
                                                show_movie_details(movie)
                                        with col_btn2:
                                            if st.button("إضافة للمشاهدة", key=f"simple_watch_{idx}", use_container_width=True):
                                                add_to_viewed(movie.to_dict())
                    
                                    st.markdown('</div>', unsafe_allow_html=True)
                                    st.markdown("---")
                        else:
                            st.warning("⚠️ لم يتم العثور على نتائج حتى بالبحث البسيط")
            
                    except Exception as simple_error:
                            st.error(f"❌ خطأ في البحث البسيط أيضاً: {str(simple_error)}")
                            st.info("""
                                **🔧 قد تكون المشكلة في البيانات. جرب:**
                                - البحث بأسماء أخرى
                                - التأكد من كتابة الاسم بشكل صحيح
                                - تجربة أنواع أفلام مختلفة
                                """)
    
    # توجيه إلى الوحدة المحددة
    if menu_option == "🏠 الصفحة الرئيسية":
        show_homepage(processed_df)
    elif menu_option == "📊 لوحة التحكم":
        show_dashboard(processed_df, analytics)
    elif menu_option == "🎯 نظام التوصيات المتقدم":
        show_advanced_recommendations(processed_df, recommender)
    elif menu_option == "🔮 تنبؤ الفيلم الجديد":
        show_movie_prediction_engine(processed_df, predictor)
    elif menu_option == "🎭 تنبؤ الممثلين والمخرجين":
        show_actor_director_prediction(processed_df, actor_director_predictor)
    elif menu_option == "📈 التنبؤات المتقدمة":
        show_advanced_predictions(processed_df, future_predictor, simulation_engine, st.session_state.user_preferences)
    elif menu_option == "👤 الملف الشخصي":
        show_user_profile()
    elif menu_option == "⚖️ مقارنة الأفلام":
        show_movie_comparison(processed_df)
    elif menu_option == "⚙️ الإعدادات":
        show_settings()
    elif menu_option == "ℹ️ حول النظام":
        show_about()

def show_homepage(df):
    """عرض الصفحة الرئيسية"""
    st.markdown("""
    ## 🎉 مرحباً بك في نظام توصيات وتنبؤ الأفلام المتقدم!
    
    نظام ذكي يستخدم تقنيات الذكاء الاصطناعي لتقديم توصيات أفلام مخصصة وتنبؤات دقيقة.
    """)
    
    # أقسام الميزات
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        st.markdown("### 🎯 توصيات ذكية")
        st.markdown("- توصيات مخصصة بناءً على تفضيلاتك")
        st.markdown("- خوارزميات متقدمة للتعلم الآلي")
        st.markdown("- تحديث في الوقت الحقيقي")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        st.markdown("### 📊 تحليلات متقدمة")
        st.markdown("- رسوم بيانية تفاعلية")
        st.markdown("- إحصائيات مفصلة")
        st.markdown("- مقارنات بين الأفلام")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        st.markdown("### 🔮 تنبؤات دقيقة")
        st.markdown("- تنبؤ تقييم الأفلام الجديدة")
        st.markdown("- تنبؤ نجاح الممثلين والمخرجين")
        st.markdown("- تحليل عوامل النجاح")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # قسم الأفلام الأعلى تقييماً
    st.markdown("## 🎬 الأفلام الأعلى تقييماً")
    
    if df is not None and not df.empty:
        top_movies = df.nlargest(6, 'rating')
        
        # استخدام شبكة متجاوبة لعرض الأفلام
        st.markdown('<div class="movie-grid">', unsafe_allow_html=True)
        cols = st.columns(3)
        
        for i, (idx, movie) in enumerate(top_movies.iterrows()):
            with cols[i % 3]:
                show_movie_card(movie, f"home_{idx}")
        
        st.markdown('</div>', unsafe_allow_html=True)

def show_movie_card(movie, key_prefix):
    """عرض بطاقة فيلم بشكل جميل"""
    with st.container():
        st.markdown('<div class="movie-item">', unsafe_allow_html=True)
        
        # صورة الفيلم
        poster_url = get_movie_poster(movie['title'], movie.get('year'))
        st.image(poster_url, use_column_width=True)
        
        # عنوان الفيلم
        st.markdown(f'<div class="movie-title">{movie["title"]}</div>', unsafe_allow_html=True)
        
        # المعلومات الأساسية
        st.markdown('<div class="movie-info">', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"⭐ **{movie.get('rating', 'N/A')}**")
        with col2:
            st.write(f"📅 **{movie.get('year', 'N/A')}**")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # الأنواع
        genres = movie.get('genre', '')
        if genres:
            st.markdown(f'<div class="movie-genres">🎭 {genres}</div>', unsafe_allow_html=True)
        
        # أزرار التفاعل
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("عرض التفاصيل", key=f"{key_prefix}_details", use_column_width=True):
                show_movie_details(movie)
        with col_btn2:
            if st.button("إضافة للمشاهدة", key=f"{key_prefix}_watch", use_column_width=True):
                if movie not in st.session_state.viewed_movies:
                    st.session_state.viewed_movies.append(movie)
                    st.success("✅ تمت الإضافة إلى سجل المشاهدة!")
        
        st.markdown('</div>', unsafe_allow_html=True)
def advanced_search(df, query):
    """بحث متقدم في جميع الحقول النصية"""
    if df is None or df.empty or not query:
        return pd.DataFrame()
    
    try:
        query = query.lower().strip()
        
        # قائمة الحقول التي سنبحث فيها
        search_columns = ['title', 'genre', 'cast', 'director', 'country', 'language']
        
        # فلتر للحقول الموجودة في DataFrame
        available_columns = [col for col in search_columns if col in df.columns]
        
        # إنشاء mask للبحث في جميع الحقول
        mask = pd.Series([False] * len(df))
        
        for column in available_columns:
            # البحث في كل عمود
            column_mask = df[column].astype(str).str.lower().str.contains(query, na=False)
            mask = mask | column_mask
        
        # البحث الإضافي في cast و director بشكل منفصل للكلمات
        if 'cast' in df.columns:
            # تقسيم cast إلى كلمات فردية
            cast_mask = df['cast'].astype(str).apply(
                lambda x: any(query in name.lower().strip() for name in x.split(',')) 
                if pd.notna(x) else False
            )
            mask = mask | cast_mask
        
        if 'director' in df.columns:
            # تقسيم director إلى كلمات فردية
            director_mask = df['director'].astype(str).apply(
                lambda x: any(query in name.lower().strip() for name in x.split(',')) 
                if pd.notna(x) else False
            )
            mask = mask | director_mask
        
        # البحث في genre بشكل منفصل
        if 'genre' in df.columns:
            genre_mask = df['genre'].astype(str).apply(
                lambda x: any(query in genre.lower().strip() for genre in x.split(',')) 
                if pd.notna(x) else False
            )
            mask = mask | genre_mask
        
        # تطبيق البحث
        results = df[mask]
        
        # ترتيب النتائج حسب الأهمية
        if not results.empty:
            # إضافة عمود للأهمية للترتيب
            results = results.copy()
            results['search_score'] = 0
            
            # إعطاء وزن أعلى للعناوين
            title_matches = results['title'].astype(str).str.lower().str.contains(query, na=False)
            results.loc[title_matches, 'search_score'] += 3
            
            # وزن متوسط للممثلين والمخرجين
            cast_matches = results['cast'].astype(str).apply(
                lambda x: any(query in name.lower().strip() for name in x.split(',')) 
                if pd.notna(x) else False
            )
            results.loc[cast_matches, 'search_score'] += 2
            
            director_matches = results['director'].astype(str).apply(
                lambda x: any(query in name.lower().strip() for name in x.split(',')) 
                if pd.notna(x) else False
            )
            results.loc[director_matches, 'search_score'] += 2
            
            # وزن أقل للأنواع
            genre_matches = results['genre'].astype(str).apply(
                lambda x: any(query in genre.lower().strip() for genre in x.split(',')) 
                if pd.notna(x) else False
            )
            results.loc[genre_matches, 'search_score'] += 1
            
            # ترتيب حسب النقاط ثم التقييم
            results = results.sort_values(['search_score', 'rating'], ascending=[False, False])
        
        return results.head(20)  # إرجاع أفضل 20 نتيجة
        
    except Exception as e:
        print(f"Search error: {e}")
        return pd.DataFrame()
def show_movie_details(movie):
    """عرض تفاصيل الفيلم بشكل متجاوب"""
    try:
        # استخدام expander لعرض التفاصيل
        with st.expander(f"🎬 تفاصيل الفيلم: {movie['title']}", expanded=True):
            col1, col2 = st.columns([1, 2])
            
            with col1:
                poster_url = get_movie_poster(movie['title'], movie.get('year'))
                st.image(poster_url, use_container_width=True)  # الإصلاح هنا
            
            with col2:
                st.markdown("### 📊 المعلومات الأساسية")
                
                # استخدام شبكة متجاوبة للمعلومات
                info_cols = st.columns(2)
                
                with info_cols[0]:
                    rating = movie.get('rating', 'N/A')
                    st.metric("التقييم", f"{rating} ⭐" if rating != 'N/A' else 'N/A')
                with info_cols[1]:
                    year = movie.get('year', 'N/A')
                    st.metric("السنة", year)
                
                # صف ثاني من المعلومات
                info_cols2 = st.columns(2)
                with info_cols2[0]:
                    runtime = movie.get('runtime', 'N/A')
                    st.metric("المدة", f"{runtime} دقيقة" if runtime != 'N/A' else 'N/A')
                with info_cols2[1]:
                    votes = movie.get('vote', 0)
                    if isinstance(votes, (int, float)) and votes > 0:
                        st.metric("التصويتات", f"{votes:,}")
                    else:
                        st.metric("التصويتات", "N/A")
                
                # المعلومات النصية
                details = []
                
                if 'director' in movie and movie['director'] and movie['director'] != 'غير معروف':
                    details.append(f"**المخرج:** {movie['director']}")
                
                if 'cast' in movie and movie['cast'] and movie['cast'] != 'غير معروف':
                    cast_list = movie['cast'].split(',')[:5]
                    details.append(f"**طاقم التمثيل:** {', '.join(cast_list)}")
                
                if 'genre' in movie and movie['genre']:
                    details.append(f"**الأنواع:** {movie['genre']}")
                
                if 'country' in movie and movie['country']:
                    details.append(f"**البلد:** {movie['country']}")
                
                if 'language' in movie and movie['language']:
                    details.append(f"**اللغة:** {movie['language']}")
                
                for detail in details:
                    st.write(detail)
                
                # زر الإضافة إلى سجل المشاهدة
                if st.button("🎯 إضافة إلى سجل المشاهدة", type="primary", use_container_width=True):  # الإصلاح هنا
                    if movie not in st.session_state.viewed_movies:
                        st.session_state.viewed_movies.append(movie)
                        st.success("✅ تمت الإضافة إلى سجل المشاهدة!")
                        
    except Exception as e:
        st.error(f"❌ حدث خطأ في عرض تفاصيل الفيلم: {str(e)}")


def show_dashboard(df, analytics):
    """عرض لوحة التحكم والتحليلات"""
    st.markdown("## 📊 لوحة التحكم والتحليلات")
    
    if df is None or df.empty:
        st.error("لا توجد بيانات لعرضها")
        return
    
    # إحصائيات سريعة
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("إجمالي الأفلام", len(df))
    with col2:
        st.metric("متوسط التقييم", f"{df['rating'].mean():.2f}")
    with col3:
        st.metric("أعلى تقييم", f"{df['rating'].max():.2f}")
    with col4:
        st.metric("أحدث فيلم", int(df['year'].max()))
    
    # علامات التبويب للتحليلات
    tab1, tab2, tab3, tab4 = st.tabs(["📈 التوزيعات", "📅 الاتجاهات الزمنية", "🎭 تحليل الأنواع", "👥 تحليل الطاقم"])
    
    with tab1:
        show_distribution_analysis(df, analytics)
    
    with tab2:
        show_temporal_analysis(df, analytics)
    
    with tab3:
        show_genre_analysis(df, analytics)
    
    with tab4:
        show_crew_analysis(df, analytics)  # هذه الدالة تم إصلاحها أعلاه

def show_distribution_analysis(df, analytics):
    """عرض تحليل التوزيعات"""
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("توزيع التقييمات")
        fig = analytics.plot_rating_distribution(df)
        if fig:
            st.plotly_chart(fig, use_column_width=True)
        else:
            st.info("لا توجد بيانات كافية لعرض التوزيع")
    
    with col2:
        st.subheader("توزيع مدة الأفلام")
        if 'runtime' in df.columns:
            fig = analytics.plot_runtime_distribution(df)
            if fig:
                st.plotly_chart(fig, use_column_width=True)
            else:
                st.info("بيانات المدة غير متوفرة")
        else:
            st.info("بيانات المدة غير متوفرة")

def show_temporal_analysis(df, analytics):
    """عرض التحليل الزمني"""
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("تطور التقييمات عبر الزمن")
        fig = analytics.plot_ratings_over_time(df)
        if fig:
            st.plotly_chart(fig, use_column_width=True)
        else:
            st.info("لا توجد بيانات كافية للتحليل الزمني")
    
    with col2:
        st.subheader("عدد الأفلام عبر السنين")
        fig = analytics.plot_movies_per_year(df)
        if fig:
            st.plotly_chart(fig, use_column_width=True)
        else:
            st.info("لا توجد بيانات كافية للتحليل الزمني")

def show_genre_analysis(df, analytics):
    """عرض تحليل الأنواع"""
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("الأنواع الأكثر شيوعاً")
        fig = analytics.plot_popular_genres(df)
        if fig:
            st.plotly_chart(fig, use_column_width=True)
        else:
            st.info("بيانات الأنواع غير كافية")
    
    with col2:
        st.subheader("الأنواع الأعلى تقييماً")
        try:
            fig = analytics.plot_top_rated_genres(df)
            if fig:
                st.plotly_chart(fig, use_column_width=True)
            else:
                st.info("بيانات الأنواع غير كافية")
        except Exception as e:
            st.error(f"خطأ في تحليل الأنواع: {e}")

def show_crew_analysis(df, analytics):
    """عرض تحليل الطاقم"""
    if 'director' in df.columns:
        st.subheader("المخرجين الأكثر إنتاجاً")
        top_directors = analytics.get_top_directors(df)
        if not top_directors.empty:
            st.dataframe(top_directors.head(10), use_container_width=True)  # الإصلاح هنا
        else:
            st.info("بيانات المخرجين غير كافية")
    
    if 'cast' in df.columns:
        st.subheader("الممثلين الأكثر ظهوراً")
        top_actors = analytics.get_top_actors(df)
        if not top_actors.empty:
            st.dataframe(top_actors.head(10), use_container_width=True)  # الإصلاح هنا
        else:
            st.info("بيانات الممثلين غير كافية")

def show_advanced_recommendations(df, recommender):
    """عرض نظام التوصيات المتقدم مع الإصلاح"""
    st.markdown("## 🎯 نظام التوصيات المتقدم")
    
    if df is None or df.empty:
        st.error("لا توجد بيانات للتوصيات")
        return
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("### ⚙️ إعدادات التفضيلات")
        
        # استخراج جميع الأنواع المتاحة
        all_genres = set()
        for genre_str in df['genre'].dropna():
            if isinstance(genre_str, str):
                genres = [g.strip() for g in genre_str.split(',')]
                all_genres.update(genres)
        
        all_genres = sorted(all_genres)
        
        # عناصر التحكم في التفضيلات
        selected_genres = st.multiselect(
            "الأنواع المفضلة:",
            all_genres,
            default=st.session_state.user_preferences.get('favorite_genres', []),
            key="genre_multiselect"  # إضافة key
        )
        
        min_rating = st.slider(
            "الحد الأدنى للتقييم:",
            0.0, 10.0, 
            value=float(st.session_state.user_preferences.get('min_rating', 7.0)),
            step=0.5,
            key="rating_slider"  # إضافة key
        )
        
        min_year = st.slider(
            "الحد الأدنى لسنة الإصدار:",
            int(df['year'].min()) if not df.empty else 1900, 
            int(df['year'].max()) if not df.empty else 2024,
            value=int(st.session_state.user_preferences.get('min_year', 2000)),
            key="year_slider"  # إضافة key
        )
        
        # استخدام الدالة الصحيحة لعد الأفلام
        temp_prefs = {
            'favorite_genres': selected_genres,
            'min_rating': min_rating,
            'min_year': min_year
        }
        
        # استخدام الدالة الجديدة count_matching_movies بدلاً من _apply_real_filters
        filtered_count = recommender.count_matching_movies(df, temp_prefs)
        st.info(f"🎯 عدد الأفلام المطابقة للمعايير: **{filtered_count}** فيلم")
        
        # أزرار التحكم
        col_btn1, col_btn2 = st.columns(2)
        
        with col_btn1:
            if st.button("🔄 تحديث التوصيات", type="primary", use_container_width=True):  # الإصلاح هنا
                st.session_state.user_preferences.update({
                    'favorite_genres': selected_genres,
                    'min_rating': min_rating,
                    'min_year': min_year
                })
                
                with st.spinner("جاري البحث عن أفضل التوصيات..."):
                    recommendations = recommender.get_recommendations(
                        df, 
                        st.session_state.user_preferences,
                        n_recommendations=st.session_state.recommendation_count
                    )
                    st.session_state.recommendations = recommendations
                    st.session_state.last_update_type = "عادية"
        
        with col_btn2:
            if st.button("🎲 توصيات متنوعة", type="secondary", use_container_width=True):  # الإصلاح هنا
                st.session_state.user_preferences.update({
                    'favorite_genres': selected_genres,
                    'min_rating': min_rating,
                    'min_year': min_year
                })
                
                with st.spinner("جاري إعداد توصيات متنوعة..."):
                    recommendations = recommender.get_diverse_recommendations(
                        df, 
                        st.session_state.user_preferences,
                        n_recommendations=st.session_state.recommendation_count
                    )
                    st.session_state.recommendations = recommendations
                    st.session_state.last_update_type = "متنوعة"    
    with col2:
        st.markdown("### 🎬 التوصيات المخصصة")
        
        if st.session_state.recommendations is not None and len(st.session_state.recommendations) > 0:
            recommendations = st.session_state.recommendations
            
            st.success(f"✅ تم العثور على {len(recommendations)} فيلم يناسب تفضيلاتك")
            
            # عرض معايير البحث الحالية
            with st.expander("🔍 معايير البحث الحالية", expanded=False):
                st.write(f"**الأنواع:** {', '.join(selected_genres) if selected_genres else 'جميع الأنواع'}")
                st.write(f"**التقييم الأدنى:** {min_rating}+")
                st.write(f"**السنة الأدنى:** {min_year}+")
                st.write(f"**عدد الأفلام المطابقة:** {filtered_count}")
            
            # عرض التوصيات
            st.markdown('<div class="movie-grid">', unsafe_allow_html=True)
            cols = st.columns(2)
            
            for i, (idx, movie) in enumerate(recommendations.iterrows()):
                with cols[i % 2]:
                    show_movie_card(movie, f"rec_{idx}_{i}")
            
            st.markdown('</div>', unsafe_allow_html=True)
            
        elif st.session_state.recommendations is not None and len(st.session_state.recommendations) == 0:
            st.warning("⚠️ لم يتم العثور على أفلام تطابق معايير البحث الحالية.")
            st.info("💡 جرب تعديل المعايير لتوسيع نطاق البحث:")
            st.write("- خفض الحد الأدنى للتقييم")
            st.write("- خفض الحد الأدنى للسنة")  
            st.write("- تقليل عدد الأنواع المحددة")
            
        else:
            st.info("⏳ يرجى ضبط التفضيلات والنقر على 'تحديث التوصيات'")

def debug_recommendations(df, preferences):
    """دالة لتصحيح نظام التوصيات"""
    print("=== تصحيح نظام التوصيات ===")
    print(f"عدد الأفلام الكلي: {len(df)}")
    print(f"التفضيلات: {preferences}")
    
    # تطبيق الفلترة يدوياً للتحقق
    filtered = df.copy()
    
    if preferences.get('min_rating', 0) > 0:
        filtered = filtered[filtered['rating'] >= preferences['min_rating']]
        print(f"بعد فلترة التقييم: {len(filtered)}")
    
    if preferences.get('min_year', 0) > 0:
        filtered = filtered[filtered['year'] >= preferences['min_year']]
        print(f"بعد فلترة السنة: {len(filtered)}")
    
    if preferences.get('favorite_genres', []):
        print(f"الأنواع المحددة: {preferences['favorite_genres']}")
        # تطبيق فلترة الأنواع للتحقق
        genre_filter = filtered['genre'].apply(
            lambda x: any(genre.lower() in str(x).lower() for genre in preferences['favorite_genres'])
        )
        filtered = filtered[genre_filter]
        print(f"بعد فلترة الأنواع: {len(filtered)}")
    
    print("=== نهاية التصحيح ===")
    return len(filtered)
            
def show_movie_prediction_engine(df, predictor):
    """عرض محرك تنبؤ تقييم الأفلام - الإصدار المصحح"""
    st.markdown("## 🔮 محرك تنبؤ تقييم الأفلام")
    # رسالة ترحيبية
    if st.session_state.prediction_result is None:
        st.info("""
        ### 📝 كيفية الاستخدام:
        1. املأ معلومات الفيلم الجديد في النموذج أدناه
        2. اختر الأنواع والعوامل المؤثرة
        3. انقر على زر 'تنبؤ بالتقييم'
        4. شاهد النتائج والتحليل المفصل
        """)
    st.markdown("### 📝 أدخل معلومات الفيلم الجديد")
    
    # استخدام key فقط بدون تمرير name كمعامل منفصل
    with st.form(key="movie_prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            title = st.text_input("🎬 عنوان الفيلم", placeholder="أدخل عنوان الفيلم", key="movie_title_input")
            release_year = st.number_input("📅 سنة الإصدار", min_value=2024, max_value=2030, value=2024, key="release_year_input")
            runtime = st.slider("⏱️ المدة (دقيقة)", 60, 240, 120, key="runtime_slider")
            budget = st.number_input("💰 الميزانية (مليون $)", min_value=1, max_value=500, value=50, key="budget_input")
        
        with col2:
            # اختيار الأنواع
            all_genres = set()
            if df is not None and 'genre' in df.columns:
                for genre_str in df['genre'].dropna():
                    if isinstance(genre_str, str):
                        genres = [g.strip() for g in genre_str.split(',')]
                        all_genres.update(genres)
            all_genres = sorted(all_genres)
            
            selected_genres = st.multiselect("🎭 أنواع الفيلم", all_genres, key="genre_multiselect_prediction")
            
            # عوامل إضافية
            st.markdown("### 🎯 عوامل إضافية")
            has_oscar_director = st.checkbox("🏆 مخرج حائز على جوائز", key="oscar_director_check")
            has_a_list_cast = st.checkbox("⭐ طاقم تمثيل من نجوم A-List", key="a_list_cast_check")
            is_franchise = st.checkbox("🔗 جزء من سلسلة أفلام ناجحة", key="franchise_check")
            is_adaptation = st.checkbox("📚 مقتبس من عمل مشهور", key="adaptation_check")
        
        submitted = st.form_submit_button("🔮 تنبؤ بالتقييم", type="primary")
        
        if submitted:
            if not title:
                st.error("⚠️ يرجى إدخال عنوان الفيلم")
            elif not selected_genres:
                st.error("⚠️ يرجى اختيار نوع واحد على الأقل")
            else:
                with st.spinner("🔄 جاري تحليل البيانات والتنبؤ..."):
                    # وقت انتظار قصير للمحاكاة
                    time.sleep(1)
                    
                    # بيانات الفيلم الجديد
                    new_movie_data = {
                        'title': title,
                        'release_year': release_year,
                        'runtime': runtime,
                        'budget': budget * 1000000,  # تحويل إلى دولار
                        'genres': selected_genres,
                        'has_oscar_director': has_oscar_director,
                        'has_a_list_cast': has_a_list_cast,
                        'is_franchise': is_franchise,
                        'is_adaptation': is_adaptation
                    }
                    
                    # التنبؤ
                    try:
                        prediction_result = predictor.predict_movie_rating(new_movie_data, df)
                        st.session_state.prediction_result = prediction_result
                        st.success("✅ تم إجراء التنبؤ بنجاح!")
                    except Exception as e:
                        st.error(f"❌ حدث خطأ أثناء التنبؤ: {e}")
                        # استخدام تنبؤ احتياطي
                        st.session_state.prediction_result = {
                            'predicted_rating': 7.0,
                            'confidence': 70.0,
                            'factors': {'تنبؤ احتياطي': 0.5},
                            'movie_title': title,
                            'note': 'تم استخدام الخوارزمية الاحتياطية'
                        }
    
    # عرض نتائج التنبؤ مباشرة بعد الإرسال
    if st.session_state.prediction_result is not None:
        show_movie_prediction_results(st.session_state.prediction_result)

def show_movie_prediction_results(prediction_result):
    """عرض نتائج تنبؤ الفيلم - الإصدار المصحح"""
    st.markdown("## 📊 نتائج تنبؤ الفيلم")
    
    # التحقق من وجود البيانات الأساسية
    if not prediction_result:
        st.error("❌ لا توجد نتائج تنبؤ لعرضها")
        return
    
    predicted_rating = prediction_result.get('predicted_rating', 0)
    confidence = prediction_result.get('confidence', 0)
    factors = prediction_result.get('factors', {})
    movie_title = prediction_result.get('movie_title', 'فيلم جديد')
    
    st.markdown(f"### 🎬 فيلم: **{movie_title}**")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="prediction-result">
            <h3>⭐ التقييم المتوقع</h3>
            <h2 style="color: #1f77b4; font-size: 3rem;">{predicted_rating:.1f}/10</h2>
            <p>ثقة التنبؤ: <strong>{confidence:.1f}%</strong></p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        # تقييم النجاح
        if predicted_rating >= 8.0:
            status = "نجاح كبير متوقع 🎉"
            color_class = "success-prediction"
        elif predicted_rating >= 6.5:
            status = "نجاح متوسط 📊"
            color_class = "warning-prediction"
        else:
            status = "بحاجة لتحسينات ⚠️"
            color_class = "danger-prediction"
        
        st.markdown(f"""
        <div class="prediction-result {color_class}">
            <h3>📈 توقع النجاح</h3>
            <h2 style="font-size: 2rem;">{status}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="prediction-result">
            <h3>📋 توصيات</h3>
            <ul style="padding-left: 20px;">
            <li>راجع عوامل التأثير</li>
            <li>حسن نقاط الضعف</li>
            <li>استثمر في نقاط القوة</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # عوامل التأثير
    if factors:
        st.markdown("### 🎯 عوامل التأثير على التقييم")
        
        if isinstance(factors, dict) and factors:
            factors_df = pd.DataFrame({
                'العامل': list(factors.keys()),
                'التأثير': list(factors.values())
            })
            
            fig = px.bar(factors_df, x='التأثير', y='العامل', orientation='h',
                         title='تأثير العوامل المختلفة على التقييم المتوقع')
            st.plotly_chart(fig, use_container_width=True)
            
            # تحليل مفصل
            st.markdown("### 📋 التحليل التفصيلي")
            
            analysis_col1, analysis_col2 = st.columns(2)
            
            with analysis_col1:
                st.markdown("#### ✅ نقاط القوة")
                positive_factors = {k: v for k, v in factors.items() if v > 0}
                if positive_factors:
                    for factor, impact in list(positive_factors.items())[:3]:
                        st.success(f"**{factor}**: +{impact:.2f} نقطة")
                else:
                    st.info("لا توجد نقاط قوة واضحة")
            
            with analysis_col2:
                st.markdown("#### ⚠️ نقاط الضعف")
                negative_factors = {k: v for k, v in factors.items() if v < 0}
                if negative_factors:
                    for factor, impact in list(negative_factors.items())[:3]:
                        st.error(f"**{factor}**: {impact:.2f} نقطة")
                else:
                    st.info("لا توجد نقاط ضعف واضحة")
        else:
            st.info("⚠️ لا توجد بيانات كافية لعرض عوامل التأثير")
    
    # ملاحظة إذا كانت هناك
    if 'note' in prediction_result:
        st.info(f"💡 {prediction_result['note']}")

def show_actor_director_prediction(df, predictor):
    """عرض تنبؤات الممثلين والمخرجين"""
    st.markdown("## 🎭 تنبؤ نجاح الممثلين والمخرجين")
    
    tab1, tab2 = st.tabs(["🎬 تنبؤ نجاح الممثل", "🎥 تنبؤ نجاح المخرج"])
    
    with tab1:
        show_actor_prediction(df, predictor)
    
    with tab2:
        show_director_prediction(df, predictor)

def show_actor_prediction(df, predictor):
    """عرض تنبؤ نجاح الممثل"""
    st.markdown("### 🎬 تنبؤ أداء الممثل في دور جديد")
    
    with st.form(key="actor_prediction_form"):  # الإصلاح هنا
        col1, col2 = st.columns(2)
        
        with col1:
            actor_name = st.text_input("👨‍🎨 اسم الممثل", placeholder="أدخل اسم الممثل", key="actor_name_input")
            role_type = st.selectbox("🎭 نوع الدور", 
                                   ["بطل", "شرير", "كوميدي", "درامي", "رومانسي", "أكشن"],
                                   key="role_type_select")
            experience_years = st.slider("⏳ سنوات الخبرة", 1, 50, 10, key="experience_slider")
        
        with col2:
            target_genre = st.selectbox("🎬 نوع الفيلم المستهدف", 
                                      ["أكشن", "دراما", "كوميدي", "رومانسي", "رعب", "خيال علمي"],
                                      key="target_genre_select")
            is_lead_role = st.checkbox("⭐ دور رئيسي", key="lead_role_check")
            has_chemistry_coactors = st.checkbox("💞 كيمياء مع الممثلين الآخرين", key="chemistry_check")
            is_challenging_role = st.checkbox("🔥 دور تحدي جديد", key="challenging_check")
        
        submitted = st.form_submit_button("🔮 تنبؤ بالأداء", type="primary")
        
        if submitted:
            if not actor_name:
                st.error("⚠️ يرجى إدخال اسم الممثل")
            else:
                with st.spinner("🔄 جاري تحليل تاريخ الممثل والتنبؤ بالأداء..."):
                    time.sleep(2)
                    
                    actor_data = {
                        'name': actor_name,
                        'role_type': role_type,
                        'experience_years': experience_years,
                        'target_genre': target_genre,
                        'is_lead_role': is_lead_role,
                        'has_chemistry_coactors': has_chemistry_coactors,
                        'is_challenging_role': is_challenging_role
                    }
                    
                    prediction_result = predictor.predict_actor_success(actor_data, df)
                    st.session_state.actor_prediction_result = prediction_result
    
    if st.session_state.actor_prediction_result is not None:
        show_actor_prediction_results(st.session_state.actor_prediction_result)

def show_actor_prediction_results(prediction_result):
    """عرض نتائج تنبؤ الممثل"""
    st.markdown("## 📊 نتائج تنبؤ أداء الممثل")
    
    success_score = prediction_result['success_score']
    confidence = prediction_result['confidence']
    factors = prediction_result.get('factors', {})
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="prediction-result">
            <h3>⭐ درجة النجاح المتوقعة</h3>
            <h2 style="color: #1f77b4; font-size: 3rem;">{success_score:.1f}/10</h2>
            <p>ثقة التنبؤ: <strong>{confidence:.1f}%</strong></p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        if success_score >= 8.0:
            status = "أداء متميز متوقع 🎭"
            color_class = "success-prediction"
        elif success_score >= 6.5:
            status = "أداء جيد 📊"
            color_class = "warning-prediction"
        else:
            status = "أداء بحاجة لتحسين ⚠️"
            color_class = "danger-prediction"
        
        st.markdown(f"""
        <div class="prediction-result {color_class}">
            <h3>📈 توقع الأداء</h3>
            <h2 style="font-size: 2rem;">{status}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="prediction-result">
            <h3>📋 توصيات</h3>
            <ul>
            <li>اختر الأدوار المناسبة</li>
            <li>طور مهارات التمثيل</li>
            <li>تعاون مع مخرجين متميزين</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

def show_director_prediction(df, predictor):
    """عرض تنبؤ نجاح المخرج"""
    st.markdown("### 🎥 تنبؤ نجاح المخرج في مشروع جديد")
    
    with st.form(key="director_prediction_form"):  # الإصلاح هنا
        col1, col2 = st.columns(2)
        
        with col1:
            director_name = st.text_input("🎬 اسم المخرج", placeholder="أدخل اسم المخرج", key="director_name_input")
            project_scale = st.selectbox("📊 حجم المشروع", 
                                       ["منخفض", "متوسط", "كبير", "ضخم"],
                                       key="project_scale_select")
            budget_millions = st.slider("💰 الميزانية (مليون $)", 1, 300, 50, key="budget_slider_director")
        
        with col2:
            target_genre = st.selectbox("🎭 نوع الفيلم", 
                                      ["أكشن", "دراما", "كوميدي", "رومانسي", "رعب", "خيال علمي"],
                                      key="director_genre_select")
            has_previous_success = st.checkbox("🏆 نجاحات سابقة في النوع", key="previous_success_check")
            has_strong_cast = st.checkbox("⭐ طاقم تمثيل قوي", key="strong_cast_check")
            is_original_concept = st.checkbox("💡 فكرة أصلية مبتكرة", key="original_concept_check")
        
        submitted = st.form_submit_button("🔮 تنبؤ بالنجاح", type="primary")
        
        if submitted:
            if not director_name:
                st.error("⚠️ يرجى إدخال اسم المخرج")
            else:
                with st.spinner("🔄 جاري تحليل تاريخ المخرج والتنبؤ بالنجاح..."):
                    time.sleep(2)
                    
                    director_data = {
                        'name': director_name,
                        'project_scale': project_scale,
                        'budget_millions': budget_millions,
                        'target_genre': target_genre,
                        'has_previous_success': has_previous_success,
                        'has_strong_cast': has_strong_cast,
                        'is_original_concept': is_original_concept
                    }
                    
                    prediction_result = predictor.predict_director_success(director_data, df)
                    st.session_state.director_prediction_result = prediction_result
    
    if st.session_state.director_prediction_result is not None:
        show_director_prediction_results(st.session_state.director_prediction_result)

def show_director_prediction_results(prediction_result):
    """عرض نتائج تنبؤ المخرج"""
    st.markdown("## 📊 نتائج تنبؤ نجاح المخرج")
    
    success_score = prediction_result['success_score']
    confidence = prediction_result['confidence']
    factors = prediction_result.get('factors', {})
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="prediction-result">
            <h3>⭐ درجة النجاح المتوقعة</h3>
            <h2 style="color: #1f77b4; font-size: 3rem;">{success_score:.1f}/10</h2>
            <p>ثقة التنبؤ: <strong>{confidence:.1f}%</strong></p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        if success_score >= 8.0:
            status = "نجاح كبير متوقع 🎬"
            color_class = "success-prediction"
        elif success_score >= 6.5:
            status = "نجاح متوسط 📊"
            color_class = "warning-prediction"
        else:
            status = "مشروع بحاجة لتحسينات ⚠️"
            color_class = "danger-prediction"
        
        st.markdown(f"""
        <div class="prediction-result {color_class}">
            <h3>📈 توقع النجاح</h3>
            <h2 style="font-size: 2rem;">{status}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="prediction-result">
            <h3>📋 توصيات</h3>
            <ul>
            <li>اختر النصوص المناسبة</li>
            <li>طور أسلوب الإخراج</li>
            <li>تعاون مع طاقم متميز</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

def show_user_profile():
    """عرض الملف الشخصي للمستخدم"""
    st.markdown("## 👤 الملف الشخصي")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("### 📊 إحصائيات المشاهدة")
        
        viewed_count = len(st.session_state.viewed_movies)
        st.metric("الأفلام المشاهدة", viewed_count)
        
        if viewed_count > 0:
            avg_rating = np.mean([m.get('rating', 0) for m in st.session_state.viewed_movies])
            st.metric("متوسط التقييم", f"{avg_rating:.1f}")
            
            # الأنواع المفضلة
            all_genres = []
            for movie in st.session_state.viewed_movies:
                if 'genre' in movie and movie['genre']:
                    genres = [g.strip() for g in movie['genre'].split(',')]
                    all_genres.extend(genres)
            
            if all_genres:
                from collections import Counter
                genre_counts = Counter(all_genres)
                top_genre = genre_counts.most_common(1)[0][0]
                st.metric("النوع المفضل", top_genre)
    
    with col2:
        st.markdown("### 🎬 سجل الأفلام المشاهدة")
        
        if st.session_state.viewed_movies:
            for i, movie in enumerate(st.session_state.viewed_movies[-5:]):
                with st.container():
                    st.markdown('<div class="movie-card">', unsafe_allow_html=True)
                    
                    col_a, col_b = st.columns([1, 3])
                    
                    with col_a:
                        poster_url = get_movie_poster(movie.get('title', ''), movie.get('year'))
                        st.image(poster_url, width=80)
                    
                    with col_b:
                        st.write(f"**{movie.get('title', 'N/A')}** ({movie.get('year', 'N/A')})")
                        st.write(f"⭐ {movie.get('rating', 'N/A')} | 🎭 {movie.get('genre', 'N/A')}")
                    
                    st.markdown('</div>', unsafe_allow_html=True)
            
            if len(st.session_state.viewed_movies) > 5:
                st.info(f"عرض آخر 5 أفلام من أصل {len(st.session_state.viewed_movies)}")
        else:
            st.info("لم تقم بمشاهدة أي أفلام بعد")

def show_about():
    """عرض صفحة حول النظام مع شعار الجامعة"""
    st.markdown("## ℹ️ حول النظام")
    
    # استخدام أعمدة لعرض المحتوى مع الشعار
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### 🎬 نظام توصيات وتنبؤ الأفلام المتقدم
        
        نظام ذكي متكامل يستخدم تقنيات الذكاء الاصطناعي والتعلم الآلي لتقديم:
        
        #### 🎯 الميزات الرئيسية:
        - **توصيات أفلام مخصصة** بناءً على التفضيلات الشخصية
        - **تنبؤات دقيقة** لتقييم الأفلام الجديدة
        - **تحليل نجاح** الممثلين والمخرجين
        - **لوحة تحليلية** متكاملة مع رسوم بيانية تفاعلية
        - **واجهة مستخدم** متجاوبة وسهلة الاستخدام
        
        #### 🛠️ التقنيات المستخدمة:
        - **Python** مع مكتبات الذكاء الاصطناعي
        - **Streamlit** للواجهة التفاعلية
        - **Plotly** للرسوم البيانية
        - **Pandas & NumPy** لمعالجة البيانات
        - **خوارزميات التعلم الآلي** للتنبؤ والتوصية
        
        #### 📊 مصادر البيانات:
        - قاعدة بيانات IMDB الشاملة
        - بيانات الأفلام والتقييمات
        - معلومات الطاقم الفني
        - إحصائيات المشاهدة
        """)
    
    with col2:
        st.markdown("### 🏫 الجامعة")
        st.markdown("""
        <div style='text-align: center; padding: 20px; border: 2px solid #1f77b4; border-radius: 10px;'>
            <h3 style='color: #1f77b4;'>جامعة آزال للعلوم والتكنولوجيا</h3>
            <p style='font-size: 16px;'>Azal University for Science and Technology</p>
        </div>
        """, unsafe_allow_html=True)
        
        try:
            st.image("images/ali.jpg", use_container_width=True, caption="جامعة آزال للعلوم والتكنولوجيا")
        except:
            st.markdown("""
           <div style='text-align: center; font-size: 48px; margin: 20px 0;'>
              🎓
               </div>
         <div style='text-align: center;'>
        <h4>جامعة آزال للعلوم والتكنولوجيا</h4>
    </div>
    """, unsafe_allow_html=True)
        # يمكنك إضافة صورة الشعار هنا إذا كان لديك ملف
        # st.image("path/to/university_logo.png", use_container_width=True)
        
       
    
    st.markdown("---")
    
    # فريق التطوير
    st.markdown("### 👨‍💻 فريق التطوير")
    
    # عرض أعضاء الفريق في أعمدة
    col_dev1, col_dev2, col_dev3 = st.columns(3)
    
    with col_dev1:
        st.markdown("""
        <div style='text-align: center; padding: 15px; background: #f0f2f6; border-radius: 10px;'>
            <h4>👤 حسين الزبيري</h4>
            <p>مطور رئيسي</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col_dev2:
        st.markdown("""
        <div style='text-align: center; padding: 15px; background: #f0f2f6; border-radius: 10px;'>
            <h4>👤 نجم الدين الوريث</h4>
            <p>محلل بيانات</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col_dev3:
        st.markdown("""
        <div style='text-align: center; padding: 15px; background: #f0f2f6; border-radius: 10px;'>
            <h4>👤 علي الكوكباني</h4>
            <p>مصمم واجهة</p>
        </div>
        """, unsafe_allow_html=True)
    
    # معلومات إضافية عن المشروع
    st.markdown("### 📋 معلومات المشروع")
    
    project_info = {
        "اسم المشروع": "نظام توصيات وتنبؤ الأفلام المتقدم",
        "الجامعة": "جامعة آزال للعلوم والتكنولوجيا",
        "القسم": "علوم الحاسوب وتكنولوجيا المعلومات",
        "السنة الأكاديمية": "2025-2026",
        "اللغة": "Python/Streamlit",
        "حالة المشروع": "مكتمل"
    }
    
    for key, value in project_info.items():
        st.write(f"**{key}:** {value}")
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
        <p>© 2024 نظام توصيات وتنبؤ الأفلام المتقدم. جميع الحقوق محفوظة.</p>
        <p>جامعة آزال للعلوم والتكنولوجيا - فريق التطوير</p>
    </div>
    """, unsafe_allow_html=True)
    
def show_movie_card(movie, key_prefix):
    """عرض بطاقة فيلم بشكل جميل"""
    with st.container():
        st.markdown('<div class="movie-item">', unsafe_allow_html=True)
        
        # صورة الفيلم
        poster_url = get_movie_poster(movie['title'], movie.get('year'))
        st.image(poster_url, use_container_width=True)
        
        # عنوان الفيلم
        st.markdown(f'<div class="movie-title">{movie["title"]}</div>', unsafe_allow_html=True)
        
        # المعلومات الأساسية
        st.markdown('<div class="movie-info">', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"⭐ **{movie.get('rating', 'N/A')}**")
        with col2:
            st.write(f"📅 **{movie.get('year', 'N/A')}**")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # الأنواع
        genres = movie.get('genre', '')
        if genres:
            st.markdown(f'<div class="movie-genres">🎭 {genres}</div>', unsafe_allow_html=True)
        
        # أزرار التفاعل
        col_btn1, col_btn2, col_btn3 = st.columns(3)
        with col_btn1:
            if st.button("عرض التفاصيل", key=f"{key_prefix}_details", use_container_width=True):
                show_movie_details(movie)
        with col_btn2:
            if st.button("إضافة للمشاهدة", key=f"{key_prefix}_watch", use_container_width=True):
                add_to_viewed(movie)
        with col_btn3:
            if st.button("مقارنة", key=f"{key_prefix}_compare", use_container_width=True):
                add_to_comparison(movie)
        
        st.markdown('</div>', unsafe_allow_html=True)

def add_to_viewed(movie):
    """إضافة فيلم إلى سجل المشاهدة"""
    try:
        # التحقق من عدم وجود الفيلم مسبقاً
        movie_title = movie.get('title', '')
        existing_titles = [m.get('title', '') for m in st.session_state.viewed_movies]
        
        if movie_title not in existing_titles:
            st.session_state.viewed_movies.append(movie)
            st.success(f"✅ تمت إضافة {movie_title} إلى سجل المشاهدة!")
        else:
            st.info("ℹ️ هذا الفيلم موجود مسبقاً في سجل المشاهدة")
    except Exception as e:
        st.error(f"❌ حدث خطأ أثناء الإضافة: {e}")

def add_to_comparison(movie):
    """إضافة فيلم للمقارنة مع إصلاح التحقق من التكرار"""
    try:
        if movie is None:
            st.error("❌ لا يوجد فيلم لإضافته")
            return
            
        movie_title = movie.get('title', '')
        if not movie_title:
            st.error("❌ لا يمكن إضافة فيلم بدون عنوان")
            return
        
        # التحقق من أن compared_movies موجودة وتهيئتها إذا لزم الأمر
        if 'compared_movies' not in st.session_state:
            st.session_state.compared_movies = []
        
        # التحقق من عدم وجود الفيلم مسبقاً باستخدام معيار أكثر دقة
        existing_titles = [m.get('title', '') for m in st.session_state.compared_movies if m is not None]
        
        if movie_title not in existing_titles:
            if len(st.session_state.compared_movies) < 5:  # زيادة الحد إلى 5 أفلام
                st.session_state.compared_movies.append(movie)
                st.success(f"✅ تمت إضافة '{movie_title}' للمقارنة")
                st.rerun()  # إعادة تحميل الصفحة لعرض التغييرات
            else:
                st.warning("⚠️ يمكنك مقارنة 5 أفلام كحد أقصى")
        else:
            st.info(f"ℹ️ الفيلم '{movie_title}' موجود مسبقاً في قائمة المقارنة")
            
    except Exception as e:
        st.error(f"❌ حدث خطأ أثناء الإضافة: {e}")

def show_advanced_predictions(df, future_predictor, simulation_engine, user_preferences):
    """عرض قسم التنبؤات المتقدمة مع تنبؤات موجهة للمستخدم"""
    st.markdown("## 📈 التنبؤات المتقدمة وتحليل السوق")
    
    tab1, tab2, tab3 = st.tabs(["🎯 تنبؤات شخصية", "📊 تحليل السوق", "🎮 محاكاة الأداء"])
    
    with tab1:
        show_personalized_predictions(df, future_predictor, user_preferences)
    
    with tab2:
        show_market_analysis(df, future_predictor)
    
    with tab3:
        show_performance_simulation(df, simulation_engine)

def show_personalized_predictions(df, future_predictor, user_preferences):
    """عرض تنبؤات شخصية موجهة للمستخدم"""
    st.markdown("### 🎯 تنبؤات مخصصة لك")
    
    try:
        # تحليل تفضيلات المستخدم
        user_analysis = future_predictor.analyze_user_preferences(user_preferences, df)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📊 تحليل تفضيلاتك")
            
            # عرض إحصائيات التفضيلات
            if user_analysis.get('favorite_genres', []):
                st.write("**الأنواع المفضلة:**")
                for genre in user_analysis['favorite_genres'][:3]:
                    st.success(f"🎭 {genre}")
            
            if 'preferred_rating' in user_analysis:
                st.metric("متوسط التقييم المفضل", f"{user_analysis['preferred_rating']:.1f}")
            
            if 'preferred_years' in user_analysis:
                st.metric("الفترة الزمنية المفضلة", f"{user_analysis['preferred_years']}")
        
        with col2:
            st.markdown("#### 🔮 التوقعات المستقبلية")
            
            # تنبؤات بناءً على التفضيلات
            try:
                predictions = future_predictor.generate_personalized_predictions(user_analysis, df)
                
                for prediction in predictions[:3]:
                    if isinstance(prediction, dict):
                        message = prediction.get('message', '')
                        if prediction.get('type') == 'movie_recommendation':
                            st.info(f"🎬 {message}")
                        elif prediction.get('type') == 'trend_alert':
                            st.warning(f"📈 {message}")
                        elif prediction.get('type') == 'discovery_suggestion':
                            st.success(f"🔍 {message}")
                        else:
                            st.info(f"💡 {message}")
            except Exception as e:
                st.info("💡 نظام التنبؤات قيد التطوير حالياً")
        
        # قسم التوصيات الذكية
        st.markdown("### 💡 توصيات ذكية لك")
        
        try:
            if hasattr(future_predictor, 'get_smart_recommendations'):
                recommendations = future_predictor.get_smart_recommendations(user_analysis, df)
                
                for i, rec in enumerate(recommendations, 1):
                    if isinstance(rec, dict):
                        with st.expander(f"توصية #{i}: {rec.get('title', 'توصية')}"):
                            st.write(rec.get('description', 'وصف التوصية'))
                            if rec.get('action'):
                                if st.button(rec['action'], key=f"action_{i}"):
                                    st.success("تم تطبيق التوصية!")
        except:
            st.info("نظام التوصيات الذكية قيد التطوير")
        
        # تنبؤات موسمية
        st.markdown("### 🌸 تنبؤات موسمية")
        try:
            if hasattr(future_predictor, 'get_seasonal_predictions'):
                seasonal_predictions = future_predictor.get_seasonal_predictions(user_analysis)
                
                for prediction in seasonal_predictions:
                    if isinstance(prediction, dict):
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.write(f"**{prediction.get('period', 'فترة')}:** {prediction.get('prediction', 'تنبؤ')}")
                        with col2:
                            st.metric("فرصة النجاح", f"{prediction.get('success_chance', 0)}%")
        except:
            st.info("التحليل الموسمي قيد التطوير")
            
    except Exception as e:
        st.error(f"حدث خطأ في تحليل التفضيلات: {e}")
        st.info("جاري تحميل النظام الأساسي...")


def show_market_analysis(df, future_predictor):
    """عرض تحليل السوق والتنبؤات المتقدمة"""
    st.markdown("### 📊 تحليل اتجاهات السوق")
    
    # إدخال بيانات السوق
    with st.form(key="market_analysis_form"):  # الإصلاح هنا
        st.markdown("#### 🎯 بيانات تحليل السوق")
        
        col1, col2 = st.columns(2)
        
        with col1:
            target_genre = st.selectbox("النوع المستهدف", 
                                      ["أكشن", "دراما", "كوميدي", "رومانسي", "رعب", "خيال علمي"],
                                      key="market_genre_select")
            market_size = st.selectbox("حجم السوق المستهدف", 
                                     ["صغير", "متوسط", "كبير", "ضخم"],
                                     key="market_size_select")
            competition_level = st.slider("مستوى المنافسة", 1, 10, 5, key="competition_slider")
        
        with col2:
            release_season = st.selectbox("موسم الإصدار", 
                                        ["ربيع", "صيف", "خريف", "شتاء", "عيد ميلاد"],
                                        key="release_season_select")
            budget_category = st.selectbox("فئة الميزانية", 
                                         ["منخفضة", "متوسطة", "مرتفعة", "ضخمة"],
                                         key="budget_category_select")
            marketing_budget = st.number_input("ميزانية التسويق (مليون $)", 
                                            min_value=1, max_value=100, value=10,
                                            key="marketing_budget_input")
        
        if st.form_submit_button("🔮 تحليل السوق"):
            with st.spinner("جاري تحليل بيانات السوق..."):
                time.sleep(2)
                
                market_data = {
                    'target_genre': target_genre,
                    'market_size': market_size,
                    'competition_level': competition_level,
                    'release_season': release_season,
                    'budget_category': budget_category,
                    'marketing_budget': marketing_budget
                }
                
                # تحليل السوق
                analysis_result = future_predictor.analyze_market_trends(market_data, df)
                
                # عرض النتائج
                show_market_analysis_results(analysis_result)


def show_market_analysis_results(analysis_result):
    """عرض نتائج تحليل السوق"""
    st.markdown("### 📈 نتائج تحليل السوق")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("فرصة النجاح", f"{analysis_result.get('success_chance', 0)}%")  # إزالة key
        st.metric("حصة السوق المتوقعة", f"{analysis_result.get('market_share', 0)}%")  # إزالة key
    
    with col2:
        st.metric("العائد المتوقع", f"{analysis_result.get('expected_roi', 0)}%")  # إزالة key
        st.metric("فترة الاسترداد", f"{analysis_result.get('payback_period', 0)} أشهر")  # إزالة key
    
    with col3:
        st.metric("مستوى المخاطرة", analysis_result.get('risk_level', 'متوسط'))  # إزالة key
        st.metric("التوقيت المناسب", analysis_result.get('best_timing', 'ممتاز'))
    
    # التوصيات
    st.markdown("#### 💡 التوصيات الاستراتيجية")
    recommendations = analysis_result.get('recommendations', [])
    for i, rec in enumerate(recommendations, 1):
        st.info(f"{i}. {rec}")

def show_performance_simulation(df, simulation_engine):
    """عرض محاكاة أداء الفيلم"""
    st.markdown("### 🎮 محاكاة أداء الفيلم في السوق")
    
    with st.form(key="simulation_form"):  # الإصلاح هنا
        st.markdown("#### ⚙️ إعدادات المحاكاة")
        
        col1, col2 = st.columns(2)
        
        with col1:
            movie_budget = st.number_input("ميزانية الفيلم (مليون $)", 
                                         min_value=1, max_value=500, value=50,
                                         key="movie_budget_input")
            expected_rating = st.slider("التقييم المتوقع", 1.0, 10.0, 7.0, key="expected_rating_slider")
            target_audience = st.selectbox("الجمهور المستهدف", 
                                         ["عائلي", "شبابي", "كبار السن", "جميع الأعمار"],
                                         key="target_audience_select")
        
        with col2:
            release_strategy = st.selectbox("إستراتيجية الإصدار", 
                                          ["عالمي", "محلي أولاً", "محدود", "الكتروني"],
                                          key="release_strategy_select")
            screen_count = st.number_input("عدد الشاشات", 
                                        min_value=100, max_value=10000, value=2000,
                                        key="screen_count_input")
            simulation_days = st.slider("فترة المحاكاة (أيام)", 30, 365, 90, key="simulation_days_slider")
        
        if st.form_submit_button("▶️ بدء المحاكاة"):
            with st.spinner("جاري تشغيل المحاكاة..."):
                time.sleep(2)
                
                movie_data = {
                    'budget': movie_budget * 1000000,
                    'expected_rating': expected_rating,
                    'target_audience': target_audience,
                    'release_strategy': release_strategy,
                    'screen_count': screen_count
                }
                
                # تشغيل المحاكاة
                simulation_results = simulation_engine.simulate_movie_performance(
                    movie_data, simulation_days)
                
                # عرض نتائج المحاكاة
                show_simulation_results(simulation_results, simulation_days)

def show_simulation_results(results, days):
    """عرض نتائج المحاكاة"""
    st.markdown("### 📊 نتائج المحاكاة")
    
    # مخطط الإيرادات
    fig1 = px.line(x=range(days), y=results['daily_revenue'],
                  title='الإيرادات اليومية المتوقعة',
                  labels={'x': 'اليوم', 'y': 'الإيرادات ($)'})
    st.plotly_chart(fig1, use_column_width=True)
    
    # مخطط التراكمي
    fig2 = px.area(x=range(days), y=results['cumulative_revenue'],
                  title='الإيرادات التراكمية',
                  labels={'x': 'اليوم', 'y': 'الإيرادات التراكمية ($)'})
    st.plotly_chart(fig2, use_column_width=True)
    
    # الإحصائيات
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("الإيرادات الإجمالية", f"${results['total_revenue']:,.0f}")
    with col2:
        st.metric("صافي الربح", f"${results['net_profit']:,.0f}")
    with col3:
        st.metric("العائد على الاستثمار", f"{results['roi']:.1f}%")
    with col4:
        st.metric("ذروة الإيرادات", f"${results['peak_revenue']:,.0f}")

def show_settings():
    """عرض صفحة الإعدادات - نسخة محسنة ومفعّلة"""
    st.markdown("## ⚙️ إعدادات التخصيص")
    
    # استخدام أعمدة لعرض الإعدادات بشكل منظم
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🎨 المظهر")
        
        # وضع الألوان
        current_theme = st.session_state.theme
        theme_options = ["فاتح", "داكن"]
        theme_index = 0 if current_theme == 'light' else 1
        
        new_theme = st.radio(
            "الوضع اللوني:",
            theme_options,
            index=theme_index,
            key="theme_setting"
        )
        
        # حجم الخط
        current_font = st.session_state.font_size
        font_options = ["صغير", "متوسط", "كبير"]
        font_map = {"صغير": "small", "متوسط": "medium", "كبير": "large"}
        font_index = ["small", "medium", "large"].index(current_font)
        
        new_font_size = st.radio(
            "حجم الخط:",
            font_options,
            index=font_index,
            key="font_setting"
        )
    
    with col2:
        st.markdown("### 📊 التفضيلات")
        
        # عدد التوصيات
        current_rec_count = st.session_state.recommendation_count
        new_rec_count = st.slider(
            "عدد التوصيات المعروضة:",
            min_value=5,
            max_value=20,
            value=current_rec_count,
            key="rec_count_setting"
        )
        
        # جودة الصور
        current_quality = st.session_state.image_quality
        quality_options = ["منخفضة", "متوسطة", "عالية"]
        quality_index = quality_options.index(current_quality)
        
        new_image_quality = st.selectbox(
            "جودة الصور:",
            quality_options,
            index=quality_index,
            key="quality_setting"
        )
    
    # أزرار التحكم
    st.markdown("---")
    col_btn1, col_btn2, col_btn3 = st.columns(3)
    
    with col_btn1:
        if st.button("💾 حفظ الإعدادات", type="primary", use_column_width=True):
            # حفظ الإعدادات الجديدة
            st.session_state.theme = 'dark' if new_theme == "داكن" else 'light'
            st.session_state.font_size = font_map[new_font_size]
            st.session_state.recommendation_count = new_rec_count
            st.session_state.image_quality = new_image_quality
            
            # إعادة تحميل CSS مع الإعدادات الجديدة
            load_css(st.session_state.theme, st.session_state.font_size)
            
            st.success("✅ تم حفظ الإعدادات بنجاح")
            st.rerun()
    
    with col_btn2:
        if st.button("🔄 إعادة التعيين", type="secondary", use_column_width=True):
            # إعادة التعيين للإعدادات الافتراضية
            st.session_state.theme = 'light'
            st.session_state.font_size = 'medium'
            st.session_state.recommendation_count = 10
            st.session_state.image_quality = 'متوسطة'
            
            # إعادة تحميل CSS
            load_css('light', 'medium')
            
            st.success("✅ تم إعادة التعيين للإعدادات الافتراضية")
            st.rerun()
    
    with col_btn3:
        if st.button("🗑️ مسح السجل", type="secondary", use_column_width=True):
            st.session_state.viewed_movies = []
            st.session_state.compared_movies = []
            st.success("✅ تم مسح سجل المشاهدة والمقارنات")
            st.rerun()
    
    # معاينة الإعدادات
    st.markdown("---")
    st.markdown("### 👀 معاينة الإعدادات")
    
    col_preview1, col_preview2 = st.columns(2)
    
    with col_preview1:
        st.markdown("#### المظهر الحالي:")
        theme_status = "🌙 داكن" if st.session_state.theme == 'dark' else "☀️ فاتح"
        st.info(f"**الوضع:** {theme_status}")
        st.info(f"**حجم الخط:** {new_font_size}")
    
    with col_preview2:
        st.markdown("#### التفضيلات الحالية:")
        st.info(f"**عدد التوصيات:** {st.session_state.recommendation_count}")
        st.info(f"**جودة الصور:** {st.session_state.image_quality}")

# باقي الدوال تبقى كما هي...


def show_movie_comparison(df):
    """عرض صفحة مقارنة الأفلام مع دعم لأكثر من فيلم"""
    st.markdown("## ⚖️ مقارنة الأفلام")
    
    # التأكد من وجود compared_movies
    if 'compared_movies' not in st.session_state:
        st.session_state.compared_movies = []
    
    compared_movies = st.session_state.compared_movies
    
    if not compared_movies:
        st.info("📝 لم تقم بإضافة أي أفلام للمقارنة. استخدم زر 'مقارنة' في بطاقات الأفلام.")
        return
    
    st.markdown(f"### 📊 مقارنة {len(compared_movies)} أفلام")
    
    # عرض الأفلام المختارة للمقارنة في صف واحد
    if compared_movies:
        # إنشاء أعمدة ديناميكية بناءً على عدد الأفلام
        cols = st.columns(len(compared_movies))
        
        for i, movie in enumerate(compared_movies):
            if movie is not None:  # التحقق من أن الفيلم ليس None
                with cols[i]:
                    try:
                        poster_url = get_movie_poster(movie.get('title', ''), movie.get('year'))
                        st.image(poster_url, use_container_width=True)
                        st.write(f"**{movie.get('title', 'بدون عنوان')}**")
                        st.write(f"⭐ {movie.get('rating', 'N/A')}")
                        st.write(f"📅 {movie.get('year', 'N/A')}")
                        
                        # زر إزالة الفيلم من المقارنة
                        if st.button("🗑️ إزالة", key=f"remove_comp_{i}", use_container_width=True):
                            remove_from_comparison(movie)
                    except Exception as e:
                        st.error(f"❌ خطأ في عرض الفيلم: {e}")
    
    # مقارنة الإحصائيات
    st.markdown("### 📈 المقارنة الإحصائية")
    
    comparison_data = []
    for movie in compared_movies:
        if movie is not None:  # التحقق من أن الفيلم ليس None
            comparison_data.append({
                'الفلم': movie.get('title', 'بدون عنوان'),
                'التقييم': movie.get('rating', 0),
                'السنة': movie.get('year', 0),
                'المدة': movie.get('runtime', 0),
                'التصويتات': movie.get('vote', 0),
                'الجودة': movie.get('quality_score', 0) if 'quality_score' in movie else 0
            })
    
    if comparison_data:
        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df, use_container_width=True)
        
        # مخططات المقارنة
        if len(compared_movies) >= 2:
            col1, col2 = st.columns(2)
            
            with col1:
                # مخطط التقييمات
                fig_ratings = px.bar(comparison_df, x='الفلم', y='التقييم', 
                                    title='مقارنة التقييمات', color='الفلم',
                                    color_discrete_sequence=px.colors.qualitative.Set3)
                fig_ratings.update_layout(xaxis_title="", yaxis_title="التقييم")
                st.plotly_chart(fig_ratings, use_container_width=True)
            
            with col2:
                # مخطط السنوات
                fig_years = px.bar(comparison_df, x='الفلم', y='السنة', 
                                  title='مقارنة سنوات الإصدار', color='الفلم',
                                  color_discrete_sequence=px.colors.qualitative.Pastel)
                fig_years.update_layout(xaxis_title="", yaxis_title="السنة")
                st.plotly_chart(fig_years, use_container_width=True)
            
            # مخطط إضافي للمدة إذا كانت البيانات متوفرة
            if 'المدة' in comparison_df.columns and comparison_df['المدة'].sum() > 0:
                fig_runtime = px.bar(comparison_df, x='الفلم', y='المدة', 
                                    title='مقارنة مدة الأفلام', color='الفلم',
                                    color_discrete_sequence=px.colors.qualitative.Set2)
                fig_runtime.update_layout(xaxis_title="", yaxis_title="المدة (دقيقة)")
                st.plotly_chart(fig_runtime, use_container_width=True)
    
    # أزرار التحكم
    st.markdown("---")
    col_btn1, col_btn2, col_btn3 = st.columns(3)
    
    with col_btn1:
        if st.button("➕ إضافة المزيد من الأفلام", type="primary", use_container_width=True):
            st.info("💡 استخدم زر 'مقارنة' في بطاقات الأفلام لإضافة المزيد")
    
    with col_btn2:
        if st.button("🔄 تحديث المقارنة", type="secondary", use_container_width=True):
            st.rerun()
    
    with col_btn3:
        if st.button("🗑️ مسح جميع المقارنات", type="secondary", use_container_width=True):
            st.session_state.compared_movies = []
            st.success("✅ تم مسح قائمة المقارنة")
            st.rerun()
    
    # نصائح للمستخدم
    with st.expander("💡 نصائح للمقارنة"):
        st.markdown("""
        - يمكنك مقارنة حتى **5 أفلام** في وقت واحد
        - استخدم زر **'مقارنة'** في أي بطاقة فيلم لإضافتها
        - المقارنة تساعدك على:
          - اختيار أفضل فيلم للمشاهدة
          - مقارنة التقييمات والجودة
          - رؤية الفروق بين الأفلام المتشابهة
        """)
    if len(compared_movies) >= 2:
        st.markdown("### 📊 ملخص المقارنة")
    
    # حساب بعض الإحصائيات
        ratings = [m.get('rating', 0) for m in compared_movies if m is not None and m.get('rating')]
        years = [m.get('year', 0) for m in compared_movies if m is not None and m.get('year')]
    
        if ratings:
            col_stat1, col_stat2, col_stat3 = st.columns(3)
            with col_stat1:
                st.metric("أعلى تقييم", f"{max(ratings):.1f}")
            with col_stat2:
                st.metric("أقل تقييم", f"{min(ratings):.1f}")
            with col_stat3:
                st.metric("متوسط التقييمات", f"{sum(ratings)/len(ratings):.1f}")
    

def remove_from_comparison(movie):
    """إزالة فيلم من قائمة المقارنة"""
    try:
        if movie is None:
            return
            
        movie_title = movie.get('title', '')
        if not movie_title:
            return
        
        # إزالة الفيلم من القائمة
        st.session_state.compared_movies = [
            m for m in st.session_state.compared_movies 
            if m is not None and m.get('title', '') != movie_title
        ]
        
        st.success(f"✅ تمت إزالة '{movie_title}' من المقارنة")
        st.rerun()
        
    except Exception as e:
        st.error(f"❌ حدث خطأ أثناء الإزالة: {e}")

def show_user_profile():
    """عرض الملف الشخصي للمستخدم - نسخة محسنة"""
    st.markdown("## 👤 الملف الشخصي")
    
    # معلومات المستخدم الأساسية
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("### 📊 إحصائياتي")
        
        viewed_count = len(st.session_state.viewed_movies)
        st.metric("الأفلام المشاهدة", viewed_count)  # إزالة key
        
        if viewed_count > 0:
            ratings = [m.get('rating', 0) for m in st.session_state.viewed_movies if m.get('rating')]
            if ratings:
                avg_rating = np.mean(ratings)
                st.metric("متوسط التقييم", f"{avg_rating:.1f}")  # إزالة key
            
            # الأنواع المفضلة
            all_genres = []
            for movie in st.session_state.viewed_movies:
                if 'genre' in movie and movie['genre']:
                    genres = [g.strip() for g in str(movie['genre']).split(',')]
                    all_genres.extend(genres)
            
            if all_genres:
                from collections import Counter
                genre_counts = Counter(all_genres)
                if genre_counts:
                    top_genre = genre_counts.most_common(1)[0][0]
                    st.metric("النوع المفضل", top_genre)  # إزالة key
        
        st.metric("تاريخ الانضمام", st.session_state.user_profile['joined_date'])
    with col2:
        st.markdown("### 🎬 سجل المشاهدة")
        
        if st.session_state.viewed_movies:
            # خيارات الفرز والتصفية
            col_sort, col_filter = st.columns(2)
            with col_sort:
                sort_by = st.selectbox("ترتيب حسب", ["الأحدث", "الأعلى تقييماً", "الأقدم"])
            with col_filter:
                filter_genre = st.selectbox("تصفية بالنوع", ["الكل"] + list(set(
                    g for m in st.session_state.viewed_movies 
                    if m.get('genre') for g in str(m['genre']).split(',')
                )))
            
            # تطبيق الفرز والتصفية
            sorted_movies = st.session_state.viewed_movies.copy()
            
            if sort_by == "الأعلى تقييماً":
                sorted_movies.sort(key=lambda x: x.get('rating', 0), reverse=True)
            elif sort_by == "الأقدم":
                sorted_movies.sort(key=lambda x: x.get('year', 0))
            else:  # الأحدث
                sorted_movies.reverse()
            
            if filter_genre != "الكل":
                sorted_movies = [m for m in sorted_movies 
                               if m.get('genre') and filter_genre in str(m['genre'])]
            
            # عرض الأفلام
            for movie in sorted_movies[-10:]:  # آخر 10 أفلام
                with st.container():
                    st.markdown('<div class="movie-card">', unsafe_allow_html=True)
                    
                    col_a, col_b, col_c = st.columns([1, 3, 1])
                    
                    with col_a:
                        poster_url = get_movie_poster(movie.get('title', ''), movie.get('year'))
                        st.image(poster_url, width=60)
                    
                    with col_b:
                        st.write(f"**{movie.get('title', 'N/A')}** ({movie.get('year', 'N/A')})")
                        st.write(f"⭐ {movie.get('rating', 'N/A')} | 🎭 {movie.get('genre', 'N/A')}")
                    
                    with col_c:
                        if st.button("🗑️", key=f"remove_{movie.get('title', '')}", 
                                   help="إزالة من السجل"):
                            remove_from_viewed(movie)
                    
                    st.markdown('</div>', unsafe_allow_html=True)
            
            if len(sorted_movies) > 10:
                st.info(f"عرض آخر 10 أفلام من أصل {len(sorted_movies)}")
        else:
            st.info("لم تقم بمشاهدة أي أفلام بعد")
    
    # قسم الإنجازات
    st.markdown("### 🏆 إنجازاتي")
    show_achievements()

def remove_from_viewed(movie):
    """إزالة فيلم من سجل المشاهدة"""
    try:
        movie_title = movie.get('title', '')
        st.session_state.viewed_movies = [
            m for m in st.session_state.viewed_movies 
            if m.get('title', '') != movie_title
        ]
        st.success(f"✅ تمت إزالة {movie_title} من سجل المشاهدة")
        st.rerun()
    except Exception as e:
        st.error(f"❌ حدث خطأ أثناء الإزالة: {e}")

def show_achievements():
    """عرض إنجازات المستخدم"""
    achievements = []
    viewed_count = len(st.session_state.viewed_movies)
    
    if viewed_count >= 1:
        achievements.append("🎬 مشاهد مبتدئ (فيلم واحد)")
    if viewed_count >= 5:
        achievements.append("🎭 محب للأفلام (5 أفلام)")
    if viewed_count >= 10:
        achievements.append("🎥 ناقد سينمائي (10 أفلام)")
    if viewed_count >= 20:
        achievements.append("🏆 خبير سينمائي (20 فيلم)")
    
    # تحقيق الإنجازات بناءً على التفضيلات
    if st.session_state.user_preferences.get('favorite_genres'):
        achievements.append("🎯 محدد التفضيلات")
    
    if achievements:
        for achievement in achievements:
            st.success(achievement)
    else:
        st.info("ابدأ بمشاهدة الأفلام لكسب الإنجازات!")

def show_settings():
    """عرض صفحة الإعدادات - نسخة محسنة وآمنة"""
    st.markdown("## ⚙️ إعدادات التخصيص")
    
    # التأكد من وجود القيم في حالة الجلسة
    if not hasattr(st.session_state, 'theme'):
        st.session_state.theme = 'light'
    if not hasattr(st.session_state, 'font_size'):
        st.session_state.font_size = 'medium'
    if not hasattr(st.session_state, 'recommendation_count'):
        st.session_state.recommendation_count = 10
    if not hasattr(st.session_state, 'image_quality'):
        st.session_state.image_quality = 'متوسطة'
    
    st.markdown('<div class="custom-settings">', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🎨 المظهر")
        
        # وضع الألوان
        theme_options = ["فاتح", "داكن"]
        theme_index = 0 if st.session_state.theme == 'light' else 1
        
        new_theme = st.radio(
            "الوضع اللوني:",
            theme_options,
            index=theme_index,
            key="theme_selector"
        )
        
        # حجم الخط
        font_options = ["صغير", "متوسط", "كبير"]
        font_map = {"صغير": "small", "متوسط": "medium", "كبير": "large"}
        font_index = ["small", "medium", "large"].index(st.session_state.font_size)
        
        new_font_size = st.radio(
            "حجم الخط:",
            font_options,
            index=font_index,
            key="font_selector"
        )
    
    with col2:
        st.markdown("### 📊 التفضيلات")
        
        # عدد التوصيات
        new_rec_count = st.slider(
            "عدد التوصيات المعروضة:",
            min_value=5,
            max_value=20,
            value=st.session_state.recommendation_count,
            key="rec_count_slider"
        )
        
        # جودة الصور
        quality_options = ["منخفضة", "متوسطة", "عالية"]
        quality_index = quality_options.index(st.session_state.image_quality)
        
        new_image_quality = st.selectbox(
            "جودة الصور:",
            quality_options,
            index=quality_index,
            key="quality_selector"
        )
    
    # أزرار التحكم
    st.markdown("---")
    col_btn1, col_btn2, col_btn3 = st.columns(3)
    
    with col_btn1:
        if st.button("💾 حفظ الإعدادات", type="primary", use_container_width=True):
            # حفظ الإعدادات الجديدة
            st.session_state.theme = 'dark' if new_theme == "داكن" else 'light'
            st.session_state.font_size = font_map[new_font_size]
            st.session_state.recommendation_count = new_rec_count
            st.session_state.image_quality = new_image_quality
            
            # إعادة تحميل CSS مع الإعدادات الجديدة
            load_css(st.session_state.theme, st.session_state.font_size)
            
            st.success("✅ تم حفظ الإعدادات بنجاح")
            st.rerun()
    
    with col_btn2:
        if st.button("🔄 إعادة التعيين", type="secondary", use_container_width=True):
            # إعادة التعيين للإعدادات الافتراضية
            st.session_state.theme = 'light'
            st.session_state.font_size = 'medium'
            st.session_state.recommendation_count = 10
            st.session_state.image_quality = 'متوسطة'
            
            # إعادة تحميل CSS
            load_css('light', 'medium')
            
            st.success("✅ تم إعادة التعيين للإعدادات الافتراضية")
            st.rerun()
    
    with col_btn3:
        if st.button("🗑️ مسح السجل", type="secondary", use_container_width=True):
            st.session_state.viewed_movies = []
            st.session_state.compared_movies = []
            st.success("✅ تم مسح سجل المشاهدة والمقارنات")
            st.rerun()
    
    # معاينة الإعدادات
    st.markdown("---")
    st.markdown("### 👀 معاينة الإعدادات")
    
    col_preview1, col_preview2 = st.columns(2)
    
    with col_preview1:
        st.markdown("#### المظهر الحالي:")
        theme_status = "🌙 داكن" if st.session_state.theme == 'dark' else "☀️ فاتح"
        st.info(f"**الوضع:** {theme_status}")
        st.info(f"**حجم الخط:** {new_font_size}")
    
    with col_preview2:
        st.markdown("#### التفضيلات الحالية:")
        st.info(f"**عدد التوصيات:** {st.session_state.recommendation_count}")
        st.info(f"**جودة الصور:** {st.session_state.image_quality}")
    
    st.markdown('</div>', unsafe_allow_html=True)



if __name__ == "__main__":

    main()

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from collections import Counter
import re

class AnalyticsEngine:
    def __init__(self):
        pass
    
    def plot_rating_distribution(self, df):
        """رسم توزيع التقييمات"""
        if df is None or df.empty or 'rating' not in df.columns:
            return self._create_empty_plot("لا توجد بيانات كافية لعرض التوزيع")
        
        try:
            valid_ratings = df['rating'].dropna()
            if len(valid_ratings) == 0:
                return self._create_empty_plot("لا توجد تقييمات لعرضها")
            
            fig = px.histogram(
                valid_ratings, 
                nbins=20,
                title='توزيع تقييمات الأفلام',
                labels={'value': 'التقييم', 'count': 'عدد الأفلام'}
            )
            fig.update_layout(
                xaxis_title="التقييم",
                yaxis_title="عدد الأفلام",
                template="plotly_white"
            )
            return fig
        except Exception as e:
            print(f"Error in rating distribution: {e}")
            return self._create_empty_plot("خطأ في عرض التوزيع")
    
    def plot_runtime_distribution(self, df):
        """رسم توزيع مدة الأفلام"""
        if df is None or df.empty or 'runtime' not in df.columns:
            return self._create_empty_plot("بيانات المدة غير متوفرة")
        
        try:
            valid_runtime = df[df['runtime'] > 0]['runtime'].dropna()
            if len(valid_runtime) == 0:
                return self._create_empty_plot("لا توجد بيانات مدة صالحة")
            
            fig = px.histogram(
                valid_runtime,
                nbins=30,
                title='توزيع مدة الأفلام',
                labels={'value': 'المدة (دقيقة)', 'count': 'عدد الأفلام'}
            )
            fig.update_layout(
                xaxis_title="المدة (دقيقة)",
                yaxis_title="عدد الأفلام",
                template="plotly_white"
            )
            return fig
        except Exception as e:
            print(f"Error in runtime distribution: {e}")
            return self._create_empty_plot("خطأ في عرض توزيع المدة")
    
    def plot_ratings_over_time(self, df):
        """رسم تطور التقييمات عبر الزمن"""
        if df is None or df.empty or 'year' not in df.columns or 'rating' not in df.columns:
            return self._create_empty_plot("بيانات غير كافية للتحليل الزمني")
        
        try:
            yearly_stats = df.groupby('year').agg({
                'rating': 'mean',
                'title': 'count'
            }).reset_index()
            
            yearly_stats = yearly_stats[yearly_stats['title'] >= 3]  # سنوات بها 3 أفلام على الأقل
            
            if len(yearly_stats) == 0:
                return self._create_empty_plot("لا توجد بيانات كافية للتحليل الزمني")
            
            fig = px.line(
                yearly_stats,
                x='year',
                y='rating',
                title='تطور متوسط التقييمات عبر السنين',
                labels={'year': 'السنة', 'rating': 'متوسط التقييم'}
            )
            fig.update_layout(template="plotly_white")
            return fig
        except Exception as e:
            print(f"Error in ratings over time: {e}")
            return self._create_empty_plot("خطأ في التحليل الزمني")
    
    def plot_movies_per_year(self, df):
        """رسم عدد الأفلام عبر السنين"""
        if df is None or df.empty or 'year' not in df.columns:
            return self._create_empty_plot("بيانات السنة غير متوفرة")
        
        try:
            movies_per_year = df['year'].value_counts().sort_index()
            
            if len(movies_per_year) == 0:
                return self._create_empty_plot("لا توجد بيانات عن الأفلام عبر السنين")
            
            fig = px.area(
                x=movies_per_year.index,
                y=movies_per_year.values,
                title='عدد الأفلام المصدرة كل سنة',
                labels={'x': 'السنة', 'y': 'عدد الأفلام'}
            )
            fig.update_layout(template="plotly_white")
            return fig
        except Exception as e:
            print(f"Error in movies per year: {e}")
            return self._create_empty_plot("خطأ في عرض عدد الأفلام")
    
    def plot_popular_genres(self, df):
        """رسم الأنواع الأكثر شيوعاً"""
        if df is None or df.empty or 'genre' not in df.columns:
            return self._create_empty_plot("بيانات الأنواع غير متوفرة")
        
        try:
            # تفريغ الأنواع
            all_genres = []
            for genre_str in df['genre'].dropna():
                if isinstance(genre_str, str) and genre_str != '':
                    # تنظيف النص وإزالة الأحرف الخاصة
                    clean_genre_str = re.sub(r'[^\w\s,]', '', genre_str)
                    genres = [g.strip() for g in clean_genre_str.split(',')]
                    all_genres.extend(genres)
            
            if len(all_genres) == 0:
                return self._create_empty_plot("لا توجد بيانات عن الأنواع")
            
            genre_counts = pd.Series(all_genres).value_counts().head(15)
            
            fig = px.bar(
                x=genre_counts.values,
                y=genre_counts.index,
                orientation='h',
                title='أكثر 15 نوع سينمائي شيوعاً',
                labels={'x': 'عدد الأفلام', 'y': 'النوع'}
            )
            fig.update_layout(template="plotly_white")
            return fig
        except Exception as e:
            print(f"Error in popular genres: {e}")
            return self._create_empty_plot("خطأ في عرض الأنواع")
    
    def plot_top_rated_genres(self, df):
        """رسم الأنواع الأعلى تقييماً - الإصدار المحسّن"""
        if df is None or df.empty or 'genre' not in df.columns or 'rating' not in df.columns:
            return self._create_empty_plot("بيانات غير كافية لتحليل الأنواع")
    
        try:
            genre_ratings = []
        
        # جمع كل الأنواع الفريدة بطريقة آمنة
            all_genres = set()
            for genre_str in df['genre'].dropna():
                if isinstance(genre_str, str) and genre_str.strip() != '':
                    try:
                    # تنظيف النص وإزالة الأحرف الخاصة
                        clean_genre_str = re.sub(r'[^\w\s,]', '', genre_str)
                        genres = [g.strip() for g in clean_genre_str.split(',') if g.strip()]
                        all_genres.update(genres)
                    except Exception as e:
                        print(f"Warning: Error processing genre string '{genre_str}': {e}")
                        continue
        
            if len(all_genres) == 0:
                return self._create_empty_plot("لا توجد أنواع لتحليلها")
        
        # حساب متوسط التقييم لكل نوع
            for genre in all_genres:
                try:
                    genre_movies = []
                    for idx, movie in df.iterrows():
                        if pd.notna(movie.get('genre')) and isinstance(movie['genre'], str) and movie['genre'].strip() != '':
                            try:
                                clean_movie_genres = re.sub(r'[^\w\s,]', '', str(movie['genre']))
                                movie_genres = [g.strip() for g in clean_movie_genres.split(',') if g.strip()]
                                if genre in movie_genres and pd.notna(movie.get('rating')):
                                    genre_movies.append(movie)
                            except:
                                continue
                
                    if len(genre_movies) >= 2:  # على الأقل فيلمين
                        ratings = [float(movie['rating']) for movie in genre_movies if pd.notna(movie.get('rating'))]
                        if ratings:
                            avg_rating = sum(ratings) / len(ratings)
                            genre_ratings.append({
                                'genre': genre,
                                'avg_rating': avg_rating,
                                'movie_count': len(genre_movies)
                            })
                except Exception as e:
                    print(f"Warning: Error processing genre '{genre}': {e}")
                    continue
        
            if not genre_ratings:
                return self._create_empty_plot("لا توجد أنواع ذات بيانات كافية")
        
        # تحويل إلى DataFrame وترتيب
            genre_df = pd.DataFrame(genre_ratings)
            if genre_df.empty:
                return self._create_empty_plot("لا توجد بيانات للعرض")
            
            top_genres = genre_df.nlargest(10, 'avg_rating')  # أعلى 10 فقط
        
        # إنشاء الرسم البياني
            fig = px.bar(
                top_genres,
                x='avg_rating',
                y='genre',
                orientation='h',
                title='أعلى 10 أنواع تقييماً (فيلمين على الأقل)',
                labels={'avg_rating': 'متوسط التقييم', 'genre': 'النوع'},
                color='avg_rating',
                color_continuous_scale='viridis'
            )
        
            fig.update_layout(
                template="plotly_white",
                xaxis_title="متوسط التقييم",
                yaxis_title="",
                showlegend=False,
                height=400
            )
        
            return fig
            
        except Exception as e:
            print(f"Error in plot_top_rated_genres: {e}")
            return self._create_empty_plot("حدث خطأ في تحليل الأنواع")
    
    def get_top_directors(self, df):
        """الحصول على المخرجين الأكثر إنتاجاً"""
        if df is None or df.empty or 'director' not in df.columns:
            return pd.DataFrame()
        
        try:
            director_stats = df[df['director'].notna() & (df['director'] != 'غير معروف')]
            
            if len(director_stats) == 0:
                return pd.DataFrame()
            
            # تقسيم المخرجين في حالة وجود أكثر من مخرج
            all_directors = []
            for directors in director_stats['director']:
                if isinstance(directors, str) and directors != '':
                    # تنظيف النص
                    clean_directors = re.sub(r'[^\w\s,]', '', directors)
                    director_list = [d.strip() for d in clean_directors.split(',')]
                    all_directors.extend(director_list)
            
            if len(all_directors) == 0:
                return pd.DataFrame()
            
            director_counts = pd.Series(all_directors).value_counts().reset_index()
            director_counts.columns = ['المخرج', 'عدد الأفلام']
            
            return director_counts.head(20)
        except Exception as e:
            print(f"Error getting top directors: {e}")
            return pd.DataFrame()
    
    def get_top_actors(self, df):
        """الحصول على الممثلين الأكثر ظهوراً"""
        if df is None or df.empty or 'cast' not in df.columns:
            return pd.DataFrame()
        
        try:
            all_actors = []
            for cast_str in df['cast'].dropna():
                if isinstance(cast_str, str) and cast_str != 'غير معروف':
                    # تنظيف النص
                    clean_cast = re.sub(r'[^\w\s,]', '', cast_str)
                    actors = [a.strip() for a in clean_cast.split(',')]
                    all_actors.extend(actors[:5])  # أول 5 ممثلين فقط
            
            if len(all_actors) == 0:
                return pd.DataFrame()
            
            actor_counts = pd.Series(all_actors).value_counts().reset_index()
            actor_counts.columns = ['الممثل', 'عدد الأفلام']
            
            return actor_counts.head(20)
        except Exception as e:
            print(f"Error getting top actors: {e}")
            return pd.DataFrame()
    
    def plot_country_analysis(self, df):
        """رسم تحليل البلدان"""
        if df is None or df.empty or 'country' not in df.columns:
            return self._create_empty_plot("بيانات البلدان غير متوفرة")
        
        try:
            all_countries = []
            for country_str in df['country'].dropna():
                if isinstance(country_str, str):
                    # تنظيف النص
                    clean_country_str = re.sub(r'[^\w\s,]', '', country_str)
                    countries = [c.strip() for c in clean_country_str.split(',')]
                    all_countries.extend(countries)
            
            if len(all_countries) == 0:
                return self._create_empty_plot("لا توجد بيانات عن البلدان")
            
            country_counts = pd.Series(all_countries).value_counts().head(15)
            
            fig = px.pie(
                values=country_counts.values,
                names=country_counts.index,
                title='توزيع الأفلام حسب البلد'
            )
            fig.update_layout(template="plotly_white")
            return fig
        except Exception as e:
            print(f"Error in country analysis: {e}")
            return self._create_empty_plot("خطأ في تحليل البلدان")
    
    def plot_language_analysis(self, df):
        """رسم تحليل اللغات"""
        if df is None or df.empty or 'language' not in df.columns:
            return self._create_empty_plot("بيانات اللغات غير متوفرة")
        
        try:
            all_languages = []
            for lang_str in df['language'].dropna():
                if isinstance(lang_str, str):
                    # تنظيف النص
                    clean_lang_str = re.sub(r'[^\w\s,]', '', lang_str)
                    languages = [l.strip() for l in clean_lang_str.split(',')]
                    all_languages.extend(languages)
            
            if len(all_languages) == 0:
                return self._create_empty_plot("لا توجد بيانات عن اللغات")
            
            lang_counts = pd.Series(all_languages).value_counts().head(10)
            
            fig = px.bar(
                x=lang_counts.values,
                y=lang_counts.index,
                orientation='h',
                title='أكثر اللغات استخداماً في الأفلام',
                labels={'x': 'عدد الأفلام', 'y': 'اللغة'}
            )
            fig.update_layout(template="plotly_white")
            return fig
        except Exception as e:
            print(f"Error in language analysis: {e}")
            return self._create_empty_plot("خطأ في تحليل اللغات")
    
    def _create_empty_plot(self, message):
        """إنشاء رسم بياني فارغ مع رسالة"""
        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=16)
        )
        fig.update_layout(
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            width=500,
            height=300
        )
        return fig
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
import joblib
from fuzzywuzzy import process
import re
import random
from datetime import datetime

class AdvancedMovieRecommender:
    def __init__(self):
        self.tfidf = TfidfVectorizer(max_features=500, stop_words='english')
        self.scaler = MinMaxScaler()
        self.similarity_matrix = None
    
    def get_recommendations(self, df, user_preferences, n_recommendations=10):
        """الحصول على توصيات مخصصة بناءً على التفضيلات"""
        if df is None or df.empty:
            return self._get_fallback_recommendations(df, n_recommendations)
        
        try:
            # تطبيق الفلترة الحقيقية
            filtered_movies = self._apply_real_filters(df, user_preferences)
            
            if len(filtered_movies) == 0:
                return self._get_fallback_recommendations(df, n_recommendations)
            
            # حساب التوصيات
            recommendations = self._calculate_recommendations(filtered_movies, user_preferences, n_recommendations)
            
            return recommendations
            
        except Exception as e:
            print(f"Error in get_recommendations: {e}")
            return self._get_fallback_recommendations(df, n_recommendations)
    
    def _apply_real_filters(self, df, preferences):
        """تطبيق فلترة حقيقية بناءً على التفضيلات - الدالة المطلوبة"""
        filtered_df = df.copy()
        
        # 1. فلترة حسب التقييم الأدنى
        if 'min_rating' in preferences and preferences['min_rating'] > 0:
            min_rating = float(preferences['min_rating'])
            filtered_df = filtered_df[filtered_df['rating'] >= min_rating]
        
        # 2. فلترة حسب السنة الأدنى
        if 'min_year' in preferences and preferences['min_year'] > 0:
            min_year = int(preferences['min_year'])
            filtered_df = filtered_df[filtered_df['year'] >= min_year]
        
        # 3. فلترة حسب الأنواع المفضلة
        if 'favorite_genres' in preferences and preferences['favorite_genres']:
            favorite_genres = [genre.strip().lower() for genre in preferences['favorite_genres']]
            
            if favorite_genres:
                genre_filter = filtered_df['genre'].apply(
                    lambda x: self._check_real_genre_match(x, favorite_genres)
                )
                filtered_df = filtered_df[genre_filter]
        
        return filtered_df
    
    def _check_real_genre_match(self, movie_genres, user_genres):
        """فحص تطابق حقيقي للأنواع"""
        if pd.isna(movie_genres) or not isinstance(movie_genres, str) or movie_genres.strip() == '':
            return False
        
        try:
            movie_genres_clean = re.sub(r'[^\w\s,]', '', movie_genres.lower())
            movie_genre_list = [genre.strip() for genre in movie_genres_clean.split(',')]
            
            for user_genre in user_genres:
                user_genre_clean = user_genre.lower().strip()
                for movie_genre in movie_genre_list:
                    if user_genre_clean in movie_genre or movie_genre in user_genre_clean:
                        return True
            return False
        except Exception as e:
            print(f"Error in genre matching: {e}")
            return False
    
    def _calculate_recommendations(self, filtered_movies, preferences, n_recommendations):
        """حساب التوصيات بناءً على الأفلام المفلترة"""
        try:
            if len(filtered_movies) == 0:
                return pd.DataFrame()
            
            if len(filtered_movies) <= n_recommendations:
                return filtered_movies.head(n_recommendations)
            
            # حساب نقاط التوصية
            filtered_movies = filtered_movies.copy()
            filtered_movies['recommendation_score'] = self._calculate_recommendation_score(filtered_movies, preferences)
            
            # ترتيب حسب النقاط
            recommendations = filtered_movies.sort_values('recommendation_score', ascending=False).head(n_recommendations)
            
            return recommendations
            
        except Exception as e:
            print(f"Error in recommendations calculation: {e}")
            return filtered_movies.nlargest(n_recommendations, 'rating')
    
    def _calculate_recommendation_score(self, df, preferences):
        """حساب نقاط التوصية"""
        try:
            scores = np.zeros(len(df))
            
            # وزن التقييم (40%)
            if 'rating' in df.columns:
                rating_normalized = (df['rating'] - df['rating'].min()) / (df['rating'].max() - df['rating'].min())
                scores += 0.4 * rating_normalized.fillna(0)
            
            # وزن عدد التصويتات (30%)
            if 'vote' in df.columns:
                vote_scores = np.log1p(df['vote']) / np.log1p(df['vote'].max() + 1)
                scores += 0.3 * vote_scores.fillna(0)
            
            # وزن مطابقة الأنواع (20%)
            if 'favorite_genres' in preferences and preferences['favorite_genres']:
                genre_scores = df['genre'].apply(
                    lambda x: self._calculate_genre_match_score(x, preferences['favorite_genres'])
                )
                scores += 0.2 * genre_scores.fillna(0)
            
            # وزن الحداثة (10%)
            if 'year' in df.columns:
                current_year = datetime.now().year
                recency_scores = (df['year'] - df['year'].min()) / (current_year - df['year'].min())
                scores += 0.1 * recency_scores.fillna(0)
            
            return scores
            
        except Exception as e:
            print(f"Error in score calculation: {e}")
            return np.ones(len(df))
    
    def _calculate_genre_match_score(self, movie_genres, user_genres):
        """حساب درجة مطابقة الأنواع"""
        if not user_genres or not movie_genres or pd.isna(movie_genres):
            return 0.0
        
        try:
            movie_genres_clean = re.sub(r'[^\w\s,]', '', str(movie_genres).lower())
            movie_genre_list = [genre.strip() for genre in movie_genres_clean.split(',')]
            user_genre_list = [genre.strip().lower() for genre in user_genres]
            
            matching_genres = 0
            for user_genre in user_genre_list:
                for movie_genre in movie_genre_list:
                    if user_genre in movie_genre or movie_genre in user_genre:
                        matching_genres += 1
                        break
            
            match_score = matching_genres / len(user_genre_list) if user_genre_list else 0
            return min(1.0, match_score)
            
        except Exception as e:
            print(f"Error in genre match score: {e}")
            return 0.0
    
    def get_diverse_recommendations(self, df, preferences, n_recommendations=10):
        """الحصول على توصيات متنوعة"""
        try:
            # تطبيق الفلترة الأساسية
            filtered_movies = self._apply_real_filters(df, preferences)
            
            if len(filtered_movies) == 0:
                return self._get_fallback_recommendations(df, n_recommendations)
            
            # إنشاء توصيات متنوعة
            diverse_recommendations = []
            
            # مجموعة 1: أفضل التقييمات (50%)
            top_rated = filtered_movies.nlargest(int(n_recommendations * 0.6), 'rating')
            diverse_recommendations.extend(top_rated.to_dict('records'))
            
            # مجموعة 2: أحدث الأفلام (30%)
            recent_movies = filtered_movies.nlargest(int(n_recommendations * 0.8), 'year')
            recent_unique = [m for m in recent_movies.to_dict('records') if m not in diverse_recommendations]
            diverse_recommendations.extend(recent_unique[:int(n_recommendations * 0.3)])
            
            # مجموعة 3: عشوائية للاكتشاف (20%)
            remaining = n_recommendations - len(diverse_recommendations)
            if remaining > 0 and len(filtered_movies) > remaining:
                random_movies = filtered_movies.sample(remaining)
                random_unique = [m for m in random_movies.to_dict('records') if m not in diverse_recommendations]
                diverse_recommendations.extend(random_unique)
            
            # تحويل إلى DataFrame
            final_df = pd.DataFrame(diverse_recommendations).head(n_recommendations)
            
            return final_df
            
        except Exception as e:
            print(f"Error in diverse recommendations: {e}")
            return self.get_recommendations(df, preferences, n_recommendations)
    
    def count_matching_movies(self, df, preferences):
        """عد الأفلام المطابقة للمعايير - دالة مساعدة للعرض"""
        try:
            filtered_movies = self._apply_real_filters(df, preferences)
            return len(filtered_movies)
        except Exception as e:
            print(f"Error counting movies: {e}")
            return 0
    
    def _filter_movies(self, df, preferences):
        """الدالة الأصلية للتوافق مع الكود القديم"""
        return self._apply_real_filters(df, preferences)
    
    def _check_genre_match(self, movie_genres, user_genres):
        """الدالة الأصلية للتوافق"""
        return self._check_real_genre_match(movie_genres, user_genres)
    
    def _get_fallback_recommendations(self, df, n_recommendations):
        """التوصيات الاحتياطية"""
        if df is None or df.empty:
            return pd.DataFrame()
        
        try:
            return df.nlargest(n_recommendations, 'rating')
        except:
            return df.head(n_recommendations) if len(df) > 0 else pd.DataFrame()

    # الدوال الأخرى الموجودة سابقاً تبقى كما هي
    def content_based_recommendations(self, movie_title, df, n_recommendations=5):
        """توصيات بناءً على فيلم محدد"""
        if df is None or df.empty:
            return self._get_fallback_recommendations(df, n_recommendations)
        
        try:
            movie_titles = df['title'].tolist()
            best_match = process.extractOne(movie_title, movie_titles)
            
            if best_match and best_match[1] > 80:
                matched_title = best_match[0]
                movie_idx = df[df['title'] == matched_title].index[0]
                
                similarity_matrix = self._build_similarity_matrix(df)
                similar_indices = similarity_matrix[movie_idx].argsort()[-n_recommendations-1:-1][::-1]
                recommendations = df.iloc[similar_indices]
                
                return recommendations
            else:
                return self._get_fallback_recommendations(df, n_recommendations)
        except Exception as e:
            print(f"Error in content_based_recommendations: {e}")
            return self._get_fallback_recommendations(df, n_recommendations)
    
    def _build_similarity_matrix(self, df):
        """بناء مصفوفة التشابه بين الأفلام"""
        try:
            features = []
            
            for _, movie in df.iterrows():
                feature_vec = []
                
                feature_vec.extend([
                    movie.get('rating', 0),
                    np.log1p(movie.get('vote', 0))
                ])
                
                if 'genre' in movie and pd.notna(movie['genre']) and movie['genre'] != '':
                    try:
                        clean_genres = re.sub(r'[^\w\s,]', '', str(movie['genre']))
                        genre_text = ' '.join([g.strip() for g in clean_genres.split(',')])
                        genre_vec = self.tfidf.fit_transform([genre_text]).toarray()[0]
                        feature_vec.extend(genre_vec.tolist())
                    except:
                        feature_vec.extend([0] * 10)
                else:
                    feature_vec.extend([0] * 10)
                
                features.append(feature_vec)
            
            features = np.array(features)
            features = self.scaler.fit_transform(features)
            
            similarity_matrix = cosine_similarity(features)
            
            return similarity_matrix
        except Exception as e:
            print(f"Error in build_similarity_matrix: {e}")
            return np.eye(len(df))
    
    def hybrid_recommendations(self, user_preferences, df, n_recommendations=10):
        """توصيات هجينة تجمع بين الطرق المختلفة"""
        if df is None or df.empty:
            return self._get_fallback_recommendations(df, n_recommendations)
        
        try:
            # التوصيات القائمة على المحتوى
            content_recs = self.get_recommendations(df, user_preferences, n_recommendations * 2)
            
            # التوصيات القائمة على الشعبية
            popularity_recs = df.nlargest(n_recommendations * 2, 'vote')
            
            # دمج التوصيات
            hybrid_recs = pd.concat([content_recs, popularity_recs]).drop_duplicates()
            
            if len(hybrid_recs) > n_recommendations:
                hybrid_recs = hybrid_recs.head(n_recommendations)
            
            return hybrid_recs
        except Exception as e:
            print(f"Error in hybrid_recommendations: {e}")
            return self._get_fallback_recommendations(df, n_recommendations)
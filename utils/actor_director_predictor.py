import pandas as pd
import numpy as np
from collections import Counter
import re

class ActorDirectorPredictor:
    def __init__(self):
        self.actor_stats = {}
        self.director_stats = {}
        
    def analyze_actor_performance(self, df, actor_name):
        """تحليل أداء الممثل السابق"""
        try:
            if 'cast' not in df.columns:
                return None
                
            # البحث عن أفلام الممثل
            actor_movies = df[df['cast'].str.contains(actor_name, case=False, na=False)]
            
            if actor_movies.empty:
                return None
            
            # حساب الإحصائيات
            stats = {
                'total_movies': len(actor_movies),
                'avg_rating': actor_movies['rating'].mean(),
                'best_rating': actor_movies['rating'].max(),
                'avg_votes': actor_movies['vote'].mean(),
                'common_genres': self._get_common_genres(actor_movies),
                'success_rate': len(actor_movies[actor_movies['rating'] >= 7.0]) / len(actor_movies)
            }
            
            return stats
            
        except Exception as e:
            print(f"Error analyzing actor performance: {e}")
            return None
    
    def analyze_director_performance(self, df, director_name):
        """تحليل أداء المخرج السابق"""
        try:
            if 'director' not in df.columns:
                return None
                
            # البحث عن أفلام المخرج
            director_movies = df[df['director'].str.contains(director_name, case=False, na=False)]
            
            if director_movies.empty:
                return None
            
            # حساب الإحصائيات
            stats = {
                'total_movies': len(director_movies),
                'avg_rating': director_movies['rating'].mean(),
                'best_rating': director_movies['rating'].max(),
                'avg_votes': director_movies['vote'].mean(),
                'common_genres': self._get_common_genres(director_movies),
                'success_rate': len(director_movies[director_movies['rating'] >= 7.0]) / len(director_movies)
            }
            
            return stats
            
        except Exception as e:
            print(f"Error analyzing director performance: {e}")
            return None
    
    def _get_common_genres(self, movies_df):
        """الحصول على الأنواع الشائعة"""
        try:
            all_genres = []
            for genre_str in movies_df['genre'].dropna():
                if isinstance(genre_str, str):
                    genres = [g.strip() for g in genre_str.split(',')]
                    all_genres.extend(genres)
            
            if not all_genres:
                return []
            
            genre_counts = Counter(all_genres)
            return [genre for genre, count in genre_counts.most_common(3)]
            
        except Exception as e:
            print(f"Error getting common genres: {e}")
            return []
    
    def predict_actor_success(self, actor_data, df):
        """تنبؤ نجاح الممثل (نسخة محسنة)"""
        try:
            actor_name = actor_data.get('name', '')
            actor_stats = self.analyze_actor_performance(df, actor_name)
            
            # درجة النجاح الأساسية
            success_score = 6.0
            
            # عوامل التأثير
            factors = {}
            
            # تحليل التاريخ السابق
            if actor_stats:
                success_score += (actor_stats['avg_rating'] - 6.0) * 0.5
                success_score += actor_stats['success_rate'] * 2
                factors['تاريخ الأداء'] = round((actor_stats['avg_rating'] - 6.0) * 0.5, 2)
            
            # سنوات الخبرة
            experience = actor_data.get('experience_years', 0)
            exp_factor = min(2.0, experience * 0.1)
            success_score += exp_factor
            factors['الخبرة'] = round(exp_factor, 2)
            
            # نوع الدور
            role_type = actor_data.get('role_type', '')
            if role_type in ['بطل', 'شرير']:
                success_score += 0.8
                factors['نوع الدور'] = 0.8
            
            # عوامل الجودة
            if actor_data.get('is_lead_role', False):
                success_score += 0.6
                factors['دور رئيسي'] = 0.6
            
            if actor_data.get('has_chemistry_coactors', False):
                success_score += 0.4
                factors['كيمياء مع الطاقم'] = 0.4
            
            if actor_data.get('is_challenging_role', False):
                success_score += 0.5
                factors['دور تحدي'] = 0.5
            
            # ضبط النطاق والثقة
            success_score = max(0, min(10, round(success_score, 1)))
            confidence = self._calculate_confidence(actor_stats, factors)
            
            return {
                'success_score': success_score,
                'confidence': confidence,
                'factors': factors,
                'historical_stats': actor_stats,
                'actor_name': actor_name
            }
            
        except Exception as e:
            print(f"Actor prediction error: {e}")
            return self._get_fallback_prediction(actor_data, 'actor')
    
    def predict_director_success(self, director_data, df):
        """تنبؤ نجاح المخرج (نسخة محسنة)"""
        try:
            director_name = director_data.get('name', '')
            director_stats = self.analyze_director_performance(df, director_name)
            
            # درجة النجاح الأساسية
            success_score = 6.5
            
            # عوامل التأثير
            factors = {}
            
            # تحليل التاريخ السابق
            if director_stats:
                success_score += (director_stats['avg_rating'] - 6.0) * 0.6
                success_score += director_stats['success_rate'] * 2.5
                factors['السجل السابق'] = round((director_stats['avg_rating'] - 6.0) * 0.6, 2)
            
            # حجم المشروع
            project_scale = director_data.get('project_scale', 'متوسط')
            scale_factors = {'منخفض': 0.3, 'متوسط': 0.8, 'كبير': 1.3, 'ضخم': 1.8}
            scale_factor = scale_factors.get(project_scale, 0.8)
            success_score += scale_factor
            factors['حجم المشروع'] = scale_factor
            
            # الميزانية
            budget = director_data.get('budget_millions', 50)
            budget_factor = min(1.5, budget * 0.01)
            success_score += budget_factor
            factors['الميزانية'] = round(budget_factor, 2)
            
            # عوامل الجودة
            if director_data.get('has_previous_success', False):
                success_score += 0.7
                factors['نجاحات سابقة'] = 0.7
            
            if director_data.get('has_strong_cast', False):
                success_score += 0.6
                factors['طاقم قوي'] = 0.6
            
            if director_data.get('is_original_concept', False):
                success_score += 0.5
                factors['فكرة أصلية'] = 0.5
            
            # ضبط النطاق والثقة
            success_score = max(0, min(10, round(success_score, 1)))
            confidence = self._calculate_confidence(director_stats, factors)
            
            return {
                'success_score': success_score,
                'confidence': confidence,
                'factors': factors,
                'historical_stats': director_stats,
                'director_name': director_name
            }
            
        except Exception as e:
            print(f"Director prediction error: {e}")
            return self._get_fallback_prediction(director_data, 'director')
    
    def _calculate_confidence(self, stats, factors):
        """حساب ثقة التنبؤ"""
        base_confidence = 70.0
        
        if stats:
            base_confidence += 15.0
        
        # زيادة الثقة بناءً على عدد عوامل التأثير
        base_confidence += min(10, len(factors) * 2)
        
        return min(95, round(base_confidence, 1))
    
    def _get_fallback_prediction(self, data, person_type):
        """تنبؤ احتياطي"""
        base_score = 6.0 if person_type == 'actor' else 6.5
        
        return {
            'success_score': base_score,
            'confidence': 60.0,
            'factors': {},
            'historical_stats': None,
            f'{person_type}_name': data.get('name', person_type),
            'note': 'تنبؤ باستخدام الخوارزمية الاحتياطية'
        }
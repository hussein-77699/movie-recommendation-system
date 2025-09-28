import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import joblib
import os

class AdvancedMoviePredictor:
    def __init__(self):
        self.model = None
        self.genre_encoder = LabelEncoder()
        self.is_trained = False
        self.model_path = "models/movie_predictor_model.pkl"
        
    def prepare_training_data(self, df):
        """تحضير البيانات للتدريب"""
        try:
            # نسخة من البيانات
            train_df = df.copy()
            
            # استخراج الميزات من الأنواع
            def extract_genre_features(genre_str):
                if pd.isna(genre_str) or not isinstance(genre_str, str):
                    return [0] * 10
                
                # الأنواع الرئيسية
                main_genres = ['Action', 'Drama', 'Comedy', 'Romance', 'Thriller', 
                              'Horror', 'Sci-Fi', 'Adventure', 'Crime', 'Fantasy']
                
                features = [1 if genre in genre_str else 0 for genre in main_genres]
                return features
            
            # تطبيق استخراج الميزات
            genre_features = train_df['genre'].apply(extract_genre_features)
            genre_df = pd.DataFrame(genre_features.tolist(), 
                                  columns=[f'genre_{i}' for i in range(10)])
            
            # الميزات الأساسية
            features_df = pd.DataFrame({
                'year': train_df['year'],
                'runtime': train_df['runtime'].fillna(120),
                'vote_count': train_df['vote'].fillna(0)
            })
            
            # دمج الميزات
            X = pd.concat([features_df, genre_df], axis=1)
            y = train_df['rating'].fillna(train_df['rating'].mean())
            
            # إزالة القيم المفقودة
            X = X.fillna(X.mean())
            
            return X, y
            
        except Exception as e:
            print(f"Error preparing training data: {e}")
            return None, None
    
    def train_model(self, df):
        """تدريب نموذج التنبؤ"""
        try:
            X, y = self.prepare_training_data(df)
            
            if X is None or y is None:
                return False
            
            # تدريب النموذج
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42
            )
            
            self.model.fit(X, y)
            self.is_trained = True
            
            # حفظ النموذج
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            joblib.dump(self.model, self.model_path)
            
            return True
            
        except Exception as e:
            print(f"Error training model: {e}")
            return False
    
    def predict_movie_rating(self, movie_data, df):
        """تنبؤ تقييم الفيلم الجديد"""
        try:
            if not self.is_trained:
                if not self.train_model(df):
                    return self._get_fallback_prediction(movie_data)
            
            # تحضير بيانات الفيلم الجديد
            X_new = self._prepare_prediction_data(movie_data)
            
            if X_new is None:
                return self._get_fallback_prediction(movie_data)
            
            # التنبؤ
            predicted_rating = self.model.predict(X_new)[0]
            
            # ضبط النطاق بين 0-10
            predicted_rating = max(0, min(10, predicted_rating))
            
            # حساب الثقة
            confidence = self._calculate_confidence(predicted_rating, movie_data)
            
            # عوامل التأثير
            factors = self._analyze_factors(movie_data)
            
            return {
                'predicted_rating': round(predicted_rating, 1),
                'confidence': round(confidence, 1),
                'factors': factors,
                'movie_title': movie_data.get('title', 'فيلم جديد')
            }
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return self._get_fallback_prediction(movie_data)
    
    def _prepare_prediction_data(self, movie_data):
        """تحضير بيانات التنبؤ"""
        try:
            # استخراج ميزات الأنواع
            def extract_genre_features_from_list(genres):
                main_genres = ['Action', 'Drama', 'Comedy', 'Romance', 'Thriller', 
                              'Horror', 'Sci-Fi', 'Adventure', 'Crime', 'Fantasy']
                features = [1 if genre in genres else 0 for genre in main_genres]
                return features
            
            genre_features = extract_genre_features_from_list(movie_data.get('genres', []))
            
            # الميزات الأساسية
            features = {
                'year': movie_data.get('release_year', 2024),
                'runtime': movie_data.get('runtime', 120),
                'vote_count': 1000  # قيمة افتراضية
            }
            
            # إنطار DataFrame
            feature_names = ['year', 'runtime', 'vote_count'] + [f'genre_{i}' for i in range(10)]
            feature_values = list(features.values()) + genre_features
            
            X_new = pd.DataFrame([feature_values], columns=feature_names)
            
            return X_new
            
        except Exception as e:
            print(f"Error preparing prediction data: {e}")
            return None
    
    def _calculate_confidence(self, predicted_rating, movie_data):
        """حساب ثقة التنبؤ"""
        confidence = 70.0  # ثقة أساسية
        
        # زيادة الثقة بناءً على جودة البيانات
        if movie_data.get('budget', 0) > 50000000:
            confidence += 10
        if len(movie_data.get('genres', [])) > 0:
            confidence += 5
        if movie_data.get('has_oscar_director', False):
            confidence += 5
        if movie_data.get('has_a_list_cast', False):
            confidence += 5
        
        return min(95, confidence)
    
    def _analyze_factors(self, movie_data):
        """تحليل عوامل التأثير"""
        factors = {}
        
        # تأثير الميزانية
        budget = movie_data.get('budget', 0)
        if budget > 100000000:
            factors['ميزانية ضخمة'] = 1.5
        elif budget > 50000000:
            factors['ميزانية كبيرة'] = 1.0
        else:
            factors['ميزانية محدودة'] = -0.5
        
        # تأثير المخرج الحائز على جوائز
        if movie_data.get('has_oscar_director', False):
            factors['مخرج متميز'] = 1.2
        
        # تأثير طاقم التمثيل
        if movie_data.get('has_a_list_cast', False):
            factors['طاقم نجوم'] = 1.0
        
        # تأثير السلسلة
        if movie_data.get('is_franchise', False):
            factors['جزء من سلسلة'] = 0.8
        
        # تأثير الاقتباس
        if movie_data.get('is_adaptation', False):
            factors['مقتبس من عمل مشهور'] = 0.5
        
        # تأثير المدة
        runtime = movie_data.get('runtime', 120)
        if runtime > 150:
            factors['مدة طويلة'] = -0.3
        elif runtime < 90:
            factors['مدة قصيرة'] = -0.2
        
        return factors
    
    def _get_fallback_prediction(self, movie_data):
        """تنبؤ احتياطي في حالة فشل النموذج"""
        base_rating = 6.5
        
        # تعديلات أساسية
        if movie_data.get('has_oscar_director', False):
            base_rating += 0.8
        if movie_data.get('has_a_list_cast', False):
            base_rating += 0.7
        if movie_data.get('is_franchise', False):
            base_rating += 0.5
        
        return {
            'predicted_rating': round(max(0, min(10, base_rating)), 1),
            'confidence': 65.0,
            'factors': self._analyze_factors(movie_data),
            'movie_title': movie_data.get('title', 'فيلم جديد'),
            'note': 'تنبؤ باستخدام الخوارزمية الاحتياطية'
        }

    def predict_actor_success(self, actor_data, df):
        """تنبؤ نجاح الممثل (وظيفة جديدة)"""
        try:
            # تحليل عوامل النجاح
            success_score = 6.0  # درجة أساسية
            
            # عوامل التأثير
            factors = {}
            
            # سنوات الخبرة
            experience = actor_data.get('experience_years', 0)
            if experience > 20:
                factors['خبرة طويلة'] = 1.5
                success_score += 1.5
            elif experience > 10:
                factors['خبرة متوسطة'] = 1.0
                success_score += 1.0
            else:
                factors['خبرة محدودة'] = -0.5
                success_score -= 0.5
            
            # نوع الدور
            role_type = actor_data.get('role_type', '')
            if role_type in ['بطل', 'شرير']:
                factors['دور رئيسي'] = 1.0
                success_score += 1.0
            
            # عوامل أخرى
            if actor_data.get('is_lead_role', False):
                factors['دور قيادي'] = 0.8
                success_score += 0.8
            
            if actor_data.get('has_chemistry_coactors', False):
                factors['كيمياء مع الطاقم'] = 0.6
                success_score += 0.6
            
            if actor_data.get('is_challenging_role', False):
                factors['دور تحدي'] = 0.7
                success_score += 0.7
            
            # ضبط النطاق
            success_score = max(0, min(10, success_score))
            
            # حساب الثقة
            confidence = 70 + (len(factors) * 2)
            confidence = min(90, confidence)
            
            return {
                'success_score': round(success_score, 1),
                'confidence': round(confidence, 1),
                'factors': factors,
                'actor_name': actor_data.get('name', 'ممثل')
            }
            
        except Exception as e:
            print(f"Actor prediction error: {e}")
            return {
                'success_score': 6.0,
                'confidence': 60.0,
                'factors': {},
                'actor_name': actor_data.get('name', 'ممثل'),
                'note': 'تنبؤ احتياطي'
            }

    def predict_director_success(self, director_data, df):
        """تنبؤ نجاح المخرج (وظيفة جديدة)"""
        try:
            # تحليل عوامل النجاح
            success_score = 6.5  # درجة أساسية
            
            # عوامل التأثير
            factors = {}
            
            # حجم المشروع
            project_scale = director_data.get('project_scale', 'متوسط')
            scale_factors = {'منخفض': 0.5, 'متوسط': 1.0, 'كبير': 1.5, 'ضخم': 2.0}
            scale_factor = scale_factors.get(project_scale, 1.0)
            factors[f'مشروع {project_scale}'] = scale_factor
            success_score += scale_factor
            
            # الميزانية
            budget = director_data.get('budget_millions', 50)
            if budget > 100:
                factors['ميزانية ضخمة'] = 1.2
                success_score += 1.2
            elif budget > 50:
                factors['ميزانية جيدة'] = 0.8
                success_score += 0.8
            
            # عوامل أخرى
            if director_data.get('has_previous_success', False):
                factors['نجاحات سابقة'] = 1.0
                success_score += 1.0
            
            if director_data.get('has_strong_cast', False):
                factors['طاقم قوي'] = 0.8
                success_score += 0.8
            
            if director_data.get('is_original_concept', False):
                factors['فكرة أصلية'] = 0.7
                success_score += 0.7
            
            # ضبط النطاق
            success_score = max(0, min(10, success_score))
            
            # حساب الثقة
            confidence = 75 + (len(factors) * 2)
            confidence = min(92, confidence)
            
            return {
                'success_score': round(success_score, 1),
                'confidence': round(confidence, 1),
                'factors': factors,
                'director_name': director_data.get('name', 'مخرج')
            }
            
        except Exception as e:
            print(f"Director prediction error: {e}")
            return {
                'success_score': 6.5,
                'confidence': 65.0,
                'factors': {},
                'director_name': director_data.get('name', 'مخرج'),
                'note': 'تنبؤ احتياطي'
            }
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from collections import Counter

class AdvancedFuturePredictor:
    """نظام التنبؤات المتقدمة لتحليل السوق والأداء"""
    
    def __init__(self):
        self.market_trends = {}
        self.genre_performance = {}
        self.seasonal_patterns = {}
        
    def analyze_user_preferences(self, user_preferences, df):
        """تحليل تفضيلات المستخدم لتوليد تنبؤات شخصية"""
        try:
            # تحليل الأنواع المفضلة
            favorite_genres = user_preferences.get('favorite_genres', [])
            genre_stats = self._analyze_genre_performance(favorite_genres, df)
            
            # تحليل التقييم المفضل
            preferred_rating = user_preferences.get('min_rating', 7.0)
            
            # تحليل الفترة الزمنية
            min_year = user_preferences.get('min_year', 2000)
            current_year = datetime.now().year
            preferred_years = f"{min_year} - {current_year}"
            
            return {
                'favorite_genres': favorite_genres,
                'genre_stats': genre_stats,
                'preferred_rating': preferred_rating,
                'preferred_years': preferred_years,
                'user_type': self._determine_user_type(user_preferences, df)
            }
        except Exception as e:
            print(f"Error in analyze_user_preferences: {e}")
            return self._get_default_user_analysis()
    
    def generate_personalized_predictions(self, user_analysis, df):
        """توليد تنبؤات شخصية موجهة للمستخدم"""
        try:
            predictions = []
            user_type = user_analysis.get('user_type', 'general')
            
            # تنبؤات بناءً على نوع المستخدم
            if user_type == 'quality_seeker':
                predictions.extend(self._get_quality_predictions(user_analysis, df))
            elif user_type == 'genre_lover':
                predictions.extend(self._get_genre_predictions(user_analysis, df))
            elif user_type == 'trend_follower':
                predictions.extend(self._get_trend_predictions(user_analysis, df))
            else:
                predictions.extend(self._get_general_predictions(user_analysis, df))
            
            # تنبؤات إضافية بناءً على التحليل
            predictions.extend(self._get_seasonal_predictions(user_analysis))
            predictions.extend(self._get_discovery_predictions(user_analysis, df))
            
            return predictions[:5]  # إرجاع أول 5 تنبؤات فقط
        except Exception as e:
            print(f"Error in generate_personalized_predictions: {e}")
            return self._get_default_predictions()
    
    def get_smart_recommendations(self, user_analysis, df):
        """توليد توصيات ذكية مبنية على تحليل السلوك"""
        try:
            recommendations = []
            
            # توصية 1: تنويع المشاهدة
            favorite_genres = user_analysis.get('favorite_genres', [])
            if len(favorite_genres) < 3:
                recommendations.append({
                    'title': 'تنويع المشاهدة',
                    'description': 'محاولة مشاهدة أنواع جديدة يمكن أن تثري تجربتك السينمائية',
                    'action': 'اكتشاف أنواع جديدة'
                })
            
            # توصية 2: استكشاف أفلام كلاسيكية
            preferred_rating = user_analysis.get('preferred_rating', 7.0)
            if preferred_rating > 8.0:
                recommendations.append({
                    'title': 'الكنوز المخفية',
                    'description': 'هناك العديد من الأفلام الكلاسيكية الرائعة التي قد تنال إعجابك',
                    'action': 'استكشاف الكلاسيكيات'
                })
            
            return recommendations
        except Exception as e:
            print(f"Error in get_smart_recommendations: {e}")
            return []
    
    def get_seasonal_predictions(self, user_analysis):
        """تنبؤات موسمية مبنية على تفضيلات المستخدم"""
        try:
            current_month = datetime.now().month
            seasonal_predictions = []
            
            if 3 <= current_month <= 5:
                seasonal_predictions.append({
                    'period': 'الربيع القادم',
                    'prediction': 'موسم رائع للأفلام الدرامية والرومانسية',
                    'success_chance': 75
                })
            elif 6 <= current_month <= 8:
                seasonal_predictions.append({
                    'period': 'الصيف القادم',
                    'prediction': 'موسم مليء بأفلام الأكشن والكوميديا',
                    'success_chance': 80
                })
            elif 9 <= current_month <= 11:
                seasonal_predictions.append({
                    'period': 'الخريف القادم',
                    'prediction': 'موسم الأفلام الجادة والمهرجانات',
                    'success_chance': 70
                })
            else:
                seasonal_predictions.append({
                    'period': 'الشتاء القادم',
                    'prediction': 'موسم أفلام العطلات والأسرة',
                    'success_chance': 85
                })
            
            return seasonal_predictions
        except Exception as e:
            print(f"Error in get_seasonal_predictions: {e}")
            return []
    
    def analyze_market_trends(self, market_data, df):
        """تحليل اتجاهات السوق والتنبؤ بالنجاح"""
        try:
            # معالجة افتراضية للبيانات
            success_chance = 60.0
            expected_roi = 120.0
            
            return {
                'success_chance': success_chance,
                'market_share': 6.0,
                'expected_roi': expected_roi,
                'payback_period': 9,
                'risk_level': "متوسط",
                'best_timing': "جيد",
                'recommendations': [
                    "ابدأ بدراسة السوق المحلي",
                    "ركز على التسويق الرقمي",
                    "انتبه للمنافسة في المنطقة"
                ]
            }
        except Exception as e:
            print(f"Error in analyze_market_trends: {e}")
            return self._get_default_market_analysis()
    
    def _analyze_genre_performance(self, favorite_genres, df):
        """تحليل أداء الأنواع المفضلة"""
        genre_stats = {}
        if 'genre' not in df.columns:
            return genre_stats
            
        for genre in favorite_genres:
            if genre:
                genre_movies = df[df['genre'].str.contains(genre, na=False)]
                if len(genre_movies) > 0:
                    genre_stats[genre] = {
                        'avg_rating': genre_movies['rating'].mean(),
                        'total_movies': len(genre_movies),
                        'success_rate': len(genre_movies[genre_movies['rating'] >= 7.0]) / len(genre_movies)
                    }
        
        return genre_stats
    
    def _determine_user_type(self, user_preferences, df):
        """تحديد نوع المستخدم بناءً على تفضيلاته"""
        min_rating = user_preferences.get('min_rating', 7.0)
        favorite_genres = user_preferences.get('favorite_genres', [])
        
        if min_rating >= 8.0:
            return 'quality_seeker'
        elif len(favorite_genres) >= 3:
            return 'genre_lover'
        else:
            return 'trend_follower'
    
    def _get_quality_predictions(self, user_analysis, df):
        """تنبؤات للمستخدمين الباحثين عن الجودة"""
        return [{
            'type': 'movie_recommendation',
            'message': 'ستشهد الأشهر القادمة إصدار أفلام عالية الجودة تناسب ذوقك الراقي',
            'confidence': 85
        }]
    
    def _get_genre_predictions(self, user_analysis, df):
        """تنبؤات لعشاق الأنواع المحددة"""
        return [{
            'type': 'movie_recommendation',
            'message': 'سيشهد العام القادم إصدارات متنوعة في الأنواع التي تفضلها',
            'confidence': 90
        }]
    
    def _get_trend_predictions(self, user_analysis, df):
        """تنبؤات لمتابعي الاتجاهات"""
        return [{
            'type': 'trend_alert',
            'message': 'الأفلام القصيرة والمسلسلات الوثائقية تكتسب شعبية كبيرة',
            'confidence': 80
        }]
    
    def _get_general_predictions(self, user_analysis, df):
        """تنبؤات عامة لجميع المستخدمين"""
        return [{
            'type': 'movie_recommendation',
            'message': 'العام القادم سيشهد مزيجاً رائعاً من الأفلام التجريبية والتقليدية',
            'confidence': 70
        }]
    
    def _get_seasonal_predictions(self, user_analysis):
        """تنبؤات موسمية إضافية"""
        return []
    
    def _get_discovery_predictions(self, user_analysis, df):
        """تنبؤات لاكتشافات جديدة"""
        return []
    
    def _get_default_user_analysis(self):
        """تحليل افتراضي في حالة الخطأ"""
        return {
            'favorite_genres': [],
            'genre_stats': {},
            'preferred_rating': 7.0,
            'preferred_years': '2000 - 2024',
            'user_type': 'general'
        }
    
    def _get_default_predictions(self):
        """تنبؤات افتراضية في حالة الخطأ"""
        return [{
            'type': 'movie_recommendation',
            'message': 'هناك العديد من الأفلام الرائعة التي تنتظر اكتشافها',
            'confidence': 70
        }]
    
    def _get_default_market_analysis(self):
        """تحليل سوق افتراضي في حالة الخطأ"""
        return {
            'success_chance': 50.0,
            'market_share': 5.0,
            'expected_roi': 100.0,
            'payback_period': 12,
            'risk_level': 'متوسط',
            'best_timing': 'متوسط',
            'recommendations': ['ابدأ بدراسة السوق بعمق قبل الاستثمار']
        }

    # الدوال الأصلية من النظام
    def predict_movie_success(self, movie_data, market_data, historical_data):
        """التنبؤ الأساسي للفيلم"""
        return {
            'success_probability': 65.0,
            'predicted_rating': 7.2,
            'revenue_prediction': {'predicted_amount': 50000000},
            'risk_level': 'medium'
        }
    

# دالة مساعدة للتحميل الآمن
def create_advanced_predictor():
    """إنشاء مثيل AdvancedFuturePredictor بشكل آمن"""
    try:
        return AdvancedFuturePredictor()
    except Exception as e:
        print(f"Error creating AdvancedFuturePredictor: {e}")
        # العودة إلى فئة بديلة
        class SimplePredictor:
            def analyze_user_preferences(self, *args, **kwargs):
                return {'user_type': 'general'}
            def generate_personalized_predictions(self, *args, **kwargs):
                return [{'message': 'System initializing...'}]
        return SimplePredictor()

def get_smart_recommendations(self, user_analysis, df):
    """توليد توصيات ذكية مبنية على تحليل السلوك"""
    try:
        recommendations = []
        
        # توصية 1: تنويع المشاهدة
        favorite_genres = user_analysis.get('favorite_genres', [])
        if len(favorite_genres) < 3:
            recommendations.append({
                'title': 'تنويع المشاهدة',
                'description': 'محاولة مشاهدة أنواع جديدة يمكن أن تثري تجربتك السينمائية',
                'action': 'اكتشاف أنواع جديدة'
            })
        
        # توصية 2: استكشاف أفلام كلاسيكية
        preferred_rating = user_analysis.get('preferred_rating', 7.0)
        if preferred_rating > 8.0:
            recommendations.append({
                'title': 'الكنوز المخفية',
                'description': 'هناك العديد من الأفلام الكلاسيكية الرائعة التي قد تنال إعجابك',
                'action': 'استكشاف الكلاسيكيات'
            })
        
        # توصية 3: أفلام عالية التقييم
        recommendations.append({
            'title': 'أفلام متميزة',
            'description': 'استكشاف الأفلام الأعلى تقييماً في قاعدة البيانات',
            'action': 'عرض الأفلام المتميزة'
        })
        
        return recommendations
    except Exception as e:
        print(f"Error in get_smart_recommendations: {e}")
        return [{
            'title': 'توصية افتراضية',
            'description': 'نظام التوصيات قيد التطوير',
            'action': 'استكشاف'
        }]

def get_seasonal_predictions(self, user_analysis):
    """تنبؤات موسمية مبنية على تفضيلات المستخدم"""
    try:
        current_month = datetime.now().month
        seasonal_predictions = []
        
        if 3 <= current_month <= 5:
            seasonal_predictions.append({
                'period': 'الربيع القادم',
                'prediction': 'موسم رائع للأفلام الدرامية والرومانسية',
                'success_chance': 75
            })
        elif 6 <= current_month <= 8:
            seasonal_predictions.append({
                'period': 'الصيف القادم',
                'prediction': 'موسم مليء بأفلام الأكشن والكوميديا',
                'success_chance': 80
            })
        elif 9 <= current_month <= 11:
            seasonal_predictions.append({
                'period': 'الخريف القادم',
                'prediction': 'موسم الأفلام الجادة والمهرجانات',
                'success_chance': 70
            })
        else:
            seasonal_predictions.append({
                'period': 'الشتاء القادم',
                'prediction': 'موسم أفلام العطلات والأسرة',
                'success_chance': 85
            })
        
        return seasonal_predictions
    except Exception as e:
        print(f"Error in get_seasonal_predictions: {e}")
        return [{
            'period': 'الموسم الحالي',
            'prediction': 'فرص ممتازة لمشاهدة أفلام متنوعة',
            'success_chance': 70
        }]
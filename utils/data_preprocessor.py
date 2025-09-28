import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import re

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
    
    def preprocess_data(self, df):
        """معالجة البيانات الأولية بناءً على الأعمدة الجديدة"""
        if df is None or df.empty:
            return pd.DataFrame()
            
        df_processed = df.copy()
        
        try:
            # تنظيف البيانات الأساسية
            df_processed = self._clean_data(df_processed)
            
            # معالجة الأعمدة النصية
            df_processed = self._process_text_columns(df_processed)
            
            # إنشاء ميزات جديدة
            df_processed = self._create_new_features(df_processed)
            
            # معالجة القيم المفقودة
            df_processed = self._handle_missing_values(df_processed)
            
            print("✅ تمت معالجة البيانات بنجاح")
            print(f"📊 شكل البيانات النهائي: {df_processed.shape}")
            
            return df_processed
        except Exception as e:
            print(f"❌ خطأ في معالجة البيانات: {e}")
            return df_processed
    
    def _clean_data(self, df):
        """تنظيف البيانات الأساسية"""
        # إزالة الصفوف المكررة
        df = df.drop_duplicates()
        
        # تنظيف الأعمدة النصية
        text_columns = ['title', 'genre', 'country', 'language', 'cast', 'director', 'composer', 'writer']
        for col in text_columns:
            if col in df.columns:
                df[col] = df[col].fillna('').astype(str)
        
        # تنظيف الأعمدة الرقمية
        numeric_columns = ['year', 'rating', 'vote', 'runtime']
        for col in numeric_columns:
            if col in df.columns:
                # إزالة أي أحرف غير رقمية
                df[col] = df[col].astype(str).str.replace(r'[^\d.]', '', regex=True)
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        return df
    
    def _process_text_columns(self, df):
        """معالجة الأعمدة النصية"""
        # معالجة عمود genre لتحويله إلى قائمة
        if 'genre' in df.columns:
            df['genres_list'] = df['genre'].apply(
                lambda x: [g.strip() for g in str(x).split(',')] if pd.notna(x) and x != '' else []
            )
        
        # معالجة عمود cast لاستخراج عدد الممثلين
        if 'cast' in df.columns:
            df['cast_count'] = df['cast'].apply(
                lambda x: len(str(x).split(',')) if pd.notna(x) and x != '' else 0
            )
        
        return df
    
    def _create_new_features(self, df):
        """إنشاء ميزات جديدة"""
        # عمر الفيلم (من سنة الإصدار حتى الآن)
        if 'year' in df.columns:
            current_year = pd.Timestamp.now().year
            df['movie_age'] = current_year - df['year']
        
        # فئات التقييم
        if 'rating' in df.columns:
            df['rating_category'] = pd.cut(df['rating'], 
                                         bins=[0, 5, 6, 7, 8, 10],
                                         labels=['ضعيف', 'متوسط', 'جيد', 'جيد جداً', 'ممتاز'])
        
        return df
    
    def _handle_missing_values(self, df):
        """معالجة القيم المفقودة"""
        # القيم الرقمية
        numeric_columns = ['year', 'rating', 'vote', 'runtime']
        for col in numeric_columns:
            if col in df.columns:
                if col == 'year':
                    df[col] = df[col].fillna(2000)
                elif col == 'rating':
                    df[col] = df[col].fillna(df[col].median())
                elif col == 'vote':
                    df[col] = df[col].fillna(0)
                elif col == 'runtime':
                    df[col] = df[col].fillna(120)
        
        # القيم النصية
        text_columns = ['genre', 'country', 'language', 'cast', 'director', 'composer', 'writer']
        for col in text_columns:
            if col in df.columns:
                df[col] = df[col].fillna('غير معروف')
        
        return df

def safe_string_contains(series, pattern):
    """دالة آمنة للبحث في النصوص"""
    if series.empty:
        return pd.Series([False] * len(series))
    
    try:
        # استخدام regex=False لتجنب مشاكل الأنماط الخاصة
        return series.str.contains(pattern, case=False, na=False, regex=False)
    except:
        # Fallback: البحث البسيط
        return series.astype(str).apply(lambda x: pattern.lower() in x.lower())
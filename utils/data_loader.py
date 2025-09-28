import pandas as pd
import numpy as np
import os
from datetime import datetime

class DataLoader:
    def __init__(self):
        self.data_path = "imdb.csv"
    
    def load_imdb_data(self):
        """تحميل بيانات IMDB من ملف CSV مع تحسينات"""
        try:
            if os.path.exists(self.data_path):
                df = pd.read_csv(self.data_path)
                print(f"✅ تم تحميل {len(df)} صف من البيانات من {self.data_path}")
                
                # تنظيف وتحسين البيانات
                df = self._enhance_data(df)
                
                return df
            else:
                print("⚠️  ملف imdb.csv غير موجود. جاري إنشاء بيانات نموذجية...")
                return self._create_sample_data()
        except Exception as e:
            print(f"❌ خطأ في تحميل البيانات: {e}")
            return self._create_sample_data()
    
    def _enhance_data(self, df):
        """تحسين وتنظيف البيانات"""
        # تنظيف الأعمدة النصية
        text_columns = ['title', 'genre', 'country', 'language', 'cast', 'director']
        for col in text_columns:
            if col in df.columns:
                df[col] = df[col].fillna('').astype(str).str.strip()
        
        # تنظيف الأعمدة الرقمية
        numeric_columns = ['year', 'rating', 'vote', 'runtime']
        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                if col == 'year':
                    df[col] = df[col].fillna(2000).astype(int)
                elif col == 'rating':
                    df[col] = df[col].fillna(df[col].mean())
                elif col == 'vote':
                    df[col] = df[col].fillna(0)
                elif col == 'runtime':
                    df[col] = df[col].fillna(120)
        
        # إضافة أعمدة محسنة
        df = self._add_enhanced_columns(df)
        
        return df
    
    def _add_enhanced_columns(self, df):
        """إضافة أعمدة محسنة للتحليل"""
        # مؤشر الجودة
        df['quality_score'] = df['rating'] * (np.log1p(df['vote']) / 10)
        
        # فئة العمر
        current_year = datetime.now().year
        df['age_category'] = pd.cut(current_year - df['year'], 
                                  bins=[0, 5, 10, 20, 100],
                                  labels=['جديد', 'حديث', 'كلاسيكي', 'قديم'])
        
        # مؤشر الشعبية
        df['popularity_index'] = (df['rating'] * 2) + (np.log1p(df['vote']) / 100)
        
        # عدد الأنواع
        df['genre_count'] = df['genre'].apply(lambda x: len(str(x).split(',')) if x else 0)
        
        return df
    
    def _create_sample_data(self):
        """إنشاء بيانات نموذجية محسنة"""
        print("🧪 إنشاء بيانات نموذجية محسنة للاختبار...")
        
        np.random.seed(42)
        movies = []
        
        # أفلام عربية وعالمية متنوعة مع بيانات غنية
        sample_movies = [
            {
                'title': 'الرسالة', 'year': 1976, 'kind': 'movie', 'genre': 'تاريخ,دراما',
                'rating': 8.5, 'vote': 15000, 'country': 'USA,Morocco', 'language': 'Arabic,English',
                'cast': 'Anthony Quinn,Irene Papas,Michael Ansara', 'director': 'Moustapha Akkad',
                'composer': 'Maurice Jarre', 'writer': 'H.A.L. Craig', 'runtime': 177, 'Column1': 'Sample1'
            },
            {
                'title': 'The Godfather', 'year': 1972, 'kind': 'movie', 'genre': 'Crime,Drama',
                'rating': 9.2, 'vote': 1700000, 'country': 'USA', 'language': 'English,Italian',
                'cast': 'Marlon Brando,Al Pacino,James Caan', 'director': 'Francis Ford Coppola',
                'composer': 'Nino Rota', 'writer': 'Mario Puzo,Francis Ford Coppola', 'runtime': 175, 'Column1': 'Sample2'
            }
        ]
        
        # إضافة المزيد من الأفلام النموذجية
        genres_pool = ['Action', 'Drama', 'Comedy', 'Romance', 'Thriller', 'Sci-Fi', 'Horror', 'Adventure']
        arabic_names = ['أحمد', 'محمد', 'خالد', 'فاطمة', 'نور', 'ياسمين']
        english_names = ['John', 'Michael', 'Emma', 'Sophia', 'James', 'Olivia']
        
        for i in range(200):  # زيادة عدد الأفلام لتحسين التحليل
            if i % 3 == 0:  # أفلام عربية
                movie = {
                    'title': f'فيلم عربي {i+1}',
                    'year': np.random.randint(1980, 2023),
                    'kind': 'movie',
                    'genre': ','.join(np.random.choice(genres_pool, np.random.randint(1, 3), replace=False)),
                    'rating': round(np.random.uniform(5.0, 9.5), 1),
                    'vote': np.random.randint(1000, 50000),
                    'country': 'Egypt,Saudi Arabia',
                    'language': 'Arabic',
                    'cast': ', '.join(np.random.choice(arabic_names, 3, replace=False)),
                    'director': f'مخرج {np.random.choice(arabic_names)}',
                    'composer': f'ملحن {i+1}',
                    'writer': f'كاتب {i+1}',
                    'runtime': np.random.randint(90, 180),
                    'Column1': f'Sample{i+3}'
                }
            else:  # أفلام عالمية
                movie = {
                    'title': f'Movie {i+1}',
                    'year': np.random.randint(1980, 2023),
                    'kind': 'movie',
                    'genre': ','.join(np.random.choice(genres_pool, np.random.randint(1, 3), replace=False)),
                    'rating': round(np.random.uniform(5.0, 9.5), 1),
                    'vote': np.random.randint(1000, 50000),
                    'country': 'USA,UK',
                    'language': 'English',
                    'cast': ', '.join(np.random.choice(english_names, 3, replace=False)),
                    'director': f'Director {np.random.choice(english_names)}',
                    'composer': f'Composer {i+1}',
                    'writer': f'Writer {i+1}',
                    'runtime': np.random.randint(90, 180),
                    'Column1': f'Sample{i+3}'
                }
            movies.append(movie)
        
        df = pd.DataFrame(movies)
        df = self._add_enhanced_columns(df)  # إضافة الأعمدة المحسنة
        print(f"✅ تم إنشاء {len(df)} فيلم نموذجي للاختبار")
        return df

def load_imdb_data():
    """دالة مساعدة لتحميل البيانات"""
    loader = DataLoader()
    return loader.load_imdb_data()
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
        """إنشاء بيانات نموذجية محسنة للاختبار"""
        print("🧪 إنشاء بيانات نموذجية محسنة للاختبار...")
    
        np.random.seed(42)
        movies = []
    
    # الأفلام الأساسية المشهورة
        sample_movies = self.enhance_sample_data()
        movies.extend(sample_movies)
    
    # إضافة المزيد من الأفلام المتنوعة
        genres_pool = ['Action', 'Drama', 'Comedy', 'Romance', 'Thriller', 'Sci-Fi', 'Horror', 'Adventure']
    
    # ممثلين ومخرجين مشهورين للبحث
        famous_actors = ['Leonardo DiCaprio', 'Tom Hanks', 'Meryl Streep', 'Robert De Niro', 
                    'Brad Pitt', 'Angelina Jolie', 'Johnny Depp', 'Denzel Washington']
    
        famous_directors = ['Christopher Nolan', 'Quentin Tarantino', 'Steven Spielberg', 
                       'Martin Scorsese', 'James Cameron', 'Alfred Hitchcock']
    
        arabic_actors = ['أحمد زكي', 'عادل إمام', 'نور الشريف', 'فاطمة التابعي', 'يوسف شاهين']
        arabic_directors = ['يوسف شاهين', 'عاطف الطيب', 'محمد خان', 'داود عبد السيد']
    
        for i in range(150):  # إضافة 150 فيلم إضافي
            if i % 4 == 0:  # أفلام عربية
                movie = {
                    'title': f'فيلم عربي {i+1}',
                    'year': np.random.randint(1980, 2023),
                    'kind': 'movie',
                    'genre': ','.join(np.random.choice(genres_pool, np.random.randint(1, 3), replace=False)),
                    'rating': round(np.random.uniform(5.0, 9.5), 1),
                    'vote': np.random.randint(1000, 50000),
                    'country': 'Egypt,Saudi Arabia',
                    'language': 'Arabic',
                    'cast': ', '.join(np.random.choice(arabic_actors, 3, replace=False)),
                    'director': np.random.choice(arabic_directors),
                    'runtime': np.random.randint(90, 180),
                    'Column1': f'Sample{i+7}'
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
                    'cast': ', '.join(np.random.choice(famous_actors, 3, replace=False)),
                    'director': np.random.choice(famous_directors),
                    'runtime': np.random.randint(90, 180),
                    'Column1': f'Sample{i+7}'
               }
            movies.append(movie)
    
        df = pd.DataFrame(movies)
        df = self._add_enhanced_columns(df)  # إضافة الأعمدة المحسنة
        print(f"✅ تم إنشاء {len(df)} فيلم نموذجي للاختبار")
        return df
def enhance_sample_data():
    """تحسين البيانات النموذجية بإضافة ممثلين ومخرجين مشهورين"""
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
        },
        # إضافة أفلام بممثلين ومخرجين مشهورين
        {
            'title': 'Inception', 'year': 2010, 'kind': 'movie', 'genre': 'Action,Sci-Fi,Thriller',
            'rating': 8.8, 'vote': 2200000, 'country': 'USA,UK', 'language': 'English',
            'cast': 'Leonardo DiCaprio,Joseph Gordon-Levitt,Ellen Page', 'director': 'Christopher Nolan',
            'runtime': 148, 'Column1': 'Sample3'
        },
        {
            'title': 'The Dark Knight', 'year': 2008, 'kind': 'movie', 'genre': 'Action,Crime,Drama',
            'rating': 9.0, 'vote': 2500000, 'country': 'USA,UK', 'language': 'English',
            'cast': 'Christian Bale,Heath Ledger,Aaron Eckhart', 'director': 'Christopher Nolan',
            'runtime': 152, 'Column1': 'Sample4'
        },
        {
            'title': 'Pulp Fiction', 'year': 1994, 'kind': 'movie', 'genre': 'Crime,Drama',
            'rating': 8.9, 'vote': 1900000, 'country': 'USA', 'language': 'English',
            'cast': 'John Travolta,Uma Thurman,Samuel L. Jackson', 'director': 'Quentin Tarantino',
            'runtime': 154, 'Column1': 'Sample5'
        },
        {
            'title': 'Forrest Gump', 'year': 1994, 'kind': 'movie', 'genre': 'Drama,Romance',
            'rating': 8.8, 'vote': 1800000, 'country': 'USA', 'language': 'English',
            'cast': 'Tom Hanks,Robin Wright,Gary Sinise', 'director': 'Robert Zemeckis',
            'runtime': 142, 'Column1': 'Sample6'
        }
    ]
    return sample_movies
    
def load_imdb_data():
    """دالة مساعدة لتحميل البيانات"""
    loader = DataLoader()

    return loader.load_imdb_data()

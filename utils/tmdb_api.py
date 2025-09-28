import requests
import pandas as pd
from decouple import config
import time
from urllib.parse import quote

class TMDBAPI:
    def __init__(self):
        self.api_key = config('TMDB_API_KEY', default='')
        self.base_url = 'https://api.themoviedb.org/3'
        self.image_base_url = 'https://image.tmdb.org/t/p/w500'
        self.session = requests.Session()
    
    def search_movie(self, query, language='ar-SA'):
        """بحث عن فيلم في TMDB"""
        if not self.api_key:
            return None
        
        try:
            url = f"{self.base_url}/search/movie"
            params = {
                'api_key': self.api_key,
                'query': query,
                'language': language,
                'page': 1
            }
            
            response = self.session.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            return data.get('results', [])
            
        except requests.exceptions.RequestException as e:
            print(f"Error searching movie: {e}")
            return None
    
    def get_movie_details(self, movie_id, language='ar-SA'):
        """الحصول على تفاصيل فيلم محدد"""
        if not self.api_key:
            return None
        
        try:
            url = f"{self.base_url}/movie/{movie_id}"
            params = {
                'api_key': self.api_key,
                'language': language,
                'append_to_response': 'credits,keywords'
            }
            
            response = self.session.get(url, params=params)
            response.raise_for_status()
            
            return response.json()
            
        except requests.exceptions.RequestException as e:
            print(f"Error getting movie details: {e}")
            return None
    
    def get_popular_movies(self, page=1, language='ar-SA'):
        """الحصول على الأفلام الشعبية"""
        if not self.api_key:
            return None
        
        try:
            url = f"{self.base_url}/movie/popular"
            params = {
                'api_key': self.api_key,
                'language': language,
                'page': page
            }
            
            response = self.session.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            return data.get('results', [])
            
        except requests.exceptions.RequestException as e:
            print(f"Error getting popular movies: {e}")
            return None
    
    def enrich_movie_data(self, movie_title, existing_data=None):
        """إثراء بيانات الفيلم من TMDB"""
        search_results = self.search_movie(movie_title)
        
        if not search_results:
            return existing_data
        
        # اختيار أفضل نتيجة
        best_match = search_results[0]
        movie_id = best_match['id']
        
        # الحصول على التفاصيل الكاملة
        movie_details = self.get_movie_details(movie_id)
        
        if not movie_details:
            return existing_data
        
        # دمج البيانات
        enriched_data = existing_data.copy() if existing_data else {}
        
        # المعلومات الأساسية
        enriched_data.update({
            'tmdb_id': movie_id,
            'title': movie_details.get('title', movie_title),
            'overview': movie_details.get('overview', ''),
            'poster_path': f"{self.image_base_url}{movie_details.get('poster_path', '')}" if movie_details.get('poster_path') else '',
            'backdrop_path': f"{self.image_base_url}{movie_details.get('backdrop_path', '')}" if movie_details.get('backdrop_path') else '',
            'release_date': movie_details.get('release_date', ''),
            'runtime': movie_details.get('runtime', 0),
            'budget': movie_details.get('budget', 0),
            'revenue': movie_details.get('revenue', 0),
            'popularity': movie_details.get('popularity', 0),
            'vote_average': movie_details.get('vote_average', 0),
            'vote_count': movie_details.get('vote_count', 0)
        })
        
        # الأنواع
        genres = [genre['name'] for genre in movie_details.get('genres', [])]
        enriched_data['genres'] = genres
        
        # الطاقم
        credits = movie_details.get('credits', {})
        if credits:
            # المخرج
            directors = [crew['name'] for crew in credits.get('crew', []) if crew['job'] == 'Director']
            enriched_data['director'] = directors[0] if directors else ''
            
            # الممثلين الرئيسيين
            cast = [actor['name'] for actor in credits.get('cast', [])[:5]]
            enriched_data['cast'] = cast
        
        return enriched_data
    
    def get_movie_recommendations(self, movie_id, language='ar-SA'):
        """الحصول على توصيات أفلام مشابهة"""
        if not self.api_key:
            return None
        
        try:
            url = f"{self.base_url}/movie/{movie_id}/recommendations"
            params = {
                'api_key': self.api_key,
                'language': language,
                'page': 1
            }
            
            response = self.session.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            return data.get('results', [])
            
        except requests.exceptions.RequestException as e:
            print(f"Error getting recommendations: {e}")
            return None
    
    def get_trending_movies(self, time_window='week', language='ar-SA'):
        """الحصول على الأفلام الأكثر trend"""
        if not self.api_key:
            return None
        
        try:
            url = f"{self.base_url}/trending/movie/{time_window}"
            params = {
                'api_key': self.api_key,
                'language': language
            }
            
            response = self.session.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            return data.get('results', [])
            
        except requests.exceptions.RequestException as e:
            print(f"Error getting trending movies: {e}")
            return None
    
    def batch_enrich_movies(self, movie_titles, delay=0.5):
        """إثراء مجموعة من الأفلام"""
        enriched_movies = []
        
        for title in movie_titles:
            enriched_data = self.enrich_movie_data(title)
            if enriched_data:
                enriched_movies.append(enriched_data)
            
            # تأخير لتجنب تجاوز حدود API
            time.sleep(delay)
        
        return enriched_movies
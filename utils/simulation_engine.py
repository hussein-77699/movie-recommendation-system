import streamlit as st
import numpy as np
import plotly.express as px
from datetime import datetime, timedelta
import plotly.graph_objects as go
import pandas as pd
class RealTimeSimulationEngine:
    def __init__(self):
        self.simulation_data = []
    
    def simulate_box_office(self, movie_data, market_conditions, days=30):
        """محاكاة شباك التذاكر بالوقت الحقيقي"""
        simulation_results = {
            'daily_revenue': [],
            'cumulative_revenue': [],
            'audience_reaction': [],
            'competition_impact': [],
            'market_changes': []
        }
        
        # محاكاة يومية
        for day in range(days):
            day_result = self._simulate_single_day(day, movie_data, market_conditions)
            simulation_results['daily_revenue'].append(day_result['daily_revenue'])
            simulation_results['cumulative_revenue'].append(day_result['cumulative_revenue'])
            simulation_results['audience_reaction'].append(day_result['audience_reaction'])
            simulation_results['competition_impact'].append(day_result['competition_impact'])
            simulation_results['market_changes'].append(day_result['market_changes'])
        
        return simulation_results
    
    def _simulate_single_day(self, day, movie_data, market_conditions):
        """محاكاة يوم واحد"""
        # عوامل اليوم
        day_factor = self._calculate_day_factor(day)
        competition_factor = self._calculate_competition_factor(day, market_conditions)
        word_of_mouth = self._calculate_word_of_mouth(day, movie_data)
        
        # حساب الإيرادات اليومية
        base_revenue = movie_data.get('base_daily_revenue', 10000)
        daily_revenue = base_revenue * day_factor * competition_factor * word_of_mouth
        
        # تأثيرات عشوائية
        random_effect = np.random.normal(1.0, 0.2)
        daily_revenue *= random_effect
        
        return {
            'daily_revenue': max(0, daily_revenue),
            'cumulative_revenue': daily_revenue * (day + 1),
            'audience_reaction': word_of_mouth,
            'competition_impact': competition_factor,
            'market_changes': random_effect
        }
    
    def create_interactive_simulation(self, movie_data, market_conditions):
        """إنشاء محاكاة تفاعلية"""
        st.markdown("### 🎮 المحاكاة التفاعلية")
        
        # عناصر التحكم
        col1, col2, col3 = st.columns(3)
        
        with col1:
            simulation_speed = st.slider("سرعة المحاكاة", 1, 10, 5)
            days_to_simulate = st.slider("عدد الأيام", 7, 365, 30)
        
        with col2:
            marketing_boost = st.slider("تعزيز التسويق (%)", 0, 100, 0)
            price_change = st.slider("تغير السكر (%)", -50, 50, 0)
        
        with col3:
            competition_change = st.slider("تغير المنافسة", -5, 5, 0)
            audience_mood = st.slider("مزاج الجمهور", 1, 10, 5)
        
        if st.button("▶️ بدء المحاكاة", type="primary"):
            # تحديث الظروف بناءً على المدخلات
            updated_conditions = market_conditions.copy()
            updated_conditions['marketing_boost'] = marketing_boost
            updated_conditions['price_change'] = price_change
            updated_conditions['competition_change'] = competition_change
            updated_conditions['audience_mood'] = audience_mood
            
            # تشغيل المحاكاة
            with st.spinner("🔄 جاري تشغيل المحاكاة..."):
                results = self.simulate_box_office(movie_data, updated_conditions, days_to_simulate)
                self.display_simulation_results(results, days_to_simulate)
    
    def display_simulation_results(self, results, days):
        """عرض نتائج المحاكاة"""
        # مخطط الإيرادات اليومية
        fig1 = px.line(x=range(days), y=results['daily_revenue'],
                      title='الإيرادات اليومية المتوقعة',
                      labels={'x': 'اليوم', 'y': 'الإيرادات ($)'})
        st.plotly_chart(fig1, use_container_width=True)
        
        # مخطط الإيرادات التراكمية
        fig2 = px.area(x=range(days), y=results['cumulative_revenue'],
                      title='الإيرادات التراكمية',
                      labels={'x': 'اليوم', 'y': 'الإيرادات التراكمية ($)'})
        st.plotly_chart(fig2, use_container_width=True)
        
        # مخطط العوامل المؤثرة
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=list(range(days)), y=results['audience_reaction'],
                                name='ردود الأفعال', line=dict(color='green')))
        fig3.add_trace(go.Scatter(x=list(range(days)), y=results['competition_impact'],
                                name='تأثير المنافسة', line=dict(color='red')))
        fig3.update_layout(title='العوامل المؤثرة على الأداء')
        st.plotly_chart(fig3, use_container_width=True)
    
    
    def simulate_movie_performance(self, movie_data, days=90):
        """محاكاة أداء الفيلم في السوق"""
        
        # معلمات المحاكاة
        base_daily_revenue = self._calculate_base_revenue(movie_data)
        volatility = self._calculate_volatility(movie_data)
        
        # محاكاة الإيرادات اليومية
        daily_revenue = []
        current_revenue = base_daily_revenue
        
        for day in range(days):
            # تأثير الجودة
            quality_effect = (movie_data['expected_rating'] - 5.0) / 5.0
            
            # تأثير الاستراتيجية
            strategy_effect = self._get_strategy_effect(movie_data['release_strategy'])
            
            # تأثير الجمهور
            audience_effect = self._get_audience_effect(movie_data['target_audience'])
            
            # تأثير عدد الشاشات
            screen_effect = min(2.0, movie_data['screen_count'] / 2000)
            
            # تأثير الموسم
            seasonal_effect = self._get_seasonal_effect(day)
            
            # حساب الإيراد اليومي مع بعض العشوائية
            daily_rev = current_revenue * (1 + quality_effect) * strategy_effect * \
                       audience_effect * screen_effect * seasonal_effect * \
                       np.random.normal(1, volatility)
            
            daily_revenue.append(max(0, daily_rev))
            
            # انخفاض طبيعي مع الوقت
            decay_factor = max(0.3, 1 - (day / days) * 0.7)
            current_revenue = base_daily_revenue * decay_factor
        
        # حساب الإحصائيات
        total_revenue = sum(daily_revenue)
        total_cost = movie_data['budget'] * 1.5  # بما فيه التسويق
        net_profit = total_revenue - total_cost
        roi = (net_profit / total_cost) * 100 if total_cost > 0 else 0
        
        return {
            'daily_revenue': daily_revenue,
            'cumulative_revenue': np.cumsum(daily_revenue).tolist(),
            'total_revenue': total_revenue,
            'total_cost': total_cost,
            'net_profit': net_profit,
            'roi': roi,
            'peak_revenue': max(daily_revenue),
            'average_daily_revenue': np.mean(daily_revenue),
            'break_even_day': self._calculate_break_even(daily_revenue, total_cost),
            'volatility': np.std(daily_revenue) / np.mean(daily_revenue) if np.mean(daily_revenue) > 0 else 0
        }
    
    def _calculate_base_revenue(self, movie_data):
        """حساب الإيراد الأساسي اليومي"""
        base_revenue = 10000  # قاعدة يومية
        
        # تأثير الميزانية
        budget_effect = movie_data['budget'] / 50000000  # نسبة إلى 50 مليون
        
        return base_revenue * budget_effect * np.random.uniform(0.8, 1.2)
    
    def _calculate_volatility(self, movie_data):
        """حساب التقلبية بناءً على نوع الفيلم"""
        volatility_map = {
            'أكشن': 0.3,
            'دراما': 0.2,
            'كوميدي': 0.25,
            'رومانسي': 0.15,
            'رعب': 0.35,
            'خيال علمي': 0.4
        }
        
        return volatility_map.get(movie_data.get('target_audience', 'دراما'), 0.25)
    
    def _get_strategy_effect(self, strategy):
        """تأثير استراتيجية الإصدار"""
        effects = {
            'عالمي': 1.3,
            'محلي أولاً': 1.0,
            'محدود': 0.7,
            'الكتروني': 0.9
        }
        return effects.get(strategy, 1.0)
    
    def _get_audience_effect(self, audience):
        """تأثير الجمهور المستهدف"""
        effects = {
            'عائلي': 1.2,
            'شبابي': 1.1,
            'كبار السن': 0.8,
            'جميع الأعمار': 1.3
        }
        return effects.get(audience, 1.0)
    
    def _get_seasonal_effect(self, day):
        """تأثير الموسم خلال فترة المحاكاة"""
        # محاكاة تأثيرات موسمية خلال 90 يوم
        if day < 7:  # الأسبوع الأول
            return 1.5  # ذروة البداية
        elif day < 30:  # الشهر الأول
            return 1.2
        elif day < 60:  # الشهر الثاني
            return 0.9
        else:  # الشهر الثالث
            return 0.6
    
    def _calculate_break_even(self, daily_revenue, total_cost):
        """حساب يوم تحقيق التعادل"""
        cumulative_revenue = 0
        for day, revenue in enumerate(daily_revenue):
            cumulative_revenue += revenue
            if cumulative_revenue >= total_cost:
                return day + 1  # +1 لأن اليوم يبدأ من 1 وليس 0
        return None  # لم يتحقق التعادل خلال الفترة
    
    def simulate_multiple_scenarios(self, movie_data, num_scenarios=5, days=90):
        """محاكاة سيناريوهات متعددة للتحليل المقارن"""
        scenarios = {}
        
        for i in range(num_scenarios):
            scenario_name = f"السيناريو {i+1}"
            scenarios[scenario_name] = self.simulate_movie_performance(movie_data, days)
        
        return scenarios
    
    def generate_simulation_report(self, simulation_results, movie_data):
        """توليد تقرير مفصل عن نتائج المحاكاة"""
        
        report = {
            'ملخص_الأداء': self._generate_performance_summary(simulation_results),
            'المخاطر_والتحديات': self._identify_risks(simulation_results),
            'التوصيات_الاستراتيجية': self._generate_strategic_recommendations(simulation_results, movie_data),
            'نقاط_التحكم': self._suggest_control_points(simulation_results)
        }
        
        return report
    
    def _generate_performance_summary(self, results):
        """توليد ملخص الأداء"""
        summary = []
        
        if results['roi'] > 100:
            summary.append("أداء متميز - عائد استثمار مرتفع")
        elif results['roi'] > 50:
            summary.append("أداء جيد - عائد استثمار مقبول")
        elif results['roi'] > 0:
            summary.append("أداء متوسط - عائد إيجابي ولكن محدود")
        else:
            summary.append("أداء ضعيف - خسارة متوقعة")
        
        if results['break_even_day'] and results['break_even_day'] <= 30:
            summary.append("استرداد سريع للاستثمار")
        elif results['break_even_day'] and results['break_even_day'] <= 60:
            summary.append("استرداد معقول للاستثمار")
        else:
            summary.append("فترة استرداد طويلة")
        
        return summary
    
    def _identify_risks(self, results):
        """تحديد المخاطر والتحديات"""
        risks = []
        
        if results['volatility'] > 0.3:
            risks.append("تقلبات عالية في الإيرادات اليومية")
        
        if results['peak_revenue'] > results['average_daily_revenue'] * 3:
            risks.append("اعتماد كبير على أداء الذروة")
        
        if not results['break_even_day']:
            risks.append("خطر عدم تحقيق التعادل خلال الفترة")
        
        return risks
    
    def _generate_strategic_recommendations(self, results, movie_data):
        """توليد توصيات استراتيجية"""
        recommendations = []
        
        if results['roi'] < 30:
            recommendations.append("مراجعة هيكل التكاليف والميزانية")
        
        if results['break_even_day'] and results['break_even_day'] > 60:
            recommendations.append("تطوير خطة تسويق أكثر فعالية لتسريع الاسترداد")
        
        if movie_data['expected_rating'] < 6.0:
            recommendations.append("الاستثمار في تحسين جودة الفيلم قبل الإصدار")
        
        return recommendations
    
    def _suggest_control_points(self, results):
        """اقتراح نقاط تحكم للمتابعة"""
        control_points = []
        
        control_points.append("الأسبوع الأول: مراقبة ردود الأفعال والتعديل إذا لزم الأمر")
        control_points.append("نهاية الشهر الأول: تقييم الأداء مقابل التوقعات")
        control_points.append("نقطة التعادل: إعادة تقييم الاستراتيجية")
        
        return control_points
    